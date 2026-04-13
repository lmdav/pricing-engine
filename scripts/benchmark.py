"""Offline evaluation suite for the pricing-engine model.

Run:  python -m scripts.benchmark

Emits:
  - A formatted report to stdout.
  - A committed markdown report at docs/model_evaluation.md.

Covers:
  1. Holdout RMSE/MAPE on a fresh (unseen-seed) synthetic history.
  2. Five scenario sanity checks (weekend/weekday, event/no-event,
     high/low season, luxury/budget, short/long lead time).
  3. Five directional monotonicity checks that verify the model has
     learned the correct signs on key revenue-management signals.

Scenarios and monotonicity checks run through the real in-process
pipeline (Coordinator → agents → features → model) so lead-time flows
through `comp_median` the same way it would in production.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from agents.base import RequestContext
from agents.coordinator import Coordinator
from agents.events import EventsAgent
from agents.market_rates import MarketRatesAgent
from agents.seasonality import SeasonalityAgent
from data.locations import resolve
from data.providers.synthetic import SyntheticProvider
from data.synthetic_generator import generate_full_history
from features.engineering import MarketContext, build_features
from model import predict as predict_mod
from model.train import MODEL_PATH, _history_to_training_matrix, train

DOC_PATH = Path(__file__).parent.parent / "docs" / "model_evaluation.md"


# ---------------------------------------------------------------------------
# Holdout
# ---------------------------------------------------------------------------
def run_holdout(holdout_seed: int = 1337) -> dict[str, Any]:
    """Evaluate on a fresh synthetic history generated with an unseen seed.

    Same feature distribution, new property-noise realizations and tier
    assignments. Tests generalization to new instances of the same
    distribution — not distribution shift (that requires real market data).
    """
    df = generate_full_history(seed=holdout_seed)
    X, y = _history_to_training_matrix(df)
    preds = predict_mod.predict_batch(X)
    residuals = y - preds
    abs_err = np.abs(residuals)
    pct_err = abs_err / np.maximum(y, 1e-3)
    return {
        "seed": holdout_seed,
        "n": int(len(y)),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "mape": float(np.mean(pct_err)),
        "mean_y": float(y.mean()),
        "median_abs_err": float(np.median(abs_err)),
        "p90_abs_err": float(np.quantile(abs_err, 0.90)),
        "max_abs_err": float(abs_err.max()),
    }


# ---------------------------------------------------------------------------
# In-process pricing pipeline (same path the HTTP route takes).
# ---------------------------------------------------------------------------
def _coordinator(provider: SyntheticProvider) -> Coordinator:
    return Coordinator(
        agents=[
            MarketRatesAgent(provider),
            EventsAgent(provider),
            SeasonalityAgent(provider),
        ]
    )


async def price_one(
    provider: SyntheticProvider,
    *,
    location: str,
    check_in: date,
    check_out: date,
    base_rate: float,
    star_rating: float,
    capacity: int = 2,
    as_of: date | None = None,
) -> dict[str, Any]:
    ctx = RequestContext(
        location=resolve(location),
        check_in=check_in,
        check_out=check_out,
        request_date=as_of or date.today(),
        base_rate=base_rate,
        star_rating=star_rating,
        room_capacity=capacity,
    )
    merged, _ = await _coordinator(provider).gather(ctx)
    mc = MarketContext(
        base_rate=base_rate,
        star_rating=star_rating,
        room_capacity=capacity,
        check_in=check_in,
        check_out=check_out,
        request_date=ctx.request_date,
        comp_median=merged["comp_median"],
        comp_p25=merged["comp_p25"],
        comp_p75=merged["comp_p75"],
        comp_std=merged["comp_std"],
        comp_count=merged["comp_count"],
        occupancy_proxy=merged["occupancy_proxy"],
        has_event=merged["has_event"],
        event_magnitude=merged["event_magnitude"],
        month_seasonality_index=merged["month_seasonality_index"],
        yoy_trend=merged["yoy_trend"],
    )
    rec = predict_mod.predict(build_features(mc))
    return {
        "rate": rec.rate,
        "lo": rec.lo,
        "hi": rec.hi,
        "comp_median": merged["comp_median"],
        "occupancy_proxy": merged["occupancy_proxy"],
        "has_event": merged["has_event"],
    }


# ---------------------------------------------------------------------------
# Scenarios and monotonicity checks.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Pair:
    label: str
    a_label: str
    b_label: str
    description: str
    a: dict
    b: dict


def _one_night(d: date) -> tuple[date, date]:
    return d, d + timedelta(days=1)


def _kwargs(location: str, d: date, base: float, star: float, *, as_of_days: int = 30) -> dict:
    ci, co = _one_night(d)
    return dict(
        location=location,
        check_in=ci,
        check_out=co,
        base_rate=base,
        star_rating=star,
        as_of=d - timedelta(days=as_of_days),
    )


# Fixed stay dates used across the suite. Using 2027 for the event pairs
# exercises the recurring-event resolver on dates nobody hardcoded.
CH_SAT = date(2026, 7, 18)       # Saturday, mid-summer Charleston (leisure peak)
CH_TUE = date(2026, 7, 14)       # Tuesday, same week, no event
CH_WINTER = date(2026, 1, 17)    # Saturday, deep winter Charleston
AUS_SXSW = date(2027, 3, 13)     # Saturday during SXSW 2027 (opens Fri Mar 12)
AUS_CLEAN = date(2027, 4, 10)    # Saturday in April 2027 — no event
ASPEN_XMAS = date(2026, 12, 26)  # Saturday, Christmas week ski peak
ASPEN_SHOULDER = date(2026, 5, 9)  # Saturday, May shoulder season


def scenario_suite() -> list[Pair]:
    return [
        Pair(
            label="Weekend vs weekday",
            description="Same luxury property in Charleston, same week; only day-of-week differs.",
            a_label="Sat 2026-07-18",
            b_label="Tue 2026-07-14",
            a=_kwargs("charleston", CH_SAT, base=380, star=4.6),
            b=_kwargs("charleston", CH_TUE, base=380, star=4.6),
        ),
        Pair(
            label="Event vs no event",
            description="Austin Saturday during SXSW vs a clean Saturday a month later. "
            "The 2027 dates deliberately exercise the recurring-event resolver — "
            "no hardcoded ISO dates for SXSW exist in the repo.",
            a_label=f"SXSW {AUS_SXSW.isoformat()}",
            b_label=AUS_CLEAN.isoformat(),
            a=_kwargs("austin", AUS_SXSW, base=260, star=4.1),
            b=_kwargs("austin", AUS_CLEAN, base=260, star=4.1),
        ),
        Pair(
            label="High season vs low season (ski market)",
            description="Aspen Christmas week vs May shoulder.",
            a_label="2026-12-26",
            b_label="2026-05-09",
            a=_kwargs("aspen", ASPEN_XMAS, base=550, star=4.4),
            b=_kwargs("aspen", ASPEN_SHOULDER, base=550, star=4.4),
        ),
        Pair(
            label="Luxury vs budget",
            description="Same Charleston Saturday night, two different operators.",
            a_label="Luxury ★4.8, base $650",
            b_label="Budget ★2.9, base $140",
            a=_kwargs("charleston", CH_SAT, base=650, star=4.8),
            b=_kwargs("charleston", CH_SAT, base=140, star=2.9),
        ),
        Pair(
            label="Short lead time vs long",
            description=f"Austin SXSW {AUS_SXSW.isoformat()} — 1 day vs 30 days out. "
            "Tight-market last-minute markup.",
            a_label="1 day before",
            b_label="30 days before",
            a={**_kwargs("austin", AUS_SXSW, base=260, star=4.1), "as_of": AUS_SXSW - timedelta(days=1)},
            b={**_kwargs("austin", AUS_SXSW, base=260, star=4.1), "as_of": AUS_SXSW - timedelta(days=30)},
        ),
    ]


def monotonicity_suite() -> list[Pair]:
    return [
        Pair(
            label="Saturday > Tuesday",
            description="Charleston leisure market, same week, no event, 30 days out.",
            a_label="Sat", b_label="Tue",
            a=_kwargs("charleston", CH_SAT, base=320, star=4.2),
            b=_kwargs("charleston", CH_TUE, base=320, star=4.2),
        ),
        Pair(
            label="Event > no event",
            description="Austin Saturday SXSW vs a non-event Saturday a month later.",
            a_label="SXSW", b_label="No event",
            a=_kwargs("austin", AUS_SXSW, base=260, star=4.1),
            b=_kwargs("austin", AUS_CLEAN, base=260, star=4.1),
        ),
        Pair(
            label="3-day lead > 30-day lead",
            description="Austin SXSW — tight-market last-minute markup via provider lead_time_factor.",
            a_label="3d before", b_label="30d before",
            a={**_kwargs("austin", AUS_SXSW, base=260, star=4.1), "as_of": AUS_SXSW - timedelta(days=3)},
            b={**_kwargs("austin", AUS_SXSW, base=260, star=4.1), "as_of": AUS_SXSW - timedelta(days=30)},
        ),
        Pair(
            label="Summer > winter (leisure market)",
            description="Charleston July vs January — classic leisure seasonality.",
            a_label="July", b_label="January",
            a=_kwargs("charleston", CH_SAT, base=320, star=4.2),
            b=_kwargs("charleston", CH_WINTER, base=320, star=4.2),
        ),
        Pair(
            label="Winter > summer (ski market)",
            description="Aspen December vs May — inverted seasonality; signals the model isn't just memorizing 'summer = high'.",
            a_label="December", b_label="May",
            a=_kwargs("aspen", ASPEN_XMAS, base=550, star=4.4),
            b=_kwargs("aspen", ASPEN_SHOULDER, base=550, star=4.4),
        ),
    ]


async def run_pair(provider: SyntheticProvider, pair: Pair) -> dict[str, Any]:
    a = await price_one(provider, **pair.a)
    b = await price_one(provider, **pair.b)
    return {
        "label": pair.label,
        "description": pair.description,
        "a_label": pair.a_label,
        "b_label": pair.b_label,
        "a_rate": a["rate"],
        "b_rate": b["rate"],
        "a_comp": a["comp_median"],
        "b_comp": b["comp_median"],
        "delta": a["rate"] - b["rate"],
        "pct": (a["rate"] - b["rate"]) / b["rate"] * 100 if b["rate"] else 0.0,
        "pass": a["rate"] > b["rate"],
    }


# ---------------------------------------------------------------------------
# Rendering.
# ---------------------------------------------------------------------------
def _ok(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def render_terminal(training: dict, holdout: dict, scenarios: list[dict], mono: list[dict]) -> str:
    lines: list[str] = []
    rule = "═" * 80
    sub = "─" * 80
    lines += [
        rule,
        "pricing-engine — model evaluation",
        f"generated {datetime.now(UTC).isoformat(timespec='seconds')}",
        rule,
        "",
        f"Training (val split, trained {training.get('trained_at', 'unknown')}):",
        f"  RMSE        ${training.get('rmse', 0):.2f}  "
        f"({training.get('rmse_pct_of_mean', 0) * 100:.2f}% of mean)",
        f"  MAPE        {training.get('mape', 0) * 100:.2f}%",
        f"  N train     {training.get('n_train', 0):,}",
        f"  N val       {training.get('n_val', 0):,}",
        "",
        f"Holdout (seed={holdout['seed']}, N={holdout['n']:,}) — unseen noise & tier assignments:",
        f"  RMSE             ${holdout['rmse']:.2f}  "
        f"({holdout['rmse'] / holdout['mean_y'] * 100:.2f}% of mean)",
        f"  MAPE             {holdout['mape'] * 100:.2f}%",
        f"  Median |err|     ${holdout['median_abs_err']:.2f}",
        f"  p90 |err|        ${holdout['p90_abs_err']:.2f}",
        f"  Max |err|        ${holdout['max_abs_err']:.2f}",
        "",
        sub,
        "Scenario sanity checks",
        sub,
    ]
    for s in scenarios:
        lines += [
            "",
            f"{s['label']}   [{_ok(s['pass'])}]",
            f"  {s['description']}",
            f"    A  {s['a_label']:30s} → ${s['a_rate']:>8.2f}   (market median ${s['a_comp']:.2f})",
            f"    B  {s['b_label']:30s} → ${s['b_rate']:>8.2f}   (market median ${s['b_comp']:.2f})",
            f"    Δ  ${s['delta']:+.2f}  ({s['pct']:+.1f}%)",
        ]
    lines += ["", sub, "Directional monotonicity checks", sub]
    passed = sum(1 for m in mono if m["pass"])
    for m in mono:
        lines += [
            f"  [{_ok(m['pass'])}] {m['label']:40s}  "
            f"${m['a_rate']:>7.2f}  vs  ${m['b_rate']:>7.2f}",
            f"         {m['description']}",
        ]
    lines += ["", f"  → {passed}/{len(mono)} monotonicity checks passed.", rule]
    return "\n".join(lines)


def render_markdown(training: dict, holdout: dict, scenarios: list[dict], mono: list[dict]) -> str:
    mono_pass = sum(1 for m in mono if m["pass"])
    scen_pass = sum(1 for s in scenarios if s["pass"])

    def mark(ok: bool) -> str:
        return "**PASS**" if ok else "**FAIL**"

    lines = [
        "# Model Evaluation",
        "",
        f"_Generated: `{datetime.now(UTC).isoformat(timespec='seconds')}`_  ",
        f"_Model trained: `{training.get('trained_at', 'unknown')}`_",
        "",
        "> Regenerate with `python -m scripts.benchmark`. This file is checked in so "
        "reviewers can see the numbers without running the code.",
        "",
        "## Headline",
        "",
        f"- **Holdout RMSE**: ${holdout['rmse']:.2f} "
        f"({holdout['rmse'] / holdout['mean_y'] * 100:.2f}% of mean rate)",
        f"- **Holdout MAPE**: {holdout['mape'] * 100:.2f}%",
        f"- **Scenario checks**: {scen_pass}/{len(scenarios)} passed",
        f"- **Monotonicity checks**: {mono_pass}/{len(mono)} passed",
        "",
        "---",
        "",
        "## 1. Holdout evaluation",
        "",
        f"Holdout data is a fresh synthetic history generated with seed `{holdout['seed']}` — "
        f"distinct from the training seed (`42`). Per-property noise realizations and tier "
        "assignments are new instances the model has never seen. Structural signals "
        "(seasonality, DOW profiles, event calendars) are unchanged, so this tests "
        "generalization to new instances of the same distribution. Distribution-shift "
        "evaluation requires real OTA data and is scoped in the roadmap.",
        "",
        "| Metric | Training (val split) | Holdout |",
        "|---|---:|---:|",
        f"| N samples | {training.get('n_val', 0):,} | {holdout['n']:,} |",
        f"| RMSE | ${training.get('rmse', 0):.2f} | ${holdout['rmse']:.2f} |",
        f"| RMSE % of mean | "
        f"{training.get('rmse_pct_of_mean', 0) * 100:.2f}% | "
        f"{holdout['rmse'] / holdout['mean_y'] * 100:.2f}% |",
        f"| MAPE | {training.get('mape', 0) * 100:.2f}% | "
        f"{holdout['mape'] * 100:.2f}% |",
        "",
        "Error distribution on holdout:",
        "",
        f"- Median absolute error: **${holdout['median_abs_err']:.2f}**",
        f"- p90 absolute error: **${holdout['p90_abs_err']:.2f}**",
        f"- Max absolute error: **${holdout['max_abs_err']:.2f}**",
        "",
        "## 2. Scenario sanity checks",
        "",
        "Five hand-picked comparisons where the directionally-correct move is obvious "
        "to a domain expert. Each scenario is run through the real in-process pipeline "
        "(Coordinator → 3 agents → feature builder → model), so lead-time effects flow "
        "through the provider the same way they would in production.",
        "",
        "| Scenario | A | B | A rate | B rate | Δ | Result |",
        "|---|---|---|---:|---:|---:|:---:|",
    ]
    for s in scenarios:
        lines.append(
            f"| {s['label']} | {s['a_label']} | {s['b_label']} | "
            f"${s['a_rate']:.2f} | ${s['b_rate']:.2f} | "
            f"${s['delta']:+.2f} ({s['pct']:+.1f}%) | {mark(s['pass'])} |"
        )

    lines += [
        "",
        "### Scenario context",
        "",
    ]
    for s in scenarios:
        lines += [f"- **{s['label']}** — {s['description']}"]

    lines += [
        "",
        "## 3. Monotonicity checks",
        "",
        "Directional relationships the model must have learned from the training data. "
        "Each is a minimal A/B that isolates a single variable so \"pass\" is unambiguous. "
        "The ski-market check (winter > summer for Aspen) is deliberate: if the model had "
        "memorized \"summer = high\" it would fail here.",
        "",
        "| Check | A rate | B rate | Result |",
        "|---|---:|---:|:---:|",
    ]
    for m in mono:
        lines.append(
            f"| {m['label']} | ${m['a_rate']:.2f} | ${m['b_rate']:.2f} | {mark(m['pass'])} |"
        )

    lines += [
        "",
        "### Check context",
        "",
    ]
    for m in mono:
        lines += [f"- **{m['label']}** — {m['description']}"]

    lines += [
        "",
        "## 4. Interpretation",
        "",
        "When holdout RMSE tracks training RMSE, the model is not overfitting — it "
        "generalizes to unseen instances at roughly the accuracy validation predicts. "
        "The directional checks confirm that the model has internalized the core "
        "revenue-management signals (day-of-week, event, seasonality, tier via "
        "star-rating+base-rate, lead-time-via-market-quotes) rather than memorizing "
        "surface patterns.",
        "",
        "### Known limitations",
        "",
        "- **`yoy_trend` is constant 1.0 in synthetic history.** A live provider would "
        "compute this from a rolling lookback and the feature would gain signal.",
        "- **Synthetic ground truth.** The supervised label is the property's *own* "
        "per-night rate from the generator — which incorporates tier, event, "
        "seasonality, compression, and lead-time effects by construction. It is *not* "
        "an observed booking outcome. Real-world validation requires A/B rate testing "
        "against booking conversion, which is roadmapped.",
        "- **Lead-time is trained via data augmentation** (each training row emitted "
        "at `days_until_checkin` ∈ {0, 7, 30} with market aggregates and label scaled "
        "by the same per-property `lead_time_factor`). A production deployment on real "
        "data would instead observe genuine booking-window rate traces from an OTA "
        "feed or warehouse.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entrypoint.
# ---------------------------------------------------------------------------
async def main_async() -> None:
    if not MODEL_PATH.exists():
        print("No model artifact found — training on synthetic history (one-time)...")
        train()
    predict_mod.load()
    training = predict_mod.metrics()

    print("Running holdout evaluation...")
    holdout = run_holdout()

    provider = SyntheticProvider()

    print("Running scenario suite...")
    scenarios = [await run_pair(provider, p) for p in scenario_suite()]

    print("Running monotonicity checks...")
    mono = [await run_pair(provider, p) for p in monotonicity_suite()]

    terminal = render_terminal(training, holdout, scenarios, mono)
    print(terminal)

    markdown = render_markdown(training, holdout, scenarios, mono)
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(markdown)
    print(f"\nWrote {DOC_PATH.relative_to(DOC_PATH.parent.parent)}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
