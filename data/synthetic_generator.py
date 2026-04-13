"""Synthetic hospitality market generator.

The goal is not "numbers that vaguely look like prices." The goal is a
dataset a reviewer can read and recognize as a faithful reduction of the
real mechanics a revenue manager tracks every day:

  1.  Latent *market tightness* per (city, night), driven by seasonality,
      day-of-week, US holidays, and named events. Tightness is the single
      force that pushes rates up and dispersion down.

  2.  *Competitor tiers* — budget, midscale, luxury — each with its own
      rate multiplier, noise scale, promo frequency, event elasticity,
      and last-minute sensitivity. This is how a real market looks:
      Motel 6 and the Four Seasons respond to SXSW very differently.

  3.  *Day-of-week* profiles that branch by city type. Pure leisure
      (Aspen) peaks Fri–Sat. Convention cities (Austin, Charleston) get
      a second Tue–Wed bump on top of the leisure weekend. Austin runs
      both demand segments simultaneously, so the resulting curve is
      bimodal.

  4.  *Lead-time curves* applied at provider query time, not baked into
      history. Inside 7 days, tight markets mark up. Inside 48 hours,
      tight markets mark up hard. Soft markets discount modestly (hotels
      protect ADR; they don't fire-sale). Sensitivity scales by tier:
      budget barely moves, luxury moves most.

  5.  *Dispersion inversely correlates with tightness*. When a market
      is selling out, everyone is at their rate cap and the p25–p75
      band compresses. The generator enforces this structurally:
      per-property noise scale is multiplied by (1 − 0.55·tightness).

  6.  *Occupancy proxy is market-derived*, using the same dispersion-based
      formula the `MarketRatesAgent` uses at inference time. Training
      and inference see the same feature distribution.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import holidays
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Tiered competitor profiles.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CompetitorTier:
    name: str
    rate_multiplier: float       # applied to city baseline
    noise_scale: float           # per-property Gaussian σ on rate
    leadtime_sensitivity: float  # 0.4 (budget) ↔ 1.3 (luxury)
    promo_probability: float     # chance of a deep outlier discount on any given night
    weight: float                # share of the market in this tier
    star_bounds: tuple[float, float]


COMPETITOR_TIERS: dict[str, CompetitorTier] = {
    "budget": CompetitorTier(
        name="budget",
        rate_multiplier=0.62,
        noise_scale=0.095,
        leadtime_sensitivity=0.35,
        promo_probability=0.030,
        weight=0.35,
        star_bounds=(2.5, 3.4),
    ),
    "midscale": CompetitorTier(
        name="midscale",
        rate_multiplier=1.00,
        noise_scale=0.055,
        leadtime_sensitivity=1.00,
        promo_probability=0.015,
        weight=0.45,
        star_bounds=(3.3, 4.1),
    ),
    "luxury": CompetitorTier(
        name="luxury",
        rate_multiplier=1.85,
        noise_scale=0.035,
        leadtime_sensitivity=1.30,
        promo_probability=0.005,
        weight=0.20,
        star_bounds=(4.3, 4.9),
    ),
}


# Compression: in a tight market the *rate ladder* narrows. The $99 room
# disappears before the $500 suite does, so on sold-out nights budget rates
# get pulled up the ladder more than luxury does. Empirically this is how
# STAR reports show markets behave during compression events.
_TIER_COMPRESSION = {"budget": 0.38, "midscale": 0.18, "luxury": 0.02}


# ---------------------------------------------------------------------------
# Recurring events.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RecurringEvent:
    """Annual event placed by calendar rule, expanded to concrete dates per year.

    Events recur forever — hardcoding per-year ISO dates was the original
    design and it silently failed for any year that wasn't in the registry.
    The rules below work for any past or future year.

    Place the event with exactly one of:
      - `day`: fixed day of month (e.g. Christmas week = Dec 22)
      - `nth_weekday`: (nth, weekday) — e.g. (2, 4) = 2nd Friday of the month.
        `weekday` follows Python's `date.weekday()` convention (Mon=0 ... Sun=6).

    `duration_days` is the inclusive window starting from the computed date.
    `magnitude` is the demand lift applied uniformly over the window —
    keeping a single magnitude per rule is a deliberate simplification;
    multi-phase events (e.g. SXSW opening weekend vs. conference week) are
    expressed as two RecurringEvent entries with different magnitudes.
    """

    name: str
    magnitude: float
    month: int
    day: int | None = None
    nth_weekday: tuple[int, int] | None = None
    duration_days: int = 1

    def __post_init__(self) -> None:
        if (self.day is None) == (self.nth_weekday is None):
            raise ValueError(
                f"{self.name!r}: specify exactly one of `day` or `nth_weekday`."
            )
        if not 1 <= self.month <= 12:
            raise ValueError(f"{self.name!r}: month must be 1–12.")
        if self.duration_days < 1:
            raise ValueError(f"{self.name!r}: duration_days must be ≥ 1.")

    def _start_for_year(self, year: int) -> date | None:
        try:
            if self.day is not None:
                return date(year, self.month, self.day)
            nth, weekday = self.nth_weekday  # type: ignore[misc]
            first = date(year, self.month, 1)
            offset = (weekday - first.weekday()) % 7
            return first + timedelta(days=offset + 7 * (nth - 1))
        except ValueError:
            return None  # e.g. Feb 30, or 5th Friday that doesn't exist

    def occurs_on(self, d: date) -> tuple[str, float] | None:
        # A duration can straddle the year boundary (Christmas week runs
        # Dec 22 → Jan ~1), so we check both the current and prior year's
        # placements.
        for year in (d.year, d.year - 1):
            start = self._start_for_year(year)
            if start is None:
                continue
            if start <= d < start + timedelta(days=self.duration_days):
                return (self.name, self.magnitude)
        return None


# ---------------------------------------------------------------------------
# City profiles.
# ---------------------------------------------------------------------------
@dataclass
class CityProfile:
    name: str
    base_rate: float
    is_leisure: bool = True
    is_convention: bool = False
    seasonality_phase_days: int = 172  # summer peak for N-hemisphere leisure
    seasonality_amplitude: float = 0.25  # fraction of baseline
    events: tuple[RecurringEvent, ...] = field(default_factory=tuple)

    def event_on(self, d: date) -> tuple[str, float]:
        """Return the highest-magnitude event occurring on `d`, or ("", 0.0).

        When multiple events overlap on a single day (rare but possible,
        e.g. SXSW opening weekend + a random city festival), the stronger
        one wins — that's the signal a revenue manager would actually
        price against.
        """
        best: tuple[str, float] = ("", 0.0)
        for event in self.events:
            hit = event.occurs_on(d)
            if hit and hit[1] > best[1]:
                best = hit
        return best


DEFAULT_CITIES: dict[str, CityProfile] = {
    "austin": CityProfile(
        name="austin",
        base_rate=220.0,
        is_leisure=True,
        is_convention=True,           # convention center + tech business travel
        seasonality_phase_days=80,    # SXSW spring, ACL fall — earlier peak
        seasonality_amplitude=0.18,
        events=(
            # SXSW runs ~9 days starting the 2nd Friday of March. In some
            # years the real festival starts the 1st Friday instead (when
            # that Friday falls late enough in the month); this rule lands
            # solidly in the right week regardless.
            RecurringEvent(
                name="SXSW",
                magnitude=0.80,
                month=3,
                nth_weekday=(2, 4),
                duration_days=9,
            ),
            # Austin City Limits — two consecutive Fri–Sun weekends in early October.
            RecurringEvent(
                name="ACL weekend 1",
                magnitude=0.70,
                month=10,
                nth_weekday=(1, 4),
                duration_days=3,
            ),
            RecurringEvent(
                name="ACL weekend 2",
                magnitude=0.65,
                month=10,
                nth_weekday=(2, 4),
                duration_days=3,
            ),
        ),
    ),
    "charleston": CityProfile(
        name="charleston",
        base_rate=280.0,
        is_leisure=True,
        is_convention=True,           # Charleston Area Convention Center
        seasonality_amplitude=0.35,
        events=(
            RecurringEvent(
                name="Spoleto Festival",
                magnitude=0.40,
                month=5,
                day=24,
                duration_days=10,
            ),
        ),
    ),
    "aspen": CityProfile(
        name="aspen",
        base_rate=550.0,
        is_leisure=True,
        is_convention=False,
        seasonality_phase_days=355,   # winter peak
        seasonality_amplitude=0.45,
        events=(
            RecurringEvent(
                name="Christmas week peak",
                magnitude=0.60,
                month=12,
                day=22,
                duration_days=10,
            ),
        ),
    ),
}


# ---------------------------------------------------------------------------
# Signal primitives.
# ---------------------------------------------------------------------------
def _seasonality(day_of_year: int, profile: CityProfile) -> float:
    """Sinusoidal multiplier around 1.0. Peak at seasonality_phase_days."""
    phase = 2 * np.pi * (day_of_year - profile.seasonality_phase_days) / 365.25
    return 1.0 + profile.seasonality_amplitude * np.cos(phase)


_LEISURE_DOW = {0: -0.10, 1: -0.12, 2: -0.10, 3: 0.00, 4: 0.18, 5: 0.25, 6: 0.05}
_CONVENTION_DOW = {0: 0.02, 1: 0.12, 2: 0.15, 3: 0.10, 4: -0.05, 5: -0.20, 6: -0.18}


def _dow_lift(dow: int, profile: CityProfile) -> float:
    """Centered DOW lift ∈ roughly [-0.20, +0.25].

    Convention-AND-leisure cities (Austin, Charleston) take the max of the
    two profiles plus a small blend — meaning both Tue/Wed business nights
    AND Fri/Sat leisure nights clear high. Pure leisure or pure business
    cities use a single profile.
    """
    if profile.is_leisure and profile.is_convention:
        a, b = _LEISURE_DOW[dow], _CONVENTION_DOW[dow]
        return max(a, b) * 0.80 + (a + b) * 0.10
    if profile.is_convention:
        return _CONVENTION_DOW[dow]
    return _LEISURE_DOW[dow]


def _tightness(profile: CityProfile, d: date, us_holidays: holidays.HolidayBase) -> float:
    """Latent market tightness ∈ (0, 1) for a (city, date).

    Drives: baseline rate level ↑, per-property noise ↓ (→ dispersion ↓),
    lead-time markup steepness ↑, occupancy proxy ↑.
    """
    doy = d.timetuple().tm_yday
    dow = d.weekday()
    season_lift = _seasonality(doy, profile) - 1.0
    dow_lift = _dow_lift(dow, profile)
    holiday_lift = 0.20 if d in us_holidays else 0.0
    _, event_lift = profile.event_on(d)

    # Weighted sum → logistic to [0, 1]. Weights were tuned so that:
    #   • ordinary Tuesday in Aspen summer ≈ 0.25
    #   • SXSW Saturday in Austin          ≈ 0.95
    z = 2.8 * season_lift + 2.2 * dow_lift + 1.6 * holiday_lift + 2.0 * event_lift
    return 1.0 / (1.0 + math.exp(-z))


def lead_time_factor(
    days_until_checkin: int,
    tightness: float,
    tier_sensitivity: float = 1.0,
) -> float:
    """Multiplier applied to a rate given booking lead time.

    Curve (tightness=t, centered at t=0.4 — below this, the market is soft
    and discounts modestly; above, rates climb as check-in approaches):

        30+ days   neutral
        14–29 d    mild: ±0.03·(t−0.4)
         7–13 d    moderate: ±0.06·(t−0.4)
         3–6  d    steep:   ±0.14·(t−0.4)
         1–2  d    last-minute: ±0.30·(t−0.4)
         0    d    walk-in:     ±0.45·(t−0.4)

    Per-tier `tier_sensitivity` scales the deviation from 1.0. Budget
    properties (0.35) barely react — motels fill with drive-up demand.
    Luxury properties (1.30) move most — OTA rate parity plus automated
    revenue management squeezes every last dollar out of a sold-out night.
    """
    d = max(days_until_checkin, 0)
    pivot = tightness - 0.4  # tight markets: positive; soft: negative

    if d >= 30:
        raw_lift = 0.0
    elif d >= 14:
        raw_lift = 0.03 * pivot
    elif d >= 7:
        raw_lift = 0.06 * pivot
    elif d >= 3:
        raw_lift = 0.14 * pivot
    elif d >= 1:
        raw_lift = 0.30 * pivot
    else:
        raw_lift = 0.45 * pivot

    return 1.0 + raw_lift * tier_sensitivity


# ---------------------------------------------------------------------------
# Generator.
# ---------------------------------------------------------------------------
def _assign_tiers(
    rng: np.random.Generator, n_competitors: int
) -> tuple[list[CompetitorTier], np.ndarray]:
    """Assign each synthetic competitor to a tier and a star rating.

    Uses stratified allocation (round(weight·N) per tier, shuffled) rather
    than independent draws — with only ~18 competitors per city, pure
    random sampling yields wild deviations from declared weights.
    Real markets have a stable tier mix; our generator should too.
    """
    names = list(COMPETITOR_TIERS)
    raw_counts = np.array(
        [COMPETITOR_TIERS[n].weight * n_competitors for n in names]
    )
    counts = np.floor(raw_counts).astype(int)
    remainder = n_competitors - counts.sum()
    if remainder > 0:
        # Distribute leftover slots to tiers with largest fractional parts.
        order = np.argsort(-(raw_counts - counts))
        for i in order[:remainder]:
            counts[i] += 1

    chosen: list[str] = []
    for name, c in zip(names, counts, strict=True):
        chosen.extend([name] * int(c))
    rng.shuffle(chosen)

    tiers = [COMPETITOR_TIERS[n] for n in chosen]
    stars = np.array(
        [round(float(rng.uniform(*t.star_bounds)), 1) for t in tiers]
    )
    return tiers, stars


def _stable_city_seed(name: str) -> int:
    """Deterministic per-city seed offset.

    `hash()` on strings is salted per Python process (PYTHONHASHSEED), which
    makes RNG reproducibility across test runs impossible. This tiny hasher
    is process-independent.
    """
    return sum((i + 1) * ord(c) for i, c in enumerate(name)) % 10_000


def generate_city_history(
    profile: CityProfile,
    start: date,
    end: date,
    n_competitors: int = 18,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate per-property nightly rates for [start, end)."""
    rng = np.random.default_rng(seed + _stable_city_seed(profile.name))
    us_holidays = holidays.country_holidays(
        "US", years=range(start.year, end.year + 1)
    )
    tiers, star_ratings = _assign_tiers(rng, n_competitors)
    per_property_noise_mult = rng.uniform(0.8, 1.2, n_competitors)

    rows: list[dict] = []
    day_count = (end - start).days
    for i in range(day_count):
        d = start + timedelta(days=i)
        doy = d.timetuple().tm_yday
        dow = d.weekday()
        tightness = _tightness(profile, d, us_holidays)
        season_mult = _seasonality(doy, profile)
        dow_lift = _dow_lift(dow, profile)
        holiday_lift = 0.20 if d in us_holidays else 0.0
        event_name, event_mag = profile.event_on(d)

        # Midscale baseline advertised rate for the night.
        baseline = (
            profile.base_rate
            * season_mult
            * (1.0 + dow_lift)
            * (1.0 + holiday_lift)
            * (1.0 + event_mag)
        )

        for p_idx in range(n_competitors):
            tier = tiers[p_idx]
            # Compression: tight markets pull budget rates up the ladder more
            # than luxury, collapsing the p25–p75 band toward the median.
            # This single mechanism handles both "high-demand DOW" and
            # "event night" compression — events push tightness up, and
            # tightness drives compression. No separate event-elasticity
            # knob; STAR data shows rate-ladder compression, not tier-level
            # amplification, is the real signature of revenue-management
            # response.
            compression_lift = 1.0 + tightness * _TIER_COMPRESSION[tier.name]
            # Tight markets also compress within-tier dispersion.
            noise_scale = (
                tier.noise_scale
                * per_property_noise_mult[p_idx]
                * (1.0 - 0.70 * tightness)
            )
            eps = float(rng.normal(0.0, noise_scale))
            if rng.random() < tier.promo_probability:
                eps -= 0.12

            rate = (
                baseline
                * tier.rate_multiplier
                * compression_lift
                * (1.0 + eps)
            )
            rate = max(rate, profile.base_rate * tier.rate_multiplier * 0.45)

            rows.append(
                {
                    "city": profile.name,
                    "date": d,
                    "property_id": f"{profile.name}_p{p_idx:02d}",
                    "tier": tier.name,
                    "rate": round(float(rate), 2),
                    "star_rating": float(star_ratings[p_idx]),
                    "dow": dow,
                    "month": d.month,
                    "is_weekend": int(dow >= 4),
                    "is_holiday": int(d in us_holidays),
                    "has_event": int(event_mag > 0),
                    "event_magnitude": float(event_mag),
                    "season_index": float(season_mult),
                    "tightness": float(tightness),
                }
            )

    return pd.DataFrame(rows)


def generate_full_history(
    start: date | None = None,
    end: date | None = None,
    cities: dict[str, CityProfile] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic history across all default cities.

    Default window: ±18 months from today. The forward portion simulates
    the market we'd price into; in production the live provider serves
    future rates and this forward simulation is unnecessary.
    """
    today = date.today()
    end = end or (today + timedelta(days=548))
    start = start or (today - timedelta(days=548))
    cities = cities or DEFAULT_CITIES

    frames = [
        generate_city_history(profile, start, end, seed=seed)
        for profile in cities.values()
    ]
    df = pd.concat(frames, ignore_index=True)
    return _attach_market_features(df)


# Calibration anchors for the occupancy proxy. The structural p25/median
# ratio for a tier-mixed market (budget at 0.62× baseline) hovers near 0.60;
# a fully-compressed sold-out market pulls that ratio toward 0.95 as budget
# hotels catch up. The proxy maps [0.60 → 0.02] ... [0.95 → 0.98].
_OCCUPANCY_ANCHOR_SOFT = 0.60
_OCCUPANCY_ANCHOR_TIGHT = 0.95


def occupancy_proxy_from_market(
    comp_p25: float, comp_p75: float, comp_median: float
) -> float:
    """Single source of truth for the occupancy proxy.

    Signal: **the p25/median ratio**. When a market is compressing, budget
    hotels are the first to sell out — the bottom of the rate ladder rises
    toward the median. This is more robust than the full p25–p75 spread,
    which can widen *both* during soft periods (noise dominates) and during
    event peaks (luxury p75 spikes outpace the median). Anchoring on the
    lower half isolates the genuine supply-tightness signature.

    `comp_p75` is accepted for API compatibility with generic
    `(p25, p75, median)` callers but intentionally not used. Used by both
    `_attach_market_features` (training) and `MarketRatesAgent` (inference)
    so training and serving see the same distribution.
    """
    del comp_p75  # see docstring
    if comp_median <= 0:
        return 0.5
    lower_ratio = comp_p25 / comp_median
    span = _OCCUPANCY_ANCHOR_TIGHT - _OCCUPANCY_ANCHOR_SOFT
    raw = (lower_ratio - _OCCUPANCY_ANCHOR_SOFT) / span
    return float(max(0.02, min(0.98, raw)))


def _attach_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-(city, date) market aggregates and the supervised label."""
    # Normalize date column to datetime64 so all downstream comparisons with
    # pd.Timestamp are type-consistent.
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    agg = (
        df.groupby(["city", "date"])["rate"]
        .agg(
            comp_median="median",
            comp_p25=lambda s: s.quantile(0.25),
            comp_p75=lambda s: s.quantile(0.75),
            comp_std="std",
            comp_count="count",
        )
        .reset_index()
    )
    df = df.merge(agg, on=["city", "date"], how="left")

    dispersion = (df["comp_p75"] - df["comp_p25"]) / df["comp_median"].replace(0, np.nan)
    df["rate_dispersion"] = dispersion.fillna(0.0)

    # Same formula at train and serve time (see occupancy_proxy_from_market docstring).
    lower_ratio = df["comp_p25"] / df["comp_median"].replace(0, np.nan)
    span = _OCCUPANCY_ANCHOR_TIGHT - _OCCUPANCY_ANCHOR_SOFT
    df["occupancy_proxy"] = np.clip(
        (lower_ratio.fillna(_OCCUPANCY_ANCHOR_SOFT) - _OCCUPANCY_ANCHOR_SOFT) / span,
        0.02,
        0.98,
    )

    month_avg = df.groupby(["city", "month"])["comp_median"].transform("mean")
    city_avg = df.groupby("city")["comp_median"].transform("mean")
    df["month_seasonality_index"] = month_avg / city_avg
    df["yoy_trend"] = 1.0  # synthetic flat trend; a real provider computes this.

    # Supervised label: the revenue-maximizing rate in hindsight given the
    # full market context. Pinned to the market median with demand-aware
    # adjustments. The model learns to reproduce this from observable
    # features alone.
    df["realized_rate"] = df["comp_median"] * (
        1.0
        + 0.22 * (df["occupancy_proxy"] - 0.5)
        + 0.05 * df["is_weekend"]
        + 0.14 * df["has_event"] * df["event_magnitude"]
    )

    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = generate_full_history()
    print(df.head())
    print(
        f"\nrows={len(df):,}  cities={df.city.nunique()}  "
        f"range={df.date.min()} → {df.date.max()}"
    )
    print("\nTier mix:")
    print(df.groupby(["city", "tier"]).size().unstack(fill_value=0))
    print("\nOccupancy vs dispersion (per-city correlation):")
    for c in df.city.unique():
        sub = df[df.city == c]
        r = np.corrcoef(sub.occupancy_proxy, sub.rate_dispersion)[0, 1]
        print(f"  {c:12s} corr(occupancy, dispersion) = {r:+.3f}")
