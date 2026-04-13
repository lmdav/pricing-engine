"""Synthetic hospitality market data generator.

Produces realistic nightly rates by layering signal components on a base rate:
  - Yearly seasonality (sinusoidal, city-profile dependent)
  - Day-of-week premium (leisure vs business cities)
  - US federal holiday spikes
  - Configurable local events
  - Per-property Gaussian noise + occasional outlier promos

The goal is a dataset rich enough to teach an XGBoost regressor the *shape* of
real pricing behaviour — so that swapping in a live OTA feed later is a
credibility upgrade, not an architectural rewrite.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import holidays
import numpy as np
import pandas as pd


@dataclass
class CityProfile:
    name: str
    base_rate: float
    is_leisure: bool = True
    seasonality_phase_days: int = 172  # summer peak for northern-hemisphere leisure
    seasonality_amplitude: float = 0.25  # fraction of base_rate
    # One-off local events: {iso_date: (name, magnitude)}
    events: dict[str, tuple[str, float]] = field(default_factory=dict)


DEFAULT_CITIES: dict[str, CityProfile] = {
    "austin": CityProfile(
        name="austin",
        base_rate=220.0,
        is_leisure=False,
        seasonality_phase_days=80,  # SXSW spring, ACL fall — shifted peak
        events={
            "2025-03-08": ("SXSW opening weekend", 0.85),
            "2025-10-04": ("ACL weekend 1", 0.70),
            "2026-03-07": ("SXSW opening weekend", 0.85),
        },
    ),
    "charleston": CityProfile(
        name="charleston",
        base_rate=280.0,
        is_leisure=True,
        seasonality_amplitude=0.35,
        events={
            "2025-05-24": ("Spoleto Festival", 0.40),
            "2026-05-23": ("Spoleto Festival", 0.40),
        },
    ),
    "aspen": CityProfile(
        name="aspen",
        base_rate=550.0,
        is_leisure=True,
        seasonality_phase_days=355,  # winter peak
        seasonality_amplitude=0.45,
        events={
            "2025-12-27": ("Christmas week peak", 0.60),
            "2026-12-27": ("Christmas week peak", 0.60),
        },
    ),
}


def _seasonality(day_of_year: int, profile: CityProfile) -> float:
    """Returns multiplicative factor around 1.0."""
    phase = 2 * np.pi * (day_of_year - profile.seasonality_phase_days) / 365.25
    return 1.0 + profile.seasonality_amplitude * np.cos(phase)


def _dow_factor(dow: int, is_leisure: bool) -> float:
    if is_leisure:
        return {0: 0.90, 1: 0.88, 2: 0.90, 3: 1.00, 4: 1.18, 5: 1.25, 6: 1.05}[dow]
    # Business cities: Tue/Wed/Thu premium, weekend discount.
    return {0: 1.02, 1: 1.12, 2: 1.15, 3: 1.10, 4: 0.95, 5: 0.80, 6: 0.82}[dow]


def generate_city_history(
    profile: CityProfile,
    start: date,
    end: date,
    n_competitors: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate per-property nightly rates over [start, end)."""
    rng = np.random.default_rng(seed + hash(profile.name) % 1000)
    us_holidays = holidays.country_holidays("US", years=range(start.year, end.year + 1))

    # Each synthetic property has a quality multiplier (star rating proxy) and noise scale.
    star_ratings = rng.uniform(2.8, 4.6, size=n_competitors).round(1)
    quality_mults = 0.75 + (star_ratings - 3.0) * 0.22
    noise_scales = rng.uniform(0.03, 0.09, size=n_competitors)

    rows = []
    day_count = (end - start).days
    for i in range(day_count):
        d = start + timedelta(days=i)
        doy = d.timetuple().tm_yday
        dow = d.weekday()

        season = _seasonality(doy, profile)
        dow_mult = _dow_factor(dow, profile.is_leisure)
        holiday_mult = 1.20 if d in us_holidays else 1.0

        event_name, event_mag = profile.events.get(d.isoformat(), ("", 0.0))
        event_mult = 1.0 + event_mag

        day_baseline = profile.base_rate * season * dow_mult * holiday_mult * event_mult

        for p_idx in range(n_competitors):
            noise = rng.normal(0, noise_scales[p_idx])
            # Occasional promo outlier
            if rng.random() < 0.02:
                noise -= 0.15
            rate = day_baseline * quality_mults[p_idx] * (1.0 + noise)
            rate = max(rate, profile.base_rate * 0.4)  # floor

            rows.append(
                {
                    "city": profile.name,
                    "date": d,
                    "property_id": f"{profile.name}_p{p_idx:02d}",
                    "rate": round(float(rate), 2),
                    "star_rating": float(star_ratings[p_idx]),
                    "dow": dow,
                    "month": d.month,
                    "is_weekend": int(dow >= 4),
                    "is_holiday": int(d in us_holidays),
                    "has_event": int(event_mag > 0),
                    "event_magnitude": float(event_mag),
                    "season_index": float(season),
                }
            )

    df = pd.DataFrame(rows)
    return df


def generate_full_history(
    start: date | None = None,
    end: date | None = None,
    cities: dict[str, CityProfile] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic history across all default cities.

    Default window: 18 months back from today, 18 months forward. The forward
    portion simulates "the market we'd be pricing into" — in a real deployment
    future rates come from the live provider, but for a self-contained demo
    we extend the synthetic market so check-in dates beyond today still price.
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


def _attach_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-(city,date) aggregates and a supervised `realized_rate` label.

    `realized_rate` = competitor_median * demand_multiplier, where the
    demand multiplier captures the "right" pricing move given market signals.
    This is the target an XGBoost regressor learns to approximate from
    individual-property features.
    """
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

    # Tight dispersion + high absolute level => sold-out market proxy.
    level_norm = df.groupby("city")["comp_median"].transform(
        lambda s: (s - s.min()) / max(s.max() - s.min(), 1e-6)
    )
    df["occupancy_proxy"] = (1.0 - df["rate_dispersion"].clip(0, 0.5) / 0.5) * 0.5 + level_norm * 0.5

    # Month seasonality index (per-city 12-bucket mean of comp_median, normalised).
    month_avg = df.groupby(["city", "month"])["comp_median"].transform("mean")
    city_avg = df.groupby("city")["comp_median"].transform("mean")
    df["month_seasonality_index"] = month_avg / city_avg

    # YoY trend: ratio of last 90d mean to prior 365d mean per city.
    df = df.sort_values(["city", "date"])
    df["yoy_trend"] = 1.0  # synthetic flat trend; a real provider can compute this.

    # Label: demand-aware target rate.
    demand_mult = (
        1.0
        + 0.15 * (df["occupancy_proxy"] - 0.5)
        + 0.10 * df["has_event"] * df["event_magnitude"]
        + 0.05 * df["is_weekend"]
    )
    df["realized_rate"] = df["comp_median"] * demand_mult

    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = generate_full_history()
    print(df.head())
    print(f"\nRows: {len(df):,}  Cities: {df.city.nunique()}  Range: {df.date.min()} → {df.date.max()}")
