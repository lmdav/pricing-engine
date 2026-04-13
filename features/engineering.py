"""Feature engineering.

Every feature here has a hospitality-pricing rationale. If you cannot defend
why a feature is in this vector, it should not be here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

FEATURE_NAMES: list[str] = [
    # Temporal
    "day_of_week",
    "month",
    "is_weekend",
    "days_until_checkin",
    "stay_length",
    # Market
    "comp_median",
    "comp_p25",
    "comp_p75",
    "comp_std",
    "comp_count",
    # Demand proxies
    "occupancy_proxy",
    "rate_dispersion",
    # Event
    "has_event",
    "event_magnitude",
    # Seasonality
    "month_seasonality_index",
    "yoy_trend",
    # Property
    "star_rating",
    "room_capacity",
    "base_rate",
]


@dataclass
class MarketContext:
    # Property
    base_rate: float
    star_rating: float
    room_capacity: int
    # Stay
    check_in: date
    check_out: date
    request_date: date
    # Market (from agents)
    comp_median: float
    comp_p25: float
    comp_p75: float
    comp_std: float
    comp_count: int
    occupancy_proxy: float
    # Event (from agents)
    has_event: int
    event_magnitude: float
    # Seasonality (from agents)
    month_seasonality_index: float
    yoy_trend: float


def build_features(ctx: MarketContext) -> np.ndarray:
    dow = ctx.check_in.weekday()
    month = ctx.check_in.month
    is_weekend = int(dow >= 4)
    days_until = max((ctx.check_in - ctx.request_date).days, 0)
    stay_length = max((ctx.check_out - ctx.check_in).days, 1)
    rate_dispersion = (
        (ctx.comp_p75 - ctx.comp_p25) / ctx.comp_median if ctx.comp_median else 0.0
    )

    vec = np.array(
        [
            dow,
            month,
            is_weekend,
            days_until,
            stay_length,
            ctx.comp_median,
            ctx.comp_p25,
            ctx.comp_p75,
            ctx.comp_std,
            ctx.comp_count,
            ctx.occupancy_proxy,
            rate_dispersion,
            ctx.has_event,
            ctx.event_magnitude,
            ctx.month_seasonality_index,
            ctx.yoy_trend,
            ctx.star_rating,
            ctx.room_capacity,
            ctx.base_rate,
        ],
        dtype=np.float32,
    )
    assert vec.shape[0] == len(FEATURE_NAMES)
    return vec
