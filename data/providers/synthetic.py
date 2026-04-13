"""Synthetic in-memory provider.

The stored history represents "baseline advertised rates" at the time of
stay. Quoted rates for a future stay are computed at query time by
applying the lead-time curve (see `synthetic_generator.lead_time_factor`)
on top of the baseline — so the provider's runtime behavior matches how
a real OTA search behaves: the price you see today depends on how close
you are to the check-in date and how tight the market is.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

from data.locations import UnknownLocationError, resolve
from data.providers.base import CompetitorRate, DataProvider, EventSignal
from data.synthetic_generator import (
    COMPETITOR_TIERS,
    DEFAULT_CITIES,
    generate_full_history,
    lead_time_factor,
)


@lru_cache(maxsize=1)
def _history() -> pd.DataFrame:
    return generate_full_history()


class SyntheticProvider(DataProvider):
    async def competitor_rates(
        self,
        location: str,
        check_in: date,
        check_out: date,
        *,
        as_of: date | None = None,
    ) -> list[CompetitorRate]:
        canonical = resolve(location)  # raises UnknownLocationError
        as_of = as_of or date.today()

        df = _history()
        mask = (
            (df["city"] == canonical)
            & (df["date"] >= pd.Timestamp(check_in))
            & (df["date"] < pd.Timestamp(check_out))
        )
        rows = df.loc[
            mask, ["property_id", "rate", "star_rating", "date", "tier", "tightness"]
        ]
        if rows.empty:
            return []

        out: list[CompetitorRate] = []
        for r in rows.itertuples(index=False):
            stay_date = r.date.date() if hasattr(r.date, "date") else r.date
            days_until = (stay_date - as_of).days
            tier = COMPETITOR_TIERS.get(r.tier)
            sensitivity = tier.leadtime_sensitivity if tier else 1.0
            factor = lead_time_factor(days_until, float(r.tightness), sensitivity)
            out.append(
                CompetitorRate(
                    property_id=str(r.property_id),
                    rate=round(float(r.rate) * factor, 2),
                    star_rating=float(r.star_rating),
                    stay_date=stay_date,
                    tier=str(r.tier),
                )
            )
        return out

    async def local_events(
        self, location: str, check_in: date, check_out: date
    ) -> list[EventSignal]:
        canonical = resolve(location)
        profile = DEFAULT_CITIES.get(canonical)
        if profile is None:
            return []
        seen: set[str] = set()
        out: list[EventSignal] = []
        d = check_in
        while d < check_out:
            name, mag = profile.event_on(d)
            if mag > 0 and name not in seen:
                seen.add(name)
                out.append(EventSignal(name=name, magnitude=float(mag)))
            d += timedelta(days=1)
        return out

    async def historical_rates(
        self, location: str, lookback_days: int
    ) -> list[CompetitorRate]:
        canonical = resolve(location)
        df = _history()
        today = pd.Timestamp(date.today())
        cutoff = today - pd.Timedelta(days=lookback_days)
        mask = (
            (df["city"] == canonical)
            & (df["date"] >= cutoff)
            & (df["date"] <= today)
        )
        rows = df.loc[mask, ["property_id", "rate", "star_rating", "date", "tier"]]
        return [
            CompetitorRate(
                property_id=str(r.property_id),
                rate=float(r.rate),
                star_rating=float(r.star_rating),
                stay_date=r.date.date() if hasattr(r.date, "date") else r.date,
                tier=str(r.tier),
            )
            for r in rows.itertuples(index=False)
        ]


__all__ = ["SyntheticProvider", "UnknownLocationError"]
