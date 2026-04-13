from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

from data.providers.base import CompetitorRate, DataProvider, EventSignal
from data.synthetic_generator import DEFAULT_CITIES, generate_full_history


@lru_cache(maxsize=1)
def _history() -> pd.DataFrame:
    return generate_full_history()


class SyntheticProvider(DataProvider):
    """In-memory provider backed by the synthetic generator.

    Designed to be indistinguishable from a real provider at the call site:
    same async signature, same return shapes. Replace with `SerpAPIProvider`
    (or equivalent) to go live without touching agents, features, or the API.
    """

    async def competitor_rates(
        self, location: str, check_in: date, check_out: date
    ) -> list[CompetitorRate]:
        df = _history()
        mask = (
            (df.city == location.lower())
            & (df.date >= check_in)
            & (df.date < check_out)
        )
        rows = df.loc[mask, ["property_id", "rate", "star_rating", "date"]]
        return [
            CompetitorRate(
                property_id=r.property_id,
                rate=float(r.rate),
                star_rating=float(r.star_rating),
                stay_date=r.date,
            )
            for r in rows.itertuples(index=False)
        ]

    async def local_events(
        self, location: str, check_in: date, check_out: date
    ) -> list[EventSignal]:
        profile = DEFAULT_CITIES.get(location.lower())
        if profile is None:
            return []
        out: list[EventSignal] = []
        d = check_in
        while d < check_out:
            hit = profile.events.get(d.isoformat())
            if hit:
                name, mag = hit
                out.append(EventSignal(name=name, magnitude=float(mag)))
            d += timedelta(days=1)
        return out

    async def historical_rates(
        self, location: str, lookback_days: int
    ) -> list[CompetitorRate]:
        df = _history()
        end = df.date.max()
        start = end - timedelta(days=lookback_days)
        mask = (df.city == location.lower()) & (df.date >= start) & (df.date <= end)
        rows = df.loc[mask, ["property_id", "rate", "star_rating", "date"]]
        return [
            CompetitorRate(
                property_id=r.property_id,
                rate=float(r.rate),
                star_rating=float(r.star_rating),
                stay_date=r.date,
            )
            for r in rows.itertuples(index=False)
        ]
