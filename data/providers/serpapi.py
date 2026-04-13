"""SerpAPI provider stub.

This file exists to demonstrate the contract. Implementing it is a drop-in
replacement for `SyntheticProvider` — no other file in the repo needs to
change. Wire it up by:

    1. `pip install serpapi`
    2. Set SERPAPI_API_KEY in your environment.
    3. In `api/main.py`, replace `SyntheticProvider()` with `SerpAPIProvider()`.

The three async methods below are the entire surface area the pricing engine
depends on. The agents do not care whether data comes from SerpAPI, the
Booking.com affiliate API, Google Hotels, or a warehouse snapshot — as long
as the shapes match.
"""
from __future__ import annotations

import os
from datetime import date

from data.providers.base import CompetitorRate, DataProvider, EventSignal


class SerpAPIProvider(DataProvider):
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("SERPAPI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "SERPAPI_API_KEY not set. Provide it via env or constructor."
            )

    async def competitor_rates(
        self, location: str, check_in: date, check_out: date
    ) -> list[CompetitorRate]:
        # Call SerpAPI google_hotels engine with (q=location, check_in, check_out),
        # page through ads + organic results, map into CompetitorRate.
        raise NotImplementedError("Wire up SerpAPI google_hotels here.")

    async def local_events(
        self, location: str, check_in: date, check_out: date
    ) -> list[EventSignal]:
        # Call SerpAPI google_events engine, filter by date window, estimate
        # magnitude from attendance/venue capacity fields.
        raise NotImplementedError("Wire up SerpAPI google_events here.")

    async def historical_rates(
        self, location: str, lookback_days: int
    ) -> list[CompetitorRate]:
        # Historical rates are typically stored in your own warehouse after
        # collecting via a daily cron. Point this at your DB.
        raise NotImplementedError("Back this with your rate warehouse.")
