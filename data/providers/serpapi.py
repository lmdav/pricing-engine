"""SerpAPI provider stub.

Implementing this is a drop-in replacement for `SyntheticProvider` — no
other file in the repo changes. Wire it up by:

    1. `pip install serpapi`
    2. Set SERPAPI_API_KEY in the environment.
    3. In `api/main.py`, replace `SyntheticProvider()` with `SerpAPIProvider()`.

Note on `as_of`: Google Hotels ad inventory is always quoted "as of now",
so for a live implementation you can ignore `as_of` in `competitor_rates`
and let SerpAPI's response define the quoted rate at query time. `as_of`
is still meaningful for `historical_rates` (your warehouse) and for
back-testing.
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
        self,
        location: str,
        check_in: date,
        check_out: date,
        *,
        as_of: date | None = None,
    ) -> list[CompetitorRate]:
        # Call SerpAPI's google_hotels engine with (q=location, check_in,
        # check_out). Page through ads + organic results. Map each property
        # into a CompetitorRate. Use the hotel class (star rating) to infer
        # tier: <3.5 → budget, <4.3 → midscale, else luxury.
        raise NotImplementedError("Wire up SerpAPI google_hotels here.")

    async def local_events(
        self, location: str, check_in: date, check_out: date
    ) -> list[EventSignal]:
        # Call SerpAPI's google_events engine, filter to the date window,
        # estimate magnitude from venue capacity / attendance fields.
        raise NotImplementedError("Wire up SerpAPI google_events here.")

    async def historical_rates(
        self, location: str, lookback_days: int
    ) -> list[CompetitorRate]:
        # Historical rates come from your own warehouse, populated by a
        # daily cron that snapshots live quotes. Point this at that DB.
        raise NotImplementedError("Back this with your rate warehouse.")
