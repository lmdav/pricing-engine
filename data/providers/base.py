from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class CompetitorRate:
    property_id: str
    rate: float
    star_rating: float
    stay_date: date
    tier: str | None = None  # "budget" | "midscale" | "luxury" | None if unknown


@dataclass(frozen=True)
class EventSignal:
    name: str
    magnitude: float  # 0.0–1.0 lift over baseline demand


class DataProvider(ABC):
    """Contract for any market-data source.

    Swapping `SyntheticProvider` for a live OTA/search source (SerpAPI,
    Booking.com affiliate API, Google Hotels) is a one-file change —
    these three methods are the only surface the engine depends on.
    """

    @abstractmethod
    async def competitor_rates(
        self,
        location: str,
        check_in: date,
        check_out: date,
        *,
        as_of: date | None = None,
    ) -> list[CompetitorRate]:
        """Return per-property quoted rates for the stay window.

        `as_of` is the observation date for the quote — a search happening
        today for a stay next weekend returns different rates than the
        same search made a month ago. Providers apply lead-time pricing
        on top of stored / fetched baseline rates.
        """

    @abstractmethod
    async def local_events(
        self, location: str, check_in: date, check_out: date
    ) -> list[EventSignal]:
        ...

    @abstractmethod
    async def historical_rates(
        self, location: str, lookback_days: int
    ) -> list[CompetitorRate]:
        ...
