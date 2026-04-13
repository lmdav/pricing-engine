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


@dataclass(frozen=True)
class EventSignal:
    name: str
    magnitude: float  # 0.0–1.0, fraction of baseline demand lift


class DataProvider(ABC):
    """Contract for any market-data source. Swap `SyntheticProvider` for a real
    OTA/search provider (SerpAPI, Booking affiliate, Google Hotels) by
    implementing these three methods."""

    @abstractmethod
    async def competitor_rates(
        self, location: str, check_in: date, check_out: date
    ) -> list[CompetitorRate]:
        ...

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
