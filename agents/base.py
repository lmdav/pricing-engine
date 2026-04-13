from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol


@dataclass(frozen=True)
class RequestContext:
    """Everything an agent needs from the incoming pricing request."""

    location: str
    check_in: date
    check_out: date
    request_date: date
    base_rate: float
    star_rating: float
    room_capacity: int


@dataclass
class AgentResult:
    agent: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    latency_ms: float = 0.0


class PricingAgent(Protocol):
    name: str

    async def run(self, ctx: RequestContext) -> AgentResult:
        ...
