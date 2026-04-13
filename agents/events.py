from __future__ import annotations

import time

from agents.base import AgentResult, RequestContext
from data.providers.base import DataProvider


class EventsAgent:
    name = "events"

    def __init__(self, provider: DataProvider) -> None:
        self.provider = provider

    async def run(self, ctx: RequestContext) -> AgentResult:
        t0 = time.perf_counter()
        try:
            events = await self.provider.local_events(
                ctx.location, ctx.check_in, ctx.check_out
            )
            has_event = int(bool(events))
            magnitude = max((e.magnitude for e in events), default=0.0)
            names = [e.name for e in events]
            return AgentResult(
                agent=self.name,
                ok=True,
                data={
                    "has_event": has_event,
                    "event_magnitude": float(magnitude),
                    "event_names": names,
                },
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as e:
            return AgentResult(
                agent=self.name,
                ok=False,
                error=f"{type(e).__name__}: {e}",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
