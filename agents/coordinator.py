"""Coordinator: fans out to agents in parallel, merges results.

Partial failures degrade gracefully — if `events` fails we still price
using market + seasonality with a safe default for the missing signal.
Hard failures (no competitor rates at all) surface as a 4xx upstream.
"""
from __future__ import annotations

import asyncio
import logging

from agents.base import AgentResult, PricingAgent, RequestContext

logger = logging.getLogger(__name__)


DEFAULTS: dict[str, dict] = {
    "market_rates": {
        "comp_median": 0.0,
        "comp_p25": 0.0,
        "comp_p75": 0.0,
        "comp_std": 0.0,
        "comp_count": 0,
        "occupancy_proxy": 0.5,
    },
    "events": {"has_event": 0, "event_magnitude": 0.0, "event_names": []},
    "seasonality": {
        "month_seasonality_index": 1.0,
        "yoy_trend": 1.0,
        "history_days_sampled": 0,
    },
}


class MissingMarketDataError(RuntimeError):
    pass


class Coordinator:
    def __init__(self, agents: list[PricingAgent], per_agent_timeout: float = 3.0) -> None:
        self.agents = agents
        self.timeout = per_agent_timeout

    async def _run_one(self, agent: PricingAgent, ctx: RequestContext) -> AgentResult:
        try:
            return await asyncio.wait_for(agent.run(ctx), timeout=self.timeout)
        except TimeoutError:
            logger.warning("agent %s timed out after %.1fs", agent.name, self.timeout)
            return AgentResult(
                agent=agent.name, ok=False, error=f"timeout>{self.timeout}s"
            )

    async def gather(self, ctx: RequestContext) -> tuple[dict, list[AgentResult]]:
        results = await asyncio.gather(*[self._run_one(a, ctx) for a in self.agents])

        merged: dict = {}
        for r in results:
            defaults = DEFAULTS.get(r.agent, {})
            if r.ok:
                merged.update(r.data)
            else:
                merged.update(defaults)
                logger.warning("agent %s failed: %s (using defaults)", r.agent, r.error)

        if merged.get("comp_count", 0) == 0:
            raise MissingMarketDataError(
                f"No competitor data available for location={ctx.location!r}"
            )
        return merged, list(results)
