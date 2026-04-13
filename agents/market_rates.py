from __future__ import annotations

import time

import numpy as np

from agents.base import AgentResult, RequestContext
from data.providers.base import DataProvider
from data.synthetic_generator import occupancy_proxy_from_market


class MarketRatesAgent:
    name = "market_rates"

    def __init__(self, provider: DataProvider) -> None:
        self.provider = provider

    async def run(self, ctx: RequestContext) -> AgentResult:
        t0 = time.perf_counter()
        try:
            rates = await self.provider.competitor_rates(
                ctx.location,
                ctx.check_in,
                ctx.check_out,
                as_of=ctx.request_date,
            )
            if not rates:
                return AgentResult(
                    agent=self.name,
                    ok=False,
                    error=f"no competitor rates for {ctx.location!r}",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            values = np.array([r.rate for r in rates], dtype=float)
            comp_median = float(np.median(values))
            comp_p25 = float(np.quantile(values, 0.25))
            comp_p75 = float(np.quantile(values, 0.75))
            comp_std = float(np.std(values))
            occupancy = occupancy_proxy_from_market(comp_p25, comp_p75, comp_median)

            return AgentResult(
                agent=self.name,
                ok=True,
                data={
                    "comp_median": comp_median,
                    "comp_p25": comp_p25,
                    "comp_p75": comp_p75,
                    "comp_std": comp_std,
                    "comp_count": int(len({r.property_id for r in rates})),
                    "occupancy_proxy": occupancy,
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
