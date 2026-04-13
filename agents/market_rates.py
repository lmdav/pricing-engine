from __future__ import annotations

import time

import numpy as np

from agents.base import AgentResult, RequestContext
from data.providers.base import DataProvider


class MarketRatesAgent:
    name = "market_rates"

    def __init__(self, provider: DataProvider) -> None:
        self.provider = provider

    async def run(self, ctx: RequestContext) -> AgentResult:
        t0 = time.perf_counter()
        try:
            rates = await self.provider.competitor_rates(
                ctx.location, ctx.check_in, ctx.check_out
            )
            if not rates:
                return AgentResult(
                    agent=self.name,
                    ok=False,
                    error=f"no competitor rates for {ctx.location}",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            values = np.array([r.rate for r in rates], dtype=float)
            comp_median = float(np.median(values))
            comp_p25 = float(np.quantile(values, 0.25))
            comp_p75 = float(np.quantile(values, 0.75))
            comp_std = float(np.std(values))
            dispersion = (comp_p75 - comp_p25) / comp_median if comp_median else 0.0
            # Occupancy proxy: tight dispersion + high level → sold out.
            level = min(comp_median / (ctx.base_rate * 2.0), 1.0)
            occupancy_proxy = (1.0 - min(dispersion / 0.5, 1.0)) * 0.5 + level * 0.5

            return AgentResult(
                agent=self.name,
                ok=True,
                data={
                    "comp_median": comp_median,
                    "comp_p25": comp_p25,
                    "comp_p75": comp_p75,
                    "comp_std": comp_std,
                    "comp_count": int(len({r.property_id for r in rates})),
                    "occupancy_proxy": float(occupancy_proxy),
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
