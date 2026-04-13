from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from agents.base import AgentResult, RequestContext
from data.providers.base import DataProvider


class SeasonalityAgent:
    name = "seasonality"

    def __init__(self, provider: DataProvider, lookback_days: int = 540) -> None:
        self.provider = provider
        self.lookback_days = lookback_days

    async def run(self, ctx: RequestContext) -> AgentResult:
        t0 = time.perf_counter()
        try:
            history = await self.provider.historical_rates(
                ctx.location, self.lookback_days
            )
            if not history:
                return AgentResult(
                    agent=self.name,
                    ok=False,
                    error=f"no history for {ctx.location}",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )

            by_month: dict[int, list[float]] = defaultdict(list)
            for r in history:
                by_month[r.stay_date.month].append(r.rate)

            monthly_means = {m: float(np.mean(v)) for m, v in by_month.items()}
            overall = float(np.mean(list(monthly_means.values())))
            month = ctx.check_in.month
            month_index = monthly_means.get(month, overall) / overall if overall else 1.0

            # YoY trend: last 90 days mean / prior 365 days mean.
            dates = sorted({r.stay_date for r in history})
            if len(dates) >= 120:
                cutoff_recent = dates[-90]
                cutoff_prior = dates[-455] if len(dates) > 455 else dates[0]
                recent = [r.rate for r in history if r.stay_date >= cutoff_recent]
                prior = [
                    r.rate
                    for r in history
                    if cutoff_prior <= r.stay_date < cutoff_recent
                ]
                yoy = (
                    float(np.mean(recent)) / float(np.mean(prior))
                    if prior and np.mean(prior) > 0
                    else 1.0
                )
            else:
                yoy = 1.0

            return AgentResult(
                agent=self.name,
                ok=True,
                data={
                    "month_seasonality_index": float(month_index),
                    "yoy_trend": float(yoy),
                    "history_days_sampled": len(dates),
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
