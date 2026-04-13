import asyncio
from datetime import date

import pytest

from agents.base import AgentResult, RequestContext
from agents.coordinator import Coordinator, MissingMarketDataError


class _StubAgent:
    def __init__(self, name: str, result: AgentResult | None = None, sleep: float = 0.0):
        self.name = name
        self.result = result or AgentResult(agent=name, ok=True, data={})
        self.sleep = sleep

    async def run(self, ctx: RequestContext) -> AgentResult:
        if self.sleep:
            await asyncio.sleep(self.sleep)
        return self.result


def _ctx() -> RequestContext:
    return RequestContext(
        location="charleston",
        check_in=date(2026, 7, 18),
        check_out=date(2026, 7, 19),
        request_date=date(2026, 7, 1),
        base_rate=300.0,
        star_rating=4.2,
        room_capacity=2,
    )


@pytest.mark.asyncio
async def test_coordinator_merges_ok_results():
    agents = [
        _StubAgent(
            "market_rates",
            AgentResult(
                agent="market_rates",
                ok=True,
                data={
                    "comp_median": 310.0,
                    "comp_p25": 280.0,
                    "comp_p75": 340.0,
                    "comp_std": 20.0,
                    "comp_count": 10,
                    "occupancy_proxy": 0.7,
                },
            ),
        ),
        _StubAgent(
            "events",
            AgentResult(
                agent="events",
                ok=True,
                data={"has_event": 1, "event_magnitude": 0.4, "event_names": ["Spoleto"]},
            ),
        ),
        _StubAgent(
            "seasonality",
            AgentResult(
                agent="seasonality",
                ok=True,
                data={"month_seasonality_index": 1.15, "yoy_trend": 1.02, "history_days_sampled": 365},
            ),
        ),
    ]
    coord = Coordinator(agents)  # type: ignore[arg-type]
    merged, results = await coord.gather(_ctx())
    assert merged["comp_count"] == 10
    assert merged["has_event"] == 1
    assert all(r.ok for r in results)


@pytest.mark.asyncio
async def test_coordinator_degrades_on_partial_failure():
    agents = [
        _StubAgent(
            "market_rates",
            AgentResult(
                agent="market_rates",
                ok=True,
                data={
                    "comp_median": 310.0,
                    "comp_p25": 280.0,
                    "comp_p75": 340.0,
                    "comp_std": 20.0,
                    "comp_count": 10,
                    "occupancy_proxy": 0.7,
                },
            ),
        ),
        _StubAgent("events", AgentResult(agent="events", ok=False, error="boom")),
        _StubAgent(
            "seasonality",
            AgentResult(
                agent="seasonality",
                ok=True,
                data={"month_seasonality_index": 1.15, "yoy_trend": 1.02, "history_days_sampled": 365},
            ),
        ),
    ]
    coord = Coordinator(agents)  # type: ignore[arg-type]
    merged, results = await coord.gather(_ctx())
    assert merged["has_event"] == 0  # default
    assert merged["event_magnitude"] == 0.0
    assert any(r.agent == "events" and not r.ok for r in results)


@pytest.mark.asyncio
async def test_coordinator_raises_without_market_data():
    agents = [
        _StubAgent("market_rates", AgentResult(agent="market_rates", ok=False, error="no data")),
        _StubAgent("events", AgentResult(agent="events", ok=True, data={"has_event": 0, "event_magnitude": 0.0, "event_names": []})),
        _StubAgent("seasonality", AgentResult(agent="seasonality", ok=False, error="no hist")),
    ]
    coord = Coordinator(agents)  # type: ignore[arg-type]
    with pytest.raises(MissingMarketDataError):
        await coord.gather(_ctx())


@pytest.mark.asyncio
async def test_coordinator_enforces_timeout():
    agents = [
        _StubAgent(
            "market_rates",
            AgentResult(
                agent="market_rates",
                ok=True,
                data={
                    "comp_median": 300.0,
                    "comp_p25": 270.0,
                    "comp_p75": 330.0,
                    "comp_std": 15.0,
                    "comp_count": 8,
                    "occupancy_proxy": 0.6,
                },
            ),
        ),
        _StubAgent("events", sleep=1.0),  # exceeds 0.1s timeout below
        _StubAgent("seasonality", AgentResult(agent="seasonality", ok=True, data={"month_seasonality_index": 1.0, "yoy_trend": 1.0, "history_days_sampled": 0})),
    ]
    coord = Coordinator(agents, per_agent_timeout=0.1)  # type: ignore[arg-type]
    merged, results = await coord.gather(_ctx())
    events_result = next(r for r in results if r.agent == "events")
    assert not events_result.ok
    assert "timeout" in (events_result.error or "")
    assert merged["has_event"] == 0  # degraded default
