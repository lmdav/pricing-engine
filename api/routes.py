from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request

from agents.base import RequestContext
from agents.coordinator import Coordinator, MissingMarketDataError
from api.schemas import (
    AgentStatus,
    ConfidenceInterval,
    HealthResponse,
    PriceRequest,
    PriceResponse,
    Reasoning,
)
from data.locations import UnknownLocationError, resolve
from features.engineering import MarketContext, build_features
from model import predict as predict_mod

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if predict_mod.is_loaded() else "degraded",
        model_loaded=predict_mod.is_loaded(),
    )


@router.get("/model/info")
async def model_info() -> dict:
    if not predict_mod.is_loaded():
        raise HTTPException(status_code=503, detail="model not loaded")
    return predict_mod.metrics()


@router.post("/price", response_model=PriceResponse)
async def price(req: PriceRequest, request: Request) -> PriceResponse:
    coordinator: Coordinator = request.app.state.coordinator

    try:
        canonical_location = resolve(req.location)
    except UnknownLocationError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    ctx = RequestContext(
        location=canonical_location,
        check_in=req.check_in,
        check_out=req.check_out,
        request_date=datetime.now(UTC).date(),
        base_rate=req.base_rate,
        star_rating=req.star_rating,
        room_capacity=req.capacity,
    )

    try:
        merged, agent_results = await coordinator.gather(ctx)
    except MissingMarketDataError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    market_ctx = MarketContext(
        base_rate=req.base_rate,
        star_rating=req.star_rating,
        room_capacity=req.capacity,
        check_in=req.check_in,
        check_out=req.check_out,
        request_date=ctx.request_date,
        comp_median=merged["comp_median"],
        comp_p25=merged["comp_p25"],
        comp_p75=merged["comp_p75"],
        comp_std=merged["comp_std"],
        comp_count=merged["comp_count"],
        occupancy_proxy=merged["occupancy_proxy"],
        has_event=merged["has_event"],
        event_magnitude=merged["event_magnitude"],
        month_seasonality_index=merged["month_seasonality_index"],
        yoy_trend=merged["yoy_trend"],
    )
    features = build_features(market_ctx)
    rec = predict_mod.predict(features)

    reasoning = Reasoning(
        market_context={
            "comp_median": round(merged["comp_median"], 2),
            "comp_p25": round(merged["comp_p25"], 2),
            "comp_p75": round(merged["comp_p75"], 2),
            "comp_count": merged["comp_count"],
            "occupancy_proxy": round(merged["occupancy_proxy"], 3),
        },
        event_factors={
            "has_event": bool(merged["has_event"]),
            "event_magnitude": round(merged["event_magnitude"], 3),
            "event_names": merged.get("event_names", []),
        },
        seasonality_factors={
            "month_seasonality_index": round(merged["month_seasonality_index"], 3),
            "yoy_trend": round(merged["yoy_trend"], 3),
        },
        top_feature_contributions=rec.top_features,
    )

    return PriceResponse(
        property_id=req.property_id,
        location=req.location,
        check_in=req.check_in,
        check_out=req.check_out,
        recommended_rate=rec.rate,
        confidence_interval=ConfidenceInterval(lo=rec.lo, hi=rec.hi),
        reasoning=reasoning,
        agents_consulted=[
            AgentStatus(
                agent=r.agent,
                ok=r.ok,
                latency_ms=round(r.latency_ms, 2),
                error=r.error,
            )
            for r in agent_results
        ],
        model_version=predict_mod.metrics().get("trained_at", "unknown"),
        generated_at=datetime.now(UTC),
    )
