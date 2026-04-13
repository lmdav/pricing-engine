from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PriceRequest(BaseModel):
    property_id: str = Field(..., examples=["beach_house_17"])
    location: str = Field(..., examples=["charleston"])
    check_in: date
    check_out: date
    room_type: Literal["standard", "deluxe", "suite"] = "standard"
    base_rate: float = Field(..., gt=0, examples=[240.0])
    star_rating: float = Field(..., ge=1, le=5, examples=[4.2])
    capacity: int = Field(2, ge=1, le=12)

    @field_validator("check_out")
    @classmethod
    def _check_after(cls, v: date, info) -> date:
        ci = info.data.get("check_in")
        if ci and v <= ci:
            raise ValueError("check_out must be after check_in")
        return v


class ConfidenceInterval(BaseModel):
    lo: float
    hi: float


class AgentStatus(BaseModel):
    agent: str
    ok: bool
    latency_ms: float
    error: str | None = None


class Reasoning(BaseModel):
    market_context: dict
    event_factors: dict
    seasonality_factors: dict
    top_feature_contributions: list[tuple[str, float]]


class PriceResponse(BaseModel):
    property_id: str
    location: str
    check_in: date
    check_out: date
    recommended_rate: float
    confidence_interval: ConfidenceInterval
    reasoning: Reasoning
    agents_consulted: list[AgentStatus]
    model_version: str
    generated_at: datetime


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
