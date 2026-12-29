"""Pydantic request and response models for the REST API."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Promotion(Request):
    sku_id: str
    discount_depth: float = Field(ge=0.05, le=0.50)


class SimulateRequest(Request):
    promotions: list[Promotion] = Field(min_length=1, max_length=5)
    duration_weeks: int = Field(default=1, ge=1, le=12)

    @field_validator("promotions")
    @classmethod
    def unique_skus(cls, value):
        if len({p.sku_id for p in value}) != len(value):
            raise ValueError("each sku_id may appear only once")
        return value


class OptimizeRequest(Request):
    sku_ids: list[str] | None = Field(default=None, min_length=1)
    discount_depths: list[float] | None = Field(default=None, min_length=1, max_length=8)
    duration_weeks: int = Field(default=1, ge=1, le=12)
    top_n: int = Field(default=10, ge=1, le=60)

    @field_validator("discount_depths")
    @classmethod
    def depth_range(cls, value):
        if value and not all(0.05 <= d <= 0.50 for d in value):
            raise ValueError("discount depths must lie in [0.05, 0.50]")
        return value


class Interval(BaseModel):
    mean: float
    median: float
    p05: float
    p95: float


class Health(BaseModel):
    status: str
    device: str
    gpu: dict
    model: dict


class Sku(BaseModel):
    sku_id: str
    name: str
    category: str
    subcategory: str
    price_reg: float
    unit_cost: float
    margin_pct: float
    beta: Interval
    top_substitutes: list[str]
    top_complements: list[str]


class SkuList(BaseModel):
    count: int
    skus: list[Sku]


class Edge(BaseModel):
    sku_id: str
    name: str
    gamma: Interval
    cosine: float
    pmi: float


class SkuGraph(BaseModel):
    sku_id: str
    name: str
    substitutes: list[Edge]
    complements: list[Edge]
    affects_as_substitute: list[Edge]
    affects_as_complement: list[Edge]


class SimulateResponse(BaseModel):
    campaign: list[Promotion]
    duration_weeks: int
    units: dict[str, Interval]
    margin: dict[str, Interval]
    net_profit: Interval
    promoted_lift_pct: float
    prob_positive: float = Field(ge=0, le=1)
    verdict: str
    rejection_driver: str | None
    false_winner: bool
    score: float
    affected_skus: list[dict]


class CalendarRow(BaseModel):
    rank: int
    sku_id: str
    name: str
    subcategory: str
    discount_depth: float
    expected_net_profit: float
    p05: float
    p95: float
    prob_positive: float
    promoted_lift_pct: float
    cannibalization: float
    halo: float
    score: float
    verdict: str
    false_winner: bool


class OptimizeResponse(BaseModel):
    ranking: list[CalendarRow]
