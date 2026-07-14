from typing import Literal
from pydantic import BaseModel, Field


class FundamentalReport(BaseModel):
    valuation_summary: str
    profitability_trend: str
    industry_position: str


class RiskReport(BaseModel):
    risk_points: list[str]


class TechnicalReport(BaseModel):
    trend_summary: str
    signals: list[str]


class SentimentReport(BaseModel):
    events: list[str]
    sentiment: Literal["利多", "利空", "中性"]
    intensity: float = Field(ge=0, le=1)
    data_sufficient: bool = True


class DebateTurn(BaseModel):
    round: int
    role: Literal["bull", "bear"]
    content: str


class PreliminaryDecision(BaseModel):
    action: Literal["买入", "卖出", "观望"]
    confidence: float = Field(ge=0, le=1)
    reasoning: str


class RiskReview(BaseModel):
    verdict: Literal["通过", "下调", "否决"]
    comments: str


class FinalDecision(BaseModel):
    action: Literal["买入", "卖出", "观望"]
    confidence: float = Field(ge=0, le=1)
    reasoning: str
