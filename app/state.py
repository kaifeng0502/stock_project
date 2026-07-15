from typing import TypedDict, Optional
from app.schemas import (
    FundamentalReport, RiskReport, TechnicalReport, SentimentReport,
    DebateTurn, PreliminaryDecision, RiskReview, FinalDecision,
)


class TraderState(TypedDict, total=False):
    stock_code: str
    stock_name: str
    raw_news: list[dict]
    financial_data: dict
    price_history: list[dict]
    indicators: dict
    fundamental_report: FundamentalReport
    risk_report: RiskReport
    technical_report: TechnicalReport
    sentiment_report: SentimentReport
    past_decisions: Optional[str]
    debate_history: list[DebateTurn]
    debate_round: int
    should_continue_debate: bool
    debate_forced_stop: bool
    preliminary_decision: PreliminaryDecision
    risk_review: RiskReview
    final_decision: FinalDecision
