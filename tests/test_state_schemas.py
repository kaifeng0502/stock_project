import pytest
from pydantic import ValidationError
from app.schemas import SentimentReport, FinalDecision, DebateTurn

def test_sentiment_report_rejects_out_of_range_intensity():
    with pytest.raises(ValidationError):
        SentimentReport(events=["业绩预告"], sentiment="利多", intensity=1.5)

def test_final_decision_rejects_invalid_action():
    with pytest.raises(ValidationError):
        FinalDecision(action="加仓", confidence=0.5, reasoning="x")

def test_debate_turn_valid_roundtrip():
    turn = DebateTurn(round=1, role="bull", content="估值合理")
    assert turn.role == "bull"
    assert turn.round == 1
