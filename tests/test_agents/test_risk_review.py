import app.agents.risk_review as risk_review
from app.schemas import PreliminaryDecision, RiskReview


class FakeStructuredLLM:
    def __init__(self, review):
        self._review = review
    def invoke(self, prompt):
        return self._review


class FakeLLM:
    def __init__(self, review):
        self._review = review
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._review)


def test_pass_verdict_keeps_decision_unchanged(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="通过", comments="论据充分")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.8, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert result["final_decision"].action == "买入"
    assert result["final_decision"].confidence == 0.8

def test_downgrade_verdict_never_increases_confidence(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="下调", comments="风险被低估")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.8, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert result["final_decision"].action == "买入"
    assert result["final_decision"].confidence < 0.8

def test_veto_verdict_forces_watch_and_caps_confidence(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="否决", comments="重大风险未被覆盖")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.9, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert result["final_decision"].action == "观望"
    assert result["final_decision"].confidence <= 0.3

def test_downgrade_verdict_with_tiny_confidence_never_exceeds_preliminary(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="下调", comments="风险被低估")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.00009, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert result["final_decision"].confidence <= 0.00009

def test_downgrade_verdict_at_zero_confidence_stays_zero(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="下调", comments="风险被低估")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.0, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert result["final_decision"].confidence == 0.0


def test_appends_forced_stop_annotation_when_flag_present(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="通过", comments="论据充分")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.8, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
        "debate_forced_stop": True,
    }
    result = risk_review.run(state)
    assert "辩论未完全收敛，谨慎参考" in result["final_decision"].reasoning


def test_omits_forced_stop_annotation_when_flag_absent(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="通过", comments="论据充分")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.8, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert "辩论未完全收敛" not in result["final_decision"].reasoning
