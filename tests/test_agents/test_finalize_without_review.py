import app.agents.finalize_without_review as finalize_without_review
from app.schemas import PreliminaryDecision, FinalDecision


def test_passes_through_preliminary_decision_as_final_decision():
    prelim = PreliminaryDecision(action="买入", confidence=0.72, reasoning="四份背景报告支持看多")
    state = {"preliminary_decision": prelim}

    result = finalize_without_review.run(state)

    assert result == {"final_decision": FinalDecision(action="买入", confidence=0.72, reasoning="四份背景报告支持看多")}


def test_handles_dict_shaped_preliminary_decision():
    state = {"preliminary_decision": {"action": "观望", "confidence": 0.4, "reasoning": "信息不足"}}

    result = finalize_without_review.run(state)

    assert result["final_decision"] == FinalDecision(action="观望", confidence=0.4, reasoning="信息不足")


def test_does_not_call_any_llm(monkeypatch):
    """This node is a pure data-shape conversion -- it must not import or call
    get_llm at all."""
    assert not hasattr(finalize_without_review, "get_llm")
