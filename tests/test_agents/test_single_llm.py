import app.agents.single_llm as single_llm
from app.schemas import FinalDecision

class FakeStructuredLLM:
    def __init__(self, decision):
        self._decision = decision
    def invoke(self, prompt):
        return self._decision

class FakeLLM:
    def __init__(self, decision):
        self._decision = decision
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._decision)

def test_single_llm_run_returns_final_decision_directly(monkeypatch):
    canned = FinalDecision(action="观望", confidence=0.4, reasoning="信息有限，暂不给方向性建议")
    monkeypatch.setattr(single_llm, "get_llm", lambda node: FakeLLM(canned))
    state = {"financial_data": {"pe": 20}, "indicators": {"ma5": [1.0]}, "raw_news": []}
    result = single_llm.run(state)
    assert result == {"final_decision": canned}
