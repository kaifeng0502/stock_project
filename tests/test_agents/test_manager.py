# tests/test_agents/test_manager.py
import app.agents.manager as manager
from app.schemas import PreliminaryDecision, DebateTurn

class FakeStructuredLLM:
    def __init__(self, decision):
        self._decision = decision
    def invoke(self, prompt):
        self.last_prompt = prompt
        return self._decision

class FakeLLM:
    def __init__(self, decision):
        self._decision = decision
        self.structured = None
    def with_structured_output(self, schema):
        self.structured = FakeStructuredLLM(self._decision)
        return self.structured

def test_manager_uses_memory_when_present(monkeypatch):
    canned = PreliminaryDecision(action="买入", confidence=0.75, reasoning="辩论后看多占优")
    fake_llm = FakeLLM(canned)
    monkeypatch.setattr(manager, "get_llm", lambda node: fake_llm)
    state = {
        "fundamental_report": "F", "risk_report": "R", "technical_report": "T", "sentiment_report": "S",
        "debate_history": [DebateTurn(round=1, role="bull", content="x")],
        "past_decisions": "[2026-05-10] 决策=买入 conf=0.8 → T+20 alpha=-4.20%（错误）。当时理由摘要：...",
    }
    result = manager.run(state)
    assert result == {"preliminary_decision": canned}
    assert "错误" in fake_llm.structured.last_prompt

def test_manager_omits_memory_section_when_none(monkeypatch):
    canned = PreliminaryDecision(action="观望", confidence=0.5, reasoning="信息不足")
    fake_llm = FakeLLM(canned)
    monkeypatch.setattr(manager, "get_llm", lambda node: fake_llm)
    state = {
        "fundamental_report": "F", "risk_report": "R", "technical_report": "T", "sentiment_report": "S",
        "debate_history": [], "past_decisions": None,
    }
    manager.run(state)
    assert "暂无历史决策" in fake_llm.structured.last_prompt
