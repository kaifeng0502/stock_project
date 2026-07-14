import app.agents.bear as bear
from app.schemas import DebateTurn

class FakeMessage:
    def __init__(self, content):
        self.content = content

class FakeLLM:
    def __init__(self, content):
        self._content = content
    def invoke(self, prompt):
        return FakeMessage(self._content)

def test_bear_appends_same_round_as_bull(monkeypatch):
    monkeypatch.setattr(bear, "get_llm", lambda node: FakeLLM("估值过高，增速放缓"))
    existing = [DebateTurn(round=1, role="bull", content="x")]
    state = {
        "fundamental_report": "F", "risk_report": "R",
        "technical_report": "T", "sentiment_report": "S",
        "debate_history": existing, "debate_round": 0,
    }
    result = bear.run(state)
    history = result["debate_history"]
    assert len(history) == 2
    assert history[-1].role == "bear"
    assert history[-1].round == 1
