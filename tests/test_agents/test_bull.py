import app.agents.bull as bull


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, content):
        self._content = content

    def invoke(self, prompt):
        return FakeMessage(self._content)


def test_bull_appends_first_round_turn(monkeypatch):
    monkeypatch.setattr(bull, "get_llm", lambda node: FakeLLM("估值合理，业绩超预期"))
    state = {
        "fundamental_report": "F", "risk_report": "R",
        "technical_report": "T", "sentiment_report": "S",
        "debate_history": [], "debate_round": 0,
    }
    result = bull.run(state)
    history = result["debate_history"]
    assert len(history) == 1
    assert history[0].role == "bull"
    assert history[0].round == 1
    assert history[0].content == "估值合理，业绩超预期"


def test_bull_appends_to_existing_history(monkeypatch):
    monkeypatch.setattr(bull, "get_llm", lambda node: FakeLLM("反驳看空观点"))
    from app.schemas import DebateTurn
    existing = [DebateTurn(round=1, role="bull", content="x"), DebateTurn(round=1, role="bear", content="y")]
    state = {
        "fundamental_report": "F", "risk_report": "R",
        "technical_report": "T", "sentiment_report": "S",
        "debate_history": existing, "debate_round": 1,
    }
    result = bull.run(state)
    assert len(result["debate_history"]) == 3
    assert result["debate_history"][-1].round == 2
