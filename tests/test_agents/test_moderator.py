import app.agents.moderator as moderator
from app.schemas import DebateTurn

class FakeCheck:
    def __init__(self, should_continue):
        self.should_continue = should_continue
        self.reason = "test"

class FakeStructuredLLM:
    def __init__(self, should_continue):
        self._should_continue = should_continue
    def invoke(self, prompt):
        return FakeCheck(self._should_continue)

class FakeLLM:
    def __init__(self, should_continue):
        self._should_continue = should_continue
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._should_continue)

def test_moderator_continues_when_llm_says_so(monkeypatch):
    monkeypatch.setattr(moderator, "get_llm", lambda node: FakeLLM(True))
    state = {"debate_history": [DebateTurn(round=1, role="bull", content="x")], "debate_round": 0}
    result = moderator.run(state)
    assert result == {"debate_round": 1, "should_continue_debate": True}

def test_moderator_forces_stop_at_max_rounds_without_calling_llm(monkeypatch):
    def fail_if_called(node):
        raise AssertionError("LLM should not be called at max rounds")
    monkeypatch.setattr(moderator, "get_llm", fail_if_called)
    state = {"debate_history": [], "debate_round": moderator.MAX_ROUNDS - 1}
    result = moderator.run(state)
    assert result == {
        "debate_round": moderator.MAX_ROUNDS,
        "should_continue_debate": False,
        "debate_forced_stop": True,
    }


def test_moderator_does_not_set_forced_stop_when_llm_judges_convergence(monkeypatch):
    monkeypatch.setattr(moderator, "get_llm", lambda node: FakeLLM(False))
    state = {"debate_history": [DebateTurn(round=1, role="bull", content="x")], "debate_round": 0}
    result = moderator.run(state)
    assert "debate_forced_stop" not in result
