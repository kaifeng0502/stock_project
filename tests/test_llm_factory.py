import pytest
from app.llm_factory import _resolve, get_llm, LLMConfigError
import app.llm_factory as llm_factory

def test_node_override_takes_priority(monkeypatch):
    monkeypatch.setenv("LLM_NODE_BULL_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_NODE_BULL_MODEL", "claude-sonnet-5")
    monkeypatch.setenv("LLM_TIER_DEEP_PROVIDER", "deepseek")
    monkeypatch.setenv("LLM_TIER_DEEP_MODEL", "deepseek-reasoner")
    assert _resolve("bull") == ("anthropic", "claude-sonnet-5")

def test_falls_back_to_tier_default(monkeypatch):
    monkeypatch.delenv("LLM_NODE_BULL_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_NODE_BULL_MODEL", raising=False)
    monkeypatch.setenv("LLM_TIER_DEEP_PROVIDER", "deepseek")
    monkeypatch.setenv("LLM_TIER_DEEP_MODEL", "deepseek-reasoner")
    assert _resolve("bull") == ("deepseek", "deepseek-reasoner")

def test_raises_when_nothing_configured(monkeypatch):
    for key in ("LLM_NODE_BULL_PROVIDER", "LLM_NODE_BULL_MODEL",
                "LLM_TIER_DEEP_PROVIDER", "LLM_TIER_DEEP_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(LLMConfigError):
        _resolve("bull")

def test_get_llm_raises_for_unsupported_provider(monkeypatch):
    monkeypatch.setenv("LLM_NODE_BULL_PROVIDER", "not-a-real-provider")
    monkeypatch.setenv("LLM_NODE_BULL_MODEL", "x")
    with pytest.raises(LLMConfigError):
        get_llm("bull")


class _FlakyRawLLM:
    """Fake raw chat model: fails a configurable number of times, then succeeds."""

    def __init__(self, fail_times):
        self.fail_times = fail_times
        self.invoke_calls = 0
        self.structured_invoke_calls = 0

    def invoke(self, prompt):
        self.invoke_calls += 1
        if self.invoke_calls <= self.fail_times:
            raise RuntimeError(f"boom #{self.invoke_calls}")
        return f"ok after {self.invoke_calls} calls"

    def with_structured_output(self, schema):
        return _FlakyStructured(self, schema)


class _FlakyStructured:
    def __init__(self, parent, schema):
        self._parent = parent
        self._schema = schema

    def invoke(self, prompt):
        self._parent.structured_invoke_calls += 1
        if self._parent.structured_invoke_calls <= self._parent.fail_times:
            raise RuntimeError(f"structured boom #{self._parent.structured_invoke_calls}")
        return f"structured ok after {self._parent.structured_invoke_calls} calls"


def _get_wrapped_llm(monkeypatch, node_name, raw_llm):
    monkeypatch.setenv(f"LLM_NODE_{node_name.upper()}_PROVIDER", "deepseek")
    monkeypatch.setenv(f"LLM_NODE_{node_name.upper()}_MODEL", "x")
    monkeypatch.setattr(llm_factory, "_build_raw_llm", lambda provider, model: raw_llm)
    return get_llm(node_name)


def test_invoke_retries_once_then_succeeds(monkeypatch):
    raw = _FlakyRawLLM(fail_times=1)
    llm = _get_wrapped_llm(monkeypatch, "bull", raw)
    result = llm.invoke("prompt")
    assert result == "ok after 2 calls"
    assert raw.invoke_calls == 2


def test_invoke_fails_twice_raises_second_exception(monkeypatch):
    raw = _FlakyRawLLM(fail_times=2)
    llm = _get_wrapped_llm(monkeypatch, "bull", raw)
    with pytest.raises(RuntimeError, match="boom #2"):
        llm.invoke("prompt")
    assert raw.invoke_calls == 2


def test_with_structured_output_invoke_retries_once_then_succeeds(monkeypatch):
    raw = _FlakyRawLLM(fail_times=1)
    llm = _get_wrapped_llm(monkeypatch, "manager", raw)
    structured = llm.with_structured_output(dict)
    result = structured.invoke("prompt")
    assert result == "structured ok after 2 calls"
    assert raw.structured_invoke_calls == 2


def test_with_structured_output_invoke_fails_twice_raises_second_exception(monkeypatch):
    raw = _FlakyRawLLM(fail_times=2)
    llm = _get_wrapped_llm(monkeypatch, "manager", raw)
    structured = llm.with_structured_output(dict)
    with pytest.raises(RuntimeError, match="structured boom #2"):
        structured.invoke("prompt")
    assert raw.structured_invoke_calls == 2
