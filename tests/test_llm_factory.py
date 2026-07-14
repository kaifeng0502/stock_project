import pytest
from app.llm_factory import _resolve, get_llm, LLMConfigError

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
