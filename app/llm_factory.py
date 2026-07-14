import os

NODE_TIERS = {
    "fundamental": "fast",
    "risk": "fast",
    "technical": "fast",
    "sentiment": "fast",
    "bull": "deep",
    "bear": "deep",
    "moderator": "fast",
    "manager": "deep",
    "risk_review": "deep",
    "single_llm": "deep",
}


class LLMConfigError(RuntimeError):
    pass


def _resolve(node_name: str) -> tuple[str, str]:
    node_key = node_name.upper()
    provider = os.environ.get(f"LLM_NODE_{node_key}_PROVIDER")
    model = os.environ.get(f"LLM_NODE_{node_key}_MODEL")
    if provider and model:
        return provider, model

    tier = NODE_TIERS.get(node_name)
    if tier is None:
        raise LLMConfigError(f"Unknown node: {node_name}")

    tier_key = tier.upper()
    provider = os.environ.get(f"LLM_TIER_{tier_key}_PROVIDER")
    model = os.environ.get(f"LLM_TIER_{tier_key}_MODEL")
    if provider and model:
        return provider, model

    raise LLMConfigError(
        f"No LLM config for node '{node_name}': set LLM_NODE_{node_key}_PROVIDER/MODEL "
        f"or LLM_TIER_{tier_key}_PROVIDER/MODEL"
    )


def _build_raw_llm(provider: str, model: str):
    if provider == "deepseek":
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(model=model)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model)
    raise LLMConfigError(f"Unsupported provider: {provider}")


class _RetryOnceMixin:
    """Shared retry-once behavior for both the raw chat-model wrapper and the
    structured-output wrapper it produces. Per design doc §10: LLM call failure
    (timeout/rate-limit/structured-parse failure) -> retry once at the node
    level; if the retry also fails, let the exception propagate (the caller,
    app/pipeline.py, treats that as an overall failed run)."""

    def _invoke_with_retry(self, target, *args, **kwargs):
        try:
            return target(*args, **kwargs)
        except Exception:
            return target(*args, **kwargs)


class _RetryingStructuredLLM(_RetryOnceMixin):
    """Wraps the object returned by `<chat model>.with_structured_output(schema)`
    so its `.invoke(...)` retries exactly once on failure."""

    def __init__(self, structured_llm):
        self._structured_llm = structured_llm

    def invoke(self, *args, **kwargs):
        return self._invoke_with_retry(self._structured_llm.invoke, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._structured_llm, name)


class RetryingLLM(_RetryOnceMixin):
    """Transparent drop-in wrapper around a LangChain ChatModel that retries a
    failed `.invoke(...)` exactly once, and returns an equivalently-wrapped
    object from `.with_structured_output(...)`. Agent modules are unaware this
    wrapper exists -- they call `.invoke(...)` / `.with_structured_output(...)`
    exactly as they would on the raw chat model."""

    def __init__(self, raw_llm):
        self._raw_llm = raw_llm

    def invoke(self, *args, **kwargs):
        return self._invoke_with_retry(self._raw_llm.invoke, *args, **kwargs)

    def with_structured_output(self, schema, **kwargs):
        structured = self._raw_llm.with_structured_output(schema, **kwargs)
        return _RetryingStructuredLLM(structured)

    def __getattr__(self, name):
        return getattr(self._raw_llm, name)


def get_llm(node_name: str):
    provider, model = _resolve(node_name)
    raw_llm = _build_raw_llm(provider, model)
    return RetryingLLM(raw_llm)
