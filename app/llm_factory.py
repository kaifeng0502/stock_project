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


def get_llm(node_name: str):
    provider, model = _resolve(node_name)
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
