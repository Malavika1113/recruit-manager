"""Chat model factory. Adding a provider = one branch returning a LangChain ``BaseChatModel``."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from talent_agent.config import Settings


class LLMConfigurationError(RuntimeError):
    pass


def _secret(value) -> str | None:
    return value.get_secret_value() if value and value.get_secret_value() else None


def build_chat_model(settings: Settings) -> BaseChatModel | None:
    """Return the server-side chat model, or None in host mode (the MCP client supplies the reasoning)."""
    model = settings.resolved_llm_model
    provider = settings.effective_llm_provider

    if provider == "host":
        return None

    if provider == "anthropic":
        api_key = _secret(settings.anthropic_api_key)
        if not api_key:
            raise LLMConfigurationError("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
        from langchain_anthropic import ChatAnthropic

        kwargs = {"model": model, "api_key": api_key, "max_tokens": settings.llm_max_tokens, "max_retries": 3}
        if settings.llm_temperature is not None:
            kwargs["temperature"] = settings.llm_temperature
        return ChatAnthropic(**kwargs)

    if provider == "openai":
        api_key = _secret(settings.openai_api_key)
        if not api_key:
            raise LLMConfigurationError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set.")
        from langchain_openai import ChatOpenAI

        kwargs = {"model": model, "api_key": api_key, "max_retries": 3}
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        # Reasoning models (gpt-5, o-series) reject a custom temperature.
        if settings.llm_temperature is not None and not model.startswith(("gpt-5", "o1", "o3", "o4")):
            kwargs["temperature"] = settings.llm_temperature
        return ChatOpenAI(**kwargs)

    raise LLMConfigurationError(f"Unknown LLM_PROVIDER '{provider}'.")
