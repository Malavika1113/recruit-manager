"""Centralised, typed application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-5",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    #   auto      : Anthropic if ANTHROPIC_API_KEY is set, else OpenAI if OPENAI_API_KEY is set, else host mode
    #   anthropic : always the Anthropic API (key required)
    #   openai    : always the OpenAI API / an OpenAI-compatible endpoint (key required)
    #   host      : no server-side LLM. Reasoning is done by the MCP client (Copilot, Claude Code, Claude
    #               Desktop ...) through MCP sampling or the host-driven screening tools
    llm_provider: Literal["auto", "anthropic", "openai", "host"] = "auto"
    # MCP only: when to use the connected client's model through MCP sampling
    #   auto   : only when no server-side LLM is configured
    #   always : prefer the client's model even if an API key is set
    #   never  : never use sampling
    mcp_client_llm: Literal["auto", "always", "never"] = "auto"
    llm_model: str = ""
    llm_temperature: float | None = 0.0
    llm_max_tokens: int = 4096
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None

    # Embeddings
    embedding_provider: Literal["fastembed", "openai", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Storage
    storage_backend: Literal["postgres", "memory"] = "postgres"
    database_url: str = "postgresql+psycopg://talent:talent@localhost:5432/talent"

    # Workflow tuning
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    max_parallel_llm_calls: int = Field(default=4, ge=1, le=32)
    interview_top_n: int = Field(default=3, ge=0, le=50)
    questions_per_candidate: int = Field(default=8, ge=1, le=30)

    # Interfaces
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_url: str = "http://localhost:8000"
    public_api_url: str = ""  # public HTTPS URL advertised in the OpenAPI schema (ChatGPT GPT Actions)
    auth_token: SecretStr | None = None
    log_level: str = "INFO"

    @property
    def effective_llm_provider(self) -> str:
        """The provider actually used server-side: anthropic, openai or host (no server LLM)."""
        if self.llm_provider != "auto":
            return self.llm_provider
        if _has(self.anthropic_api_key):
            return "anthropic"
        if _has(self.openai_api_key):
            return "openai"
        return "host"

    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model or DEFAULT_MODELS.get(self.effective_llm_provider, "")


def _has(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value().strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
