"""Centralised, typed application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-5",
    "claude_code": "claude-sonnet-5-5",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    #   auto      : Anthropic if ANTHROPIC_API_KEY is set, else OpenAI if OPENAI_API_KEY is set, else host mode
    #   anthropic : always the Anthropic API (key required)
    #   openai    : always the OpenAI API / an OpenAI-compatible endpoint (key required)
    #   host      : no server-side LLM. Reasoning is done by the MCP client (Copilot, Claude Code, Claude
    #               Desktop ...) through MCP sampling or the host-driven screening tools
    #   claude_code : a sandboxed background Claude Code process using your own Claude plan. Personal
    #               testing with made-up resumes only: all text is sent to Anthropic (llm/claude_code.py)
    llm_provider: Literal["auto", "anthropic", "openai", "host", "claude_code"] = "auto"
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
    claude_code_oauth_token: SecretStr | None = None
    claude_code_path: str = ""
    claude_code_run_dir: str = ".local-env/claude"

    # Embeddings
    embedding_provider: Literal["fastembed", "openai", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Storage
    storage_backend: Literal["postgres", "memory"] = "postgres"
    database_url: str = "postgresql+psycopg://talent:talent@localhost:5432/talent"

    # Workflow tuning
    retrieval_top_k: int = Field(default=6, ge=1, le=20)
    # A second, separate LLM call per candidate: do the quotes behind a high rating (level 4-5) really show
    # the experience asked for? Turn off to save time and cost (matching/support.py).
    evidence_support_check: bool = True
    max_parallel_llm_calls: int = Field(default=4, ge=1, le=32)
    interview_top_n: int = Field(default=3, ge=0, le=50)
    questions_per_candidate: int = Field(default=8, ge=1, le=30)

    # Folder-based screening (services/inbox.py): one folder per role with job.md + resumes/
    inbox_dir: str = "my_inputs"
    reports_dir: str = "reports"
    # Closed roles are archived; after this many days (about 6 months) the page reminds you to review them
    closed_role_retention_days: int = Field(default=183, ge=1)
    # Scan the inbox and evaluate new or changed roles when the API starts. Off by default so tests and
    # other entry points never read real inputs; enable it in .env.
    inbox_evaluate_on_start: bool = False
    # Optional: also read roles from an Amazon S3 bucket (read-only), next to INBOX_DIR. Empty = off.
    # Same layout as the inbox: <prefix>/<role>/job.md and <prefix>/<role>/resumes/. Sign-in uses the
    # standard AWS credential chain (a profile or SSO login); never put AWS keys in .env.
    inbox_s3_bucket: str = ""
    inbox_s3_prefix: str = ""
    inbox_s3_region: str = ""
    inbox_s3_profile: str = ""  # a named profile from the AWS config on this machine
    inbox_s3_endpoint_url: str = ""  # only for S3-compatible storage; leave empty for AWS

    # Interfaces
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_url: str = "http://localhost:8000"
    public_api_url: str = ""  # public HTTPS URL advertised in the OpenAPI schema (ChatGPT GPT Actions)
    auth_token: SecretStr | None = None
    # Web page login (set with ta_ui_login in scripts/env.sh). Only a salted PBKDF2 hash is stored.
    ui_username: str = ""
    ui_password_hash: SecretStr | None = None
    log_level: str = "INFO"

    @property
    def effective_llm_provider(self) -> str:
        """The provider actually used server-side: anthropic, openai, claude_code or host (no LLM)."""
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

    @property
    def results_fingerprint(self) -> str:
        """Settings that change evaluation results; a saved report is reused only if these match."""
        return "|".join(
            str(v)
            for v in (
                self.effective_llm_provider,
                self.resolved_llm_model,
                self.embedding_provider,
                self.embedding_model,
                self.retrieval_top_k,
                self.evidence_support_check,
                self.interview_top_n,
                self.questions_per_candidate,
            )
        )


def _has(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value().strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
