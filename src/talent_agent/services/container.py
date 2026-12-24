"""Composition root: builds every dependency once from settings."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from talent_agent.config import Settings, get_settings
from talent_agent.graph import WorkflowConfig
from talent_agent.llm import build_chat_model, build_embedder
from talent_agent.llm.analyst import Analyst, LLMAnalyst, UnavailableAnalyst
from talent_agent.llm.claude_code import build_claude_code_analyst
from talent_agent.logging_config import configure_logging
from talent_agent.services.evaluation import MAX_FILE_BYTES, EvaluationService
from talent_agent.services.forwarding import ForwardLog
from talent_agent.services.host_workflow import HostWorkflow
from talent_agent.services.inbox import RoleInbox
from talent_agent.services.upcoming import UpcomingRoles
from talent_agent.sources.s3 import S3RoleSource
from talent_agent.storage import Store, build_store

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    store: Store
    analyst: Analyst
    config: WorkflowConfig
    evaluations: EvaluationService
    host: HostWorkflow
    inbox: RoleInbox
    forwards: ForwardLog
    upcoming: UpcomingRoles

    @property
    def server_llm_available(self) -> bool:
        return not isinstance(self.analyst, UnavailableAnalyst)

    def evaluations_with(self, analyst: Analyst, max_concurrency: int | None = None) -> EvaluationService:
        """Same store and settings, different reasoning engine (e.g. the MCP client's model)."""
        config = self.config
        if max_concurrency is not None:
            config = WorkflowConfig(**{**config.__dict__, "max_concurrency": max_concurrency})
        return EvaluationService(self.store, analyst, config)


_lock = threading.Lock()
_container: Container | None = None


def build_container(settings: Settings, analyst: Analyst | None = None) -> Container:
    configure_logging(settings.log_level)
    embedder = build_embedder(settings)
    store = build_store(settings, embedder)
    if analyst is None and settings.effective_llm_provider == "claude_code":
        analyst = build_claude_code_analyst(settings)
    elif analyst is None:
        chat_model = build_chat_model(settings)
        analyst = LLMAnalyst(chat_model) if chat_model is not None else UnavailableAnalyst()
    if isinstance(analyst, UnavailableAnalyst):
        logger.info(
            "LLM mode: host. No server-side LLM; reasoning comes from the MCP client "
            "(sampling or host-driven tools)."
        )
    else:
        logger.info("LLM mode: %s (%s)", settings.effective_llm_provider, settings.resolved_llm_model)
    config = WorkflowConfig(
        retrieval_top_k=settings.retrieval_top_k,
        support_check=settings.evidence_support_check,
        interview_top_n=settings.interview_top_n,
        questions_per_candidate=settings.questions_per_candidate,
        max_concurrency=settings.max_parallel_llm_calls,
    )
    evaluations = EvaluationService(store, analyst, config)
    inbox = RoleInbox(
        evaluations,
        store,
        inbox_dir=settings.inbox_dir,
        reports_dir=settings.reports_dir,
        settings_fingerprint=settings.results_fingerprint,
        retention_days=settings.closed_role_retention_days,
        s3=_s3_source(settings),
    )
    return Container(
        settings=settings,
        store=store,
        analyst=analyst,
        config=config,
        evaluations=evaluations,
        host=HostWorkflow(store, config),
        inbox=inbox,
        forwards=ForwardLog(Path(settings.reports_dir) / "_forwards"),
        upcoming=UpcomingRoles(inbox),
    )


def _s3_source(settings: Settings) -> S3RoleSource | None:
    """The optional S3 bucket for role inputs (read-only). Off unless INBOX_S3_BUCKET is set."""
    if not settings.inbox_s3_bucket:
        return None
    source = S3RoleSource(
        settings.inbox_s3_bucket,
        settings.inbox_s3_prefix,
        region=settings.inbox_s3_region or None,
        profile=settings.inbox_s3_profile or None,
        endpoint_url=settings.inbox_s3_endpoint_url or None,
        max_file_bytes=MAX_FILE_BYTES,
    )
    logger.info("Inbox: also reading roles from %s (read-only)", source.label)
    return source


def get_container() -> Container:
    global _container
    with _lock:
        if _container is None:
            _container = build_container(get_settings())
        return _container
