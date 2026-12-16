"""Composition root: builds every dependency once from settings."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from talent_agent.config import Settings, get_settings
from talent_agent.graph import WorkflowConfig
from talent_agent.llm import build_chat_model, build_embedder
from talent_agent.llm.analyst import Analyst, LLMAnalyst, UnavailableAnalyst
from talent_agent.logging_config import configure_logging
from talent_agent.services.evaluation import EvaluationService
from talent_agent.services.host_workflow import HostWorkflow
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
    if analyst is None:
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
        interview_top_n=settings.interview_top_n,
        questions_per_candidate=settings.questions_per_candidate,
        max_concurrency=settings.max_parallel_llm_calls,
    )
    return Container(
        settings=settings,
        store=store,
        analyst=analyst,
        config=config,
        evaluations=EvaluationService(store, analyst, config),
        host=HostWorkflow(store, config),
    )


def get_container() -> Container:
    global _container
    with _lock:
        if _container is None:
            _container = build_container(get_settings())
        return _container
