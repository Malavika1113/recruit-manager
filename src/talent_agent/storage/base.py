"""Storage contract shared by the PostgreSQL and in-memory backends."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel

from talent_agent.domain.schemas import (
    CandidateProfile,
    CandidateRecord,
    EvaluationReport,
    ParsedResume,
    SearchHit,
)

RRF_K = 60


class EvaluationSummary(BaseModel):
    evaluation_id: str
    status: str
    job_title: str | None = None
    candidate_count: int = 0
    top_candidate: str | None = None
    created_at: datetime
    error: str | None = None


class Store(Protocol):
    # candidates & knowledge base
    def find_candidate_by_hash(self, file_hash: str) -> CandidateRecord | None: ...
    def save_candidate(self, parsed: ParsedResume, profile: CandidateProfile) -> CandidateRecord: ...
    def get_candidate_text(self, candidate_id: str) -> str: ...
    def get_candidate(self, candidate_id: str) -> CandidateRecord | None: ...
    def update_candidate_profile(self, candidate_id: str, profile: CandidateProfile) -> None: ...
    def list_candidates(self, limit: int = 100) -> list[CandidateRecord]: ...
    def search(self, query: str, k: int = 5, candidate_ids: list[str] | None = None) -> list[SearchHit]: ...

    # evaluations
    def create_evaluation(self, job_description: str) -> str: ...
    def set_evaluation_status(self, evaluation_id: str, status: str, error: str | None = None) -> None: ...
    def save_report(self, report: EvaluationReport) -> None: ...
    def get_report(self, evaluation_id: str) -> EvaluationReport | None: ...
    # host-driven workflow: intermediate state between MCP tool calls
    def save_draft(self, evaluation_id: str, draft: dict) -> None: ...
    def get_draft(self, evaluation_id: str) -> dict | None: ...
    def get_evaluation_summary(self, evaluation_id: str) -> EvaluationSummary | None: ...
    def list_evaluations(self, limit: int = 50) -> list[EvaluationSummary]: ...


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Fuse several ranked id lists (semantic, keyword, ...) into one score per id."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


_TOKEN = re.compile(r"[a-z0-9+#.]+")


def tokenize(text: str) -> list[str]:
    return [t.strip(".") for t in _TOKEN.findall(text.lower()) if len(t.strip(".")) > 1]


def bm25_rank(query: str, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> list[str]:
    """Small BM25 used by the in-memory backend (PostgreSQL uses its own full-text search)."""
    q_terms = set(tokenize(query))
    if not q_terms or not docs:
        return []
    tokenized = {doc_id: tokenize(text) for doc_id, text in docs.items()}
    avgdl = sum(len(t) for t in tokenized.values()) / len(tokenized)
    df = Counter(term for toks in tokenized.values() for term in set(toks))
    n = len(tokenized)
    scores = {}
    for doc_id, toks in tokenized.items():
        tf = Counter(toks)
        s = 0.0
        for term in q_terms & tf.keys():
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(toks) / avgdl))
        if s > 0:
            scores[doc_id] = s
    return sorted(scores, key=scores.get, reverse=True)
