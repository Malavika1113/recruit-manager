"""In-process backend with the same behaviour as PostgreSQL (hybrid search included).

Used by the test suite and for quick demos (STORAGE_BACKEND=memory). Nothing is persisted.
"""

from __future__ import annotations

import json
import threading
import uuid

import numpy as np

from talent_agent.domain.schemas import (
    CandidateProfile,
    CandidateRecord,
    EvaluationReport,
    ParsedResume,
    SearchHit,
    utcnow,
)
from talent_agent.llm.embeddings import Embedder
from talent_agent.storage.base import EvaluationSummary, bm25_rank, reciprocal_rank_fusion


class InMemoryStore:
    def __init__(self, embedder: Embedder, candidate_pool: int = 40):
        self.embedder = embedder
        self.candidate_pool = candidate_pool
        self._lock = threading.RLock()
        self._candidates: dict[str, CandidateRecord] = {}
        self._texts: dict[str, str] = {}
        # chunk_id -> (candidate_id, section, content, vector)
        self._chunks: dict[str, tuple[str, str, str, np.ndarray]] = {}
        self._evaluations: dict[str, dict] = {}

    def init_schema(self) -> None:  # parity with PostgresStore
        return None

    def reset_index(self) -> None:
        with self._lock:
            self._candidates.clear()
            self._texts.clear()
            self._chunks.clear()

    # -------------------------------------------------------------- candidates

    def find_candidate_by_hash(self, file_hash: str) -> CandidateRecord | None:
        with self._lock:
            for record in self._candidates.values():
                if record.file_hash == file_hash:
                    return record.model_copy(update={"reused": True})
        return None

    def save_candidate(self, parsed: ParsedResume, profile: CandidateProfile) -> CandidateRecord:
        vectors = self.embedder.embed_documents([f"[{c.section}] {c.content}" for c in parsed.chunks])
        with self._lock:
            existing = self.find_candidate_by_hash(parsed.file_hash)
            if existing:
                return existing
            cid = str(uuid.uuid4())
            record = CandidateRecord(
                candidate_id=cid,
                filename=parsed.filename,
                file_hash=parsed.file_hash,
                profile=profile,
                parse_warnings=parsed.warnings,
            )
            self._candidates[cid] = record
            self._texts[cid] = parsed.text
            for chunk, vec in zip(parsed.chunks, vectors, strict=True):
                self._chunks[str(uuid.uuid4())] = (cid, chunk.section, chunk.content, np.asarray(vec))
            return record

    def get_candidate_text(self, candidate_id: str) -> str:
        return self._texts.get(candidate_id, "")

    def get_candidate(self, candidate_id: str) -> CandidateRecord | None:
        return self._candidates.get(candidate_id)

    def update_candidate_profile(self, candidate_id: str, profile: CandidateProfile) -> None:
        with self._lock:
            if candidate_id in self._candidates:
                self._candidates[candidate_id] = self._candidates[candidate_id].model_copy(
                    update={"profile": profile}
                )

    def list_candidates(self, limit: int = 100) -> list[CandidateRecord]:
        return list(self._candidates.values())[-limit:][::-1]

    # ------------------------------------------------------------------ search

    def search(self, query: str, k: int = 5, candidate_ids: list[str] | None = None) -> list[SearchHit]:
        with self._lock:
            pool = {
                cid: c for cid, c in self._chunks.items() if not candidate_ids or c[0] in set(candidate_ids)
            }
        if not pool:
            return []
        q = np.asarray(self.embedder.embed_query(query))
        sims = {}
        for chunk_id, (_, _, _, vec) in pool.items():
            denom = float(np.linalg.norm(q) * np.linalg.norm(vec)) or 1.0
            sims[chunk_id] = float(q @ vec) / denom
        semantic = sorted(sims, key=sims.get, reverse=True)[: self.candidate_pool]
        keyword = bm25_rank(query, {cid: c[2] for cid, c in pool.items()})[: self.candidate_pool]
        fused = reciprocal_rank_fusion([semantic, keyword])
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [
            SearchHit(
                candidate_id=pool[t][0],
                candidate_name=self._candidates[pool[t][0]].profile.full_name,
                section=pool[t][1],
                content=pool[t][2],
                score=round(fused[t], 5),
            )
            for t in top
        ]

    # ------------------------------------------------------------- evaluations

    def create_evaluation(self, job_description: str) -> str:
        eid = str(uuid.uuid4())
        with self._lock:
            self._evaluations[eid] = {
                "status": "pending",
                "created_at": utcnow(),
                "report": None,
                "error": None,
            }
        return eid

    def set_evaluation_status(self, evaluation_id: str, status: str, error: str | None = None) -> None:
        with self._lock:
            if evaluation_id in self._evaluations:
                self._evaluations[evaluation_id].update(status=status, error=error)

    def save_report(self, report: EvaluationReport) -> None:
        with self._lock:
            entry = self._evaluations.setdefault(
                report.evaluation_id, {"created_at": report.created_at, "error": None}
            )
            entry.update(status="completed", report=report)

    def save_draft(self, evaluation_id: str, draft: dict) -> None:
        with self._lock:
            if evaluation_id in self._evaluations:
                self._evaluations[evaluation_id]["draft"] = json.loads(json.dumps(draft))

    def get_draft(self, evaluation_id: str) -> dict | None:
        entry = self._evaluations.get(evaluation_id)
        return json.loads(json.dumps(entry["draft"])) if entry and entry.get("draft") else None

    def get_report(self, evaluation_id: str) -> EvaluationReport | None:
        entry = self._evaluations.get(evaluation_id)
        return entry["report"] if entry else None

    def _summary(self, eid: str, entry: dict) -> EvaluationSummary:
        report: EvaluationReport | None = entry["report"]
        ranking = report.comparison.ranking if report else []
        return EvaluationSummary(
            evaluation_id=eid,
            status=entry["status"],
            job_title=report.job.title if report else None,
            candidate_count=len(ranking),
            top_candidate=ranking[0].candidate_name if ranking else None,
            created_at=entry["created_at"],
            error=entry["error"],
        )

    def get_evaluation_summary(self, evaluation_id: str) -> EvaluationSummary | None:
        entry = self._evaluations.get(evaluation_id)
        return self._summary(evaluation_id, entry) if entry else None

    def list_evaluations(self, limit: int = 50) -> list[EvaluationSummary]:
        items = sorted(self._evaluations.items(), key=lambda kv: kv[1]["created_at"], reverse=True)
        return [self._summary(eid, e) for eid, e in items[:limit]]
