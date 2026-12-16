"""PostgreSQL + pgvector backend with hybrid (semantic + full-text) retrieval."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from talent_agent.domain.schemas import (
    CandidateProfile,
    CandidateRecord,
    EvaluationReport,
    ParsedResume,
    SearchHit,
)
from talent_agent.llm.embeddings import Embedder
from talent_agent.storage.base import EvaluationSummary, reciprocal_rank_fusion
from talent_agent.storage.models import Base, Candidate, CandidateResult, Evaluation, ResumeChunkRow

logger = logging.getLogger(__name__)


class SchemaMismatchError(RuntimeError):
    pass


class PostgresStore:
    def __init__(self, database_url: str, embedder: Embedder, candidate_pool: int = 40):
        self.embedder = embedder
        self.candidate_pool = candidate_pool  # rows fetched per retriever before fusion
        self.engine = create_engine(database_url, pool_pre_ping=True, pool_size=10, max_overflow=10)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    # ------------------------------------------------------------------ schema

    def init_schema(self) -> None:
        """Idempotent: extension, tables, ANN index. Safe to call on every start."""
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        self._check_embedding_dim()
        ResumeChunkRow.__table__.c.embedding.type = Vector(self.embedder.dim)
        Base.metadata.create_all(self.engine)
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_resume_chunks_embedding_hnsw "
                    "ON resume_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )
            # forward-compatible column additions for databases created by older versions
            conn.execute(text("ALTER TABLE evaluations ADD COLUMN IF NOT EXISTS draft JSONB"))

    def _check_embedding_dim(self) -> None:
        with self.engine.connect() as conn:
            existing = conn.execute(
                text(
                    "SELECT atttypmod FROM pg_attribute "
                    "WHERE attrelid = to_regclass('resume_chunks') AND attname = 'embedding'"
                )
            ).scalar()
        if existing and existing > 0 and existing != self.embedder.dim:
            raise SchemaMismatchError(
                f"resume_chunks.embedding has dimension {existing} but EMBEDDING_DIM={self.embedder.dim}. "
                "Run `talent-agent reset-index` (drops indexed resumes) or restore the previous embedding settings."
            )

    def reset_index(self) -> None:
        with self.engine.begin() as conn:
            for table in ("candidate_results", "resume_chunks", "candidates"):
                conn.execute(text(f"DROP TABLE IF EXISTS {table} CASCADE"))
        self.init_schema()

    # -------------------------------------------------------------- candidates

    @staticmethod
    def _to_record(row: Candidate, reused: bool = False) -> CandidateRecord:
        return CandidateRecord(
            candidate_id=str(row.id),
            filename=row.filename,
            file_hash=row.file_hash,
            profile=CandidateProfile.model_validate(row.profile),
            parse_warnings=row.parse_warnings or [],
            reused=reused,
        )

    def find_candidate_by_hash(self, file_hash: str) -> CandidateRecord | None:
        with self._session() as s:
            row = s.scalar(select(Candidate).where(Candidate.file_hash == file_hash))
            return self._to_record(row, reused=True) if row else None

    def save_candidate(self, parsed: ParsedResume, profile: CandidateProfile) -> CandidateRecord:
        try:
            return self._insert_candidate(parsed, profile)
        except IntegrityError:  # same file indexed concurrently by another request
            existing = self.find_candidate_by_hash(parsed.file_hash)
            if existing is None:
                raise
            return existing

    def _insert_candidate(self, parsed: ParsedResume, profile: CandidateProfile) -> CandidateRecord:
        vectors = self.embedder.embed_documents([f"[{c.section}] {c.content}" for c in parsed.chunks])
        with self._session.begin() as s:
            row = Candidate(
                full_name=profile.full_name,
                email=profile.email,
                filename=parsed.filename,
                file_hash=parsed.file_hash,
                raw_text=parsed.text,
                profile=profile.model_dump(mode="json"),
                parse_warnings=parsed.warnings,
            )
            row.chunks = [
                ResumeChunkRow(section=c.section, chunk_index=c.chunk_index, content=c.content, embedding=v)
                for c, v in zip(parsed.chunks, vectors, strict=True)
            ]
            s.add(row)
            s.flush()
            return self._to_record(row)

    def get_candidate_text(self, candidate_id: str) -> str:
        with self._session() as s:
            return s.scalar(select(Candidate.raw_text).where(Candidate.id == uuid.UUID(candidate_id))) or ""

    def get_candidate(self, candidate_id: str) -> CandidateRecord | None:
        try:
            key = uuid.UUID(candidate_id)
        except ValueError:
            return None
        with self._session() as s:
            row = s.get(Candidate, key)
            return self._to_record(row) if row else None

    def update_candidate_profile(self, candidate_id: str, profile: CandidateProfile) -> None:
        with self._session.begin() as s:
            row = s.get(Candidate, uuid.UUID(candidate_id))
            if row:
                row.profile = profile.model_dump(mode="json")
                row.full_name = profile.full_name
                row.email = profile.email

    def list_candidates(self, limit: int = 100) -> list[CandidateRecord]:
        with self._session() as s:
            rows = s.scalars(select(Candidate).order_by(Candidate.created_at.desc()).limit(limit)).all()
            return [self._to_record(r) for r in rows]

    # ------------------------------------------------------------------ search

    def search(self, query: str, k: int = 5, candidate_ids: list[str] | None = None) -> list[SearchHit]:
        qvec = self.embedder.embed_query(query)
        ids = [uuid.UUID(c) for c in candidate_ids] if candidate_ids else None
        with self._session() as s:
            semantic = self._semantic_ids(s, qvec, ids)
            keyword = self._keyword_ids(s, query, ids)
            fused = reciprocal_rank_fusion([semantic, keyword])
            top = sorted(fused, key=fused.get, reverse=True)[:k]
            if not top:
                return []
            rows = s.execute(
                select(ResumeChunkRow, Candidate.full_name)
                .join(Candidate)
                .where(ResumeChunkRow.id.in_([uuid.UUID(t) for t in top]))
            ).all()
        by_id = {str(chunk.id): (chunk, name) for chunk, name in rows}
        return [
            SearchHit(
                candidate_id=str(by_id[t][0].candidate_id),
                candidate_name=by_id[t][1],
                section=by_id[t][0].section,
                content=by_id[t][0].content,
                score=round(fused[t], 5),
            )
            for t in top
            if t in by_id
        ]

    def _semantic_ids(self, s: Session, qvec: list[float], ids: list[uuid.UUID] | None) -> list[str]:
        stmt = select(ResumeChunkRow.id).order_by(ResumeChunkRow.embedding.cosine_distance(qvec))
        if ids:
            stmt = stmt.where(ResumeChunkRow.candidate_id.in_(ids))
        return [str(i) for i in s.scalars(stmt.limit(self.candidate_pool))]

    def _keyword_ids(self, s: Session, query: str, ids: list[uuid.UUID] | None) -> list[str]:
        # OR-semantics so partial keyword overlap still ranks (websearch_to_tsquery is AND by default)
        words = (w.strip("-") for w in query.replace('"', " ").split())
        terms = " OR ".join(w for w in words if w and w.isascii())
        if not terms:
            return []
        tsq = func.websearch_to_tsquery("english", terms)
        stmt = (
            select(ResumeChunkRow.id)
            .where(ResumeChunkRow.tsv.op("@@")(tsq))
            .order_by(func.ts_rank_cd(ResumeChunkRow.tsv, tsq).desc())
        )
        if ids:
            stmt = stmt.where(ResumeChunkRow.candidate_id.in_(ids))
        return [str(i) for i in s.scalars(stmt.limit(self.candidate_pool))]

    # ------------------------------------------------------------- evaluations

    def create_evaluation(self, job_description: str) -> str:
        with self._session.begin() as s:
            row = Evaluation(job_description=job_description, status="pending")
            s.add(row)
            s.flush()
            return str(row.id)

    def set_evaluation_status(self, evaluation_id: str, status: str, error: str | None = None) -> None:
        with self._session.begin() as s:
            row = s.get(Evaluation, uuid.UUID(evaluation_id))
            if row:
                row.status, row.error = status, error
                if status in {"completed", "failed"}:
                    row.completed_at = datetime.now(UTC)

    def save_report(self, report: EvaluationReport) -> None:
        with self._session.begin() as s:
            row = s.get(Evaluation, uuid.UUID(report.evaluation_id))
            if row is None:
                row = Evaluation(id=uuid.UUID(report.evaluation_id), job_description="")
                s.add(row)
            row.job_title = report.job.title
            row.report = report.model_dump(mode="json")
            row.status = "completed"
            row.completed_at = datetime.now(UTC)
            row.results = [
                CandidateResult(
                    candidate_id=uuid.UUID(a.candidate_id),
                    rank=a.rank or 0,
                    score=a.score,
                    must_have_coverage=a.must_have_coverage,
                    recommendation=a.recommendation.value,
                    assessment=a.model_dump(mode="json"),
                )
                for a in report.comparison.ranking
            ]

    def save_draft(self, evaluation_id: str, draft: dict) -> None:
        with self._session.begin() as s:
            row = _get_evaluation(s, evaluation_id)
            if row:
                row.draft = draft

    def get_draft(self, evaluation_id: str) -> dict | None:
        with self._session() as s:
            row = _get_evaluation(s, evaluation_id)
            return row.draft if row else None

    def get_report(self, evaluation_id: str) -> EvaluationReport | None:
        with self._session() as s:
            row = _get_evaluation(s, evaluation_id)
            return EvaluationReport.model_validate(row.report) if row and row.report else None

    @staticmethod
    def _summary(row: Evaluation) -> EvaluationSummary:
        ranking = (row.report or {}).get("comparison", {}).get("ranking", [])
        return EvaluationSummary(
            evaluation_id=str(row.id),
            status=row.status,
            job_title=row.job_title,
            candidate_count=len(ranking),
            top_candidate=ranking[0]["candidate_name"] if ranking else None,
            created_at=row.created_at,
            error=row.error,
        )

    def get_evaluation_summary(self, evaluation_id: str) -> EvaluationSummary | None:
        with self._session() as s:
            row = _get_evaluation(s, evaluation_id)
            return self._summary(row) if row else None

    def list_evaluations(self, limit: int = 50) -> list[EvaluationSummary]:
        with self._session() as s:
            rows = s.scalars(select(Evaluation).order_by(Evaluation.created_at.desc()).limit(limit)).all()
            return [self._summary(r) for r in rows]


def _get_evaluation(s: Session, evaluation_id: str) -> Evaluation | None:
    try:
        key = uuid.UUID(evaluation_id)
    except ValueError:
        return None
    return s.get(Evaluation, key)
