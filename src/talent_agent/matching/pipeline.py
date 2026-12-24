"""Non-LLM building blocks shared by the LangGraph workflow and the host-driven (MCP client) workflow."""

from __future__ import annotations

from collections.abc import Callable

from talent_agent.domain.schemas import (
    CandidateAssessment,
    CandidateRecord,
    ComparisonReport,
    EvaluationReport,
    InterviewKit,
    JobRequirements,
    QuoteCheck,
    Requirement,
    RequirementAssessmentBatch,
    SearchHit,
)
from talent_agent.matching.duplicates import flag_duplicates
from talent_agent.matching.evidence import verify_evidence
from talent_agent.matching.scoring import ScoringPolicy, build_assessment, build_matrix, rank_candidates
from talent_agent.matching.support import SupportItem, apply_support, quotes_to_check
from talent_agent.storage.base import Store

# Judges a list of quotes (one LLM call); see matching/support.py
SupportChecker = Callable[[list[SupportItem]], list[QuoteCheck]]


def gather_evidence(
    store: Store, job: JobRequirements, candidate_id: str, k: int
) -> dict[str, list[SearchHit]]:
    """Hybrid search, scoped to one candidate, for every requirement."""
    return {
        req.id: store.search(evidence_query(req), k=k, candidate_ids=[candidate_id])
        for req in job.requirements
    }


def evidence_query(req: Requirement) -> str:
    """Search for the work ("upgraded PostgreSQL servers"), not only for the name of the skill."""
    return " ".join([req.description, *req.keywords, *req.accepted_activities])


def score_candidate(
    store: Store,
    job: JobRequirements,
    candidate: CandidateRecord,
    batch: RequirementAssessmentBatch,
    policy: ScoringPolicy | None = None,
    check_support: SupportChecker | None = None,
) -> CandidateAssessment:
    """Verify quotes against the resume, optionally check that they support the requirement, then score."""
    judged, rate = verify_evidence(batch.assessments, store.get_candidate_text(candidate.candidate_id))
    if check_support:
        items = quotes_to_check(job, judged)
        judged = apply_support(job, judged, check_support(items) if items else [])
    flags = [f"{a.requirement_id}: {a.flag}" for a in judged if a.flag]
    batch = batch.model_copy(update={"assessments": judged, "risks": [*batch.risks, *flags]})
    return build_assessment(job, candidate, batch, rate, policy)


def build_comparison(job: JobRequirements, assessments: list[CandidateAssessment]) -> ComparisonReport:
    ranking = flag_duplicates(rank_candidates(assessments))
    return ComparisonReport(ranking=ranking, matrix=build_matrix(job, ranking))


def build_report(
    evaluation_id: str,
    job: JobRequirements,
    comparison: ComparisonReport,
    kits: list[InterviewKit],
    errors: list[str],
) -> EvaluationReport:
    """Role-level kit first, then candidate kits in rank order."""
    order = {a.candidate_id: a.rank for a in comparison.ranking}
    kits = sorted(kits, key=lambda k: -1 if k.candidate_id is None else order.get(k.candidate_id, 10**6))
    return EvaluationReport(
        evaluation_id=evaluation_id, job=job, comparison=comparison, interview_kits=kits, errors=errors
    )
