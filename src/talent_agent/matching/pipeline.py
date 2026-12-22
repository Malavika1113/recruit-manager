"""Non-LLM building blocks shared by the LangGraph workflow and the host-driven (MCP client) workflow."""

from __future__ import annotations

from talent_agent.domain.schemas import (
    CandidateAssessment,
    CandidateRecord,
    ComparisonReport,
    EvaluationReport,
    InterviewKit,
    JobRequirements,
    RequirementAssessmentBatch,
    SearchHit,
)
from talent_agent.matching.duplicates import flag_duplicates
from talent_agent.matching.evidence import verify_evidence
from talent_agent.matching.scoring import ScoringPolicy, build_assessment, build_matrix, rank_candidates
from talent_agent.storage.base import Store


def gather_evidence(
    store: Store, job: JobRequirements, candidate_id: str, k: int
) -> dict[str, list[SearchHit]]:
    """Hybrid search, scoped to one candidate, for every requirement."""
    return {
        req.id: store.search(f"{req.description} {' '.join(req.keywords)}", k=k, candidate_ids=[candidate_id])
        for req in job.requirements
    }


def score_candidate(
    store: Store,
    job: JobRequirements,
    candidate: CandidateRecord,
    batch: RequirementAssessmentBatch,
    policy: ScoringPolicy | None = None,
) -> CandidateAssessment:
    """Verify quoted evidence against the resume, then apply the deterministic scoring policy."""
    verified, rate = verify_evidence(batch.assessments, store.get_candidate_text(candidate.candidate_id))
    batch = batch.model_copy(update={"assessments": verified})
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
