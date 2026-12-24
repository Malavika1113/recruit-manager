"""Deterministic, explainable scoring.

The LLM classifies evidence per requirement; this module turns those classifications into scores,
recommendations and a ranking with fixed, auditable rules. The same inputs always give the same
outputs, and the policy can be tuned without touching prompts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from talent_agent.domain.levels import with_level
from talent_agent.domain.schemas import (
    CandidateAssessment,
    CandidateRecord,
    Importance,
    JobRequirements,
    MatchStatus,
    Recommendation,
    RequirementAssessment,
    RequirementAssessmentBatch,
)


@dataclass(frozen=True)
class ScoringPolicy:
    importance_weights: dict[Importance, float] = field(
        default_factory=lambda: {Importance.must_have: 3.0, Importance.nice_to_have: 1.0}
    )
    # Share of a requirement's points earned per evidence level (domain/levels.py)
    level_credit: dict[int, float] = field(
        default_factory=lambda: {5: 1.0, 4: 0.8, 3: 0.5, 2: 0.25, 1: 0.1, 0: 0.0}
    )
    unclear_credit: float = 0.15
    strong_yes_score: float = 80
    yes_score: float = 65
    maybe_score: float = 45
    strong_yes_must_have: float = 0.9
    yes_must_have: float = 0.75

    def credit(self, a: RequirementAssessment) -> float:
        return self.unclear_credit if a.level is None else self.level_credit[a.level]


def _align(job: JobRequirements, batch: RequirementAssessmentBatch) -> list[RequirementAssessment]:
    """One assessment per requirement, in job order. Missing ones become 'unclear'."""
    by_id = {a.requirement_id: a for a in batch.assessments}
    return [
        by_id.get(r.id)
        or RequirementAssessment(
            requirement_id=r.id,
            status=MatchStatus.unclear,
            confidence=0.0,
            reasoning="The model returned no assessment for this requirement.",
        )
        for r in job.requirements
    ]


def build_assessment(
    job: JobRequirements,
    candidate: CandidateRecord,
    batch: RequirementAssessmentBatch,
    verification_rate: float,
    policy: ScoringPolicy | None = None,
) -> CandidateAssessment:
    policy = policy or ScoringPolicy()
    assessments = [with_level(a) for a in _align(job, batch)]
    by_id = {a.requirement_id: a for a in assessments}

    earned = possible = 0.0
    must_earned = must_total = 0.0
    for req in job.requirements:
        weight = policy.importance_weights[req.importance]
        credit = policy.credit(by_id[req.id])
        earned += weight * credit
        possible += weight
        if req.importance == Importance.must_have:
            must_total += 1
            must_earned += credit if by_id[req.id].status != MatchStatus.unclear else 0.0

    score = round(100 * earned / possible, 1) if possible else 0.0
    must_cov = round(must_earned / must_total, 3) if must_total else 1.0

    return CandidateAssessment(
        candidate_id=candidate.candidate_id,
        candidate_name=candidate.profile.full_name,
        filename=candidate.filename,
        email=candidate.profile.email,
        phone=candidate.profile.phone,
        score=score,
        must_have_coverage=must_cov,
        recommendation=recommend(score, must_cov, policy),
        years_experience=candidate.profile.total_years_experience,
        assessments=assessments,
        strengths=batch.strengths,
        gaps=batch.gaps,
        risks=batch.risks,
        evidence_verification_rate=round(verification_rate, 3),
    )


def recommend(score: float, must_cov: float, policy: ScoringPolicy) -> Recommendation:
    if score >= policy.strong_yes_score and must_cov >= policy.strong_yes_must_have:
        return Recommendation.strong_yes
    if score >= policy.yes_score and must_cov >= policy.yes_must_have:
        return Recommendation.yes
    if score >= policy.maybe_score:
        return Recommendation.maybe
    return Recommendation.no


_TIER = {Recommendation.strong_yes: 0, Recommendation.yes: 1, Recommendation.maybe: 2, Recommendation.no: 3}


def rank_candidates(assessments: list[CandidateAssessment]) -> list[CandidateAssessment]:
    """Recommendation tier first (so must-have gaps weigh in), then score, then must-have coverage."""
    ordered = sorted(
        assessments,
        key=lambda a: (_TIER[a.recommendation], -a.score, -a.must_have_coverage, a.candidate_name),
    )
    return [a.model_copy(update={"rank": i}) for i, a in enumerate(ordered, start=1)]


def build_matrix(
    job: JobRequirements, ranking: list[CandidateAssessment]
) -> dict[str, dict[str, MatchStatus]]:
    return {
        req.id: {
            a.candidate_id: next(x.status for x in a.assessments if x.requirement_id == req.id)
            for a in ranking
        }
        for req in job.requirements
    }
