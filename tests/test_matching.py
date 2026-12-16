from __future__ import annotations

from conftest import SAMPLE_JOB

from talent_agent.domain.schemas import (
    CandidateProfile,
    CandidateRecord,
    EvidenceQuote,
    MatchStatus,
    Recommendation,
    RequirementAssessment,
    RequirementAssessmentBatch,
)
from talent_agent.matching import build_assessment, build_matrix, rank_candidates, verify_evidence

RESUME = "Built Django REST APIs for payment reconciliation.\nMigrated 30 services to Kubernetes (AWS EKS)."


def _ra(rid, status, quote=None):
    return RequirementAssessment(
        requirement_id=rid,
        status=status,
        confidence=0.9,
        evidence=[EvidenceQuote(quote=quote)] if quote else [],
        reasoning="r",
    )


def _candidate(cid="c1", name="A"):
    return CandidateRecord(
        candidate_id=cid,
        filename=f"{name}.txt",
        file_hash=cid,
        profile=CandidateProfile(full_name=name, summary=""),
    )


def test_verified_quote_keeps_status():
    out, rate = verify_evidence([_ra("R1", MatchStatus.met, "Built Django REST APIs")], RESUME)
    assert out[0].evidence[0].verified
    assert out[0].status == MatchStatus.met
    assert rate == 1.0


def test_hallucinated_quote_downgrades_met_to_partial():
    out, rate = verify_evidence(
        [_ra("R4", MatchStatus.met, "Designed Kafka pipelines at Google scale")], RESUME
    )
    assert not out[0].evidence[0].verified
    assert out[0].status == MatchStatus.partial
    assert out[0].confidence <= 0.4
    assert rate == 0.0


def test_quote_matching_tolerates_whitespace_and_punctuation():
    out, _ = verify_evidence(
        [_ra("R3", MatchStatus.met, "migrated 30 services to  Kubernetes (AWS EKS)")], RESUME
    )
    assert out[0].evidence[0].verified


def _batch(statuses: dict[str, MatchStatus]) -> RequirementAssessmentBatch:
    return RequirementAssessmentBatch(assessments=[_ra(rid, s) for rid, s in statuses.items()])


def test_scoring_all_met_is_100_and_strong_yes():
    batch = _batch({r.id: MatchStatus.met for r in SAMPLE_JOB.requirements})
    a = build_assessment(SAMPLE_JOB, _candidate(), batch, 1.0)
    assert a.score == 100
    assert a.must_have_coverage == 1.0
    assert a.recommendation == Recommendation.strong_yes


def test_scoring_weights_must_haves():
    # 4 must-haves (weight 3) met, 2 nice-to-haves (weight 1) missing -> 12/14
    statuses = {r.id: MatchStatus.met for r in SAMPLE_JOB.requirements[:4]}
    statuses |= {"R5": MatchStatus.not_met, "R6": MatchStatus.not_met}
    a = build_assessment(SAMPLE_JOB, _candidate(), _batch(statuses), 1.0)
    assert a.score == round(100 * 12 / 14, 1)
    assert a.must_have_coverage == 1.0


def test_missing_assessments_become_unclear():
    a = build_assessment(SAMPLE_JOB, _candidate(), _batch({"R1": MatchStatus.met}), 1.0)
    assert len(a.assessments) == len(SAMPLE_JOB.requirements)
    assert a.assessments[1].status == MatchStatus.unclear
    assert a.recommendation == Recommendation.no


def test_ranking_prefers_recommendation_tier_then_score():
    strong = build_assessment(
        SAMPLE_JOB,
        _candidate("c1", "Strong"),
        _batch({r.id: MatchStatus.met for r in SAMPLE_JOB.requirements}),
        1,
    )
    weak = build_assessment(SAMPLE_JOB, _candidate("c2", "Weak"), _batch({"R1": MatchStatus.met}), 1)
    ranking = rank_candidates([weak, strong])
    assert [a.candidate_name for a in ranking] == ["Strong", "Weak"]
    assert [a.rank for a in ranking] == [1, 2]
    matrix = build_matrix(SAMPLE_JOB, ranking)
    assert matrix["R2"] == {"c1": MatchStatus.met, "c2": MatchStatus.unclear}
