"""Host-driven screening: an external assistant does the reasoning, the server validates and scores."""

from __future__ import annotations

import pytest
from conftest import SAMPLE_JOB, FakeAnalyst

from talent_agent.domain.schemas import (
    CandidateProfile,
    ComparisonNarrative,
    EvidenceQuote,
    InterviewKit,
    InterviewQuestion,
    MatchStatus,
    QuestionCategory,
    RequirementAssessment,
    RequirementAssessmentBatch,
    SearchHit,
)
from talent_agent.graph import WorkflowConfig
from talent_agent.services.evaluation import EvaluationService
from talent_agent.services.host_workflow import HostWorkflow, HostWorkflowError


@pytest.fixture
def host(store) -> HostWorkflow:
    return HostWorkflow(store, WorkflowConfig(interview_top_n=2))


def _hits(evidence: dict) -> dict[str, list[SearchHit]]:
    """Turn get_candidate_evidence output back into SearchHits so FakeAnalyst can 'reason' like a host."""
    return {
        r["id"]: [
            SearchHit(candidate_id="x", section=e["section"], content=e["passage"], score=1.0)
            for e in r["retrieved_evidence"]
        ]
        for r in evidence["requirements"]
    }


def test_full_host_driven_flow(host, store, sample_resume_paths, sample_job_text):
    fake = FakeAnalyst()
    started = host.start(sample_job_text, EvaluationService.resumes_from_paths(sample_resume_paths))
    eid = started["evaluation_id"]
    assert len(started["candidates"]) == 4
    assert {c["name"] for c in started["candidates"]} >= {"Priya Raman", "Marcus Okafor"}  # guessed names
    assert "guidelines" in started and store.get_evaluation_summary(eid).status == "awaiting_host"

    with pytest.raises(HostWorkflowError, match="submit_job_requirements"):
        host.candidate_evidence(eid, started["candidates"][0]["candidate_id"])

    host.submit_requirements(eid, SAMPLE_JOB)
    for cand in started["candidates"]:
        evidence = host.candidate_evidence(eid, cand["candidate_id"])
        assert evidence["needs_profile"] and evidence["resume_text"]
        batch = fake.assess(SAMPLE_JOB, None, _hits(evidence))
        profile = CandidateProfile(
            full_name=cand["name"], summary="Host-extracted.", total_years_experience=5
        )
        result = host.submit_assessment(eid, cand["candidate_id"], batch, profile)
        assert result["unverified_quotes"] == []

    ranking = host.ranking(eid)
    assert ranking["ranking"][0]["name"] == "Priya Raman"
    assert ranking["not_yet_assessed"] == []
    top = ranking["ranking"][0]["candidate_id"]

    q = InterviewQuestion(question="Q?", category=QuestionCategory.technical, rationale="r")
    md = host.finalize(
        eid,
        ComparisonNarrative(executive_summary="Priya leads."),
        [InterviewKit(questions=[q]), InterviewKit(candidate_id=top, questions=[q])],
    )
    assert "Priya leads." in md and "Interview kits" in md
    report = store.get_report(eid)
    assert report.interview_kits[0].candidate_id is None
    assert report.interview_kits[1].candidate_name == "Priya Raman"
    assert store.get_evaluation_summary(eid).status == "completed"
    assert store.get_candidate(top).profile.summary == "Host-extracted."  # profile was updated


def test_hallucinated_quote_from_host_is_downgraded(host, sample_resume_paths, sample_job_text):
    started = host.start(sample_job_text, EvaluationService.resumes_from_paths(sample_resume_paths[:1]))
    eid, cid = started["evaluation_id"], started["candidates"][0]["candidate_id"]
    host.submit_requirements(eid, SAMPLE_JOB)
    batch = RequirementAssessmentBatch(
        assessments=[
            RequirementAssessment(
                requirement_id="R1",
                status=MatchStatus.met,
                confidence=0.95,
                evidence=[EvidenceQuote(quote="Won the Turing Award for Python")],
                reasoning="claimed",
            )
        ]
    )
    result = host.submit_assessment(eid, cid, batch)
    assert result["unverified_quotes"][0]["quote"].startswith("Won the Turing")
    assert result["downgraded"] == ["R1"]
    assert set(result["missing_requirement_ids"]) == {"R2", "R3", "R4", "R5", "R6"}


def test_host_rejects_bad_input(host, sample_resume_paths, sample_job_text):
    with pytest.raises(HostWorkflowError):
        host.submit_requirements("does-not-exist", SAMPLE_JOB)
    started = host.start(sample_job_text, EvaluationService.resumes_from_paths(sample_resume_paths[:1]))
    dup = SAMPLE_JOB.model_copy(update={"requirements": SAMPLE_JOB.requirements[:1] * 2})
    with pytest.raises(HostWorkflowError, match="unique"):
        host.submit_requirements(started["evaluation_id"], dup)
    host.submit_requirements(started["evaluation_id"], SAMPLE_JOB)
    with pytest.raises(HostWorkflowError, match="No candidate"):
        host.ranking(started["evaluation_id"])
