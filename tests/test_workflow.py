"""End-to-end LangGraph workflow with a fake analyst, in-memory store and hashing embedder."""

from __future__ import annotations

from conftest import FakeAnalyst

from talent_agent.domain.schemas import MatchStatus
from talent_agent.graph import ResumeInput, WorkflowConfig
from talent_agent.services.evaluation import EvaluationService
from talent_agent.services.report import render_markdown


def _service(store, analyst, **cfg) -> EvaluationService:
    return EvaluationService(store, analyst, WorkflowConfig(**({"interview_top_n": 2} | cfg)))


def test_full_workflow_ranks_and_builds_kits(store, fake_analyst, sample_resume_paths, sample_job_text):
    svc = _service(store, fake_analyst)
    events = []
    report = svc.run(
        sample_job_text,
        svc.resumes_from_paths(sample_resume_paths),
        on_progress=lambda node, update: events.append(node),
    )

    ranking = report.comparison.ranking
    assert len(ranking) == 4
    assert ranking[0].candidate_name == "Priya Raman"
    assert ranking[-1].candidate_name == "Daniel Ferreira"
    assert ranking[0].score > ranking[-1].score
    assert all(a.evidence_verification_rate == 1.0 for a in ranking if any(x.evidence for x in a.assessments))

    # Matrix covers every requirement x candidate
    assert set(report.comparison.matrix) == {r.id for r in report.job.requirements}
    assert report.comparison.matrix["R4"][ranking[0].candidate_id] == MatchStatus.met

    # Role kit first, then the top-2 candidates in rank order
    kits = report.interview_kits
    assert [k.candidate_name for k in kits] == [None, ranking[0].candidate_name, ranking[1].candidate_name]
    assert report.comparison.narrative.executive_summary.startswith("Priya")

    # Every step of the graph ran
    for node in (
        "parse_job",
        "ingest_resume",
        "assess_candidate",
        "rank",
        "compare",
        "interview_kit",
        "finalize",
    ):
        assert node in events

    # Persisted and renderable
    assert store.get_report(report.evaluation_id) is not None
    assert store.get_evaluation_summary(report.evaluation_id).status == "completed"
    md = render_markdown(report)
    assert "## Ranking" in md and "Priya Raman" in md and "Interview kits" in md


def test_bad_files_are_reported_not_fatal(store, sample_resume_paths, sample_job_text):
    analyst = FakeAnalyst(fail_on="Marcus")
    svc = _service(store, analyst)
    resumes = svc.resumes_from_paths(sample_resume_paths) + [ResumeInput(filename="empty.txt", data=b"   ")]
    report = svc.run(sample_job_text, resumes)

    assert len(report.comparison.ranking) == 3
    assert any("empty.txt" in e for e in report.errors)
    assert any("marcus" in e.lower() for e in report.errors)


def test_reindexing_same_resume_skips_extraction(store, fake_analyst, sample_resume_paths, sample_job_text):
    svc = _service(store, fake_analyst)
    resumes = svc.resumes_from_paths(sample_resume_paths[:1])
    svc.run(sample_job_text, resumes)
    svc.run(sample_job_text, resumes + resumes)  # duplicate in the same batch too
    assert fake_analyst.calls.count("extract_candidate") == 1
    assert len(svc.list_evaluations()) == 2


def test_text_resumes_and_no_interviews(store, fake_analyst, sample_job_text):
    svc = _service(store, fake_analyst, interview_top_n=0)
    resumes = svc.resumes_from_texts(
        [{"name": "alex", "text": "Alex Kim\nEXPERIENCE\n- Built Kafka pipelines in Python on Kubernetes"}]
    )
    report = svc.run(sample_job_text, resumes)
    assert report.comparison.ranking[0].candidate_name == "Alex Kim"
    assert [k.candidate_id for k in report.interview_kits] == [None]
