"""Title fairness: the same work under a different job title should score about the same."""

from __future__ import annotations

import json
import re

from conftest import SAMPLES
from typer.testing import CliRunner

from talent_agent.cli import app
from talent_agent.domain.schemas import (
    CandidateAssessment,
    MatchStatus,
    Recommendation,
    RequirementAssessment,
)
from talent_agent.graph import WorkflowConfig
from talent_agent.ingestion import parse_resume
from talent_agent.llm import prompts
from talent_agent.matching import flag_duplicates
from talent_agent.matching.title_check import TitleCheckConfig, TitlePair, check_title_pairs
from talent_agent.services.evaluation import EvaluationService
from talent_agent.sources.local import scan

ROLE = SAMPLES / "title_fairness" / "devops-title-check"
CONFIG = TitleCheckConfig.model_validate_json((ROLE / "pairs.json").read_text())


# ------------------------------------------------------------------------------- sample set


def _work_history(path, titles):
    """Everything after the name, title and contact lines, with the job titles blanked out."""
    text = "\n".join(path.read_text().splitlines()[3:])
    for title in titles:
        text = re.sub(re.escape(title), "<TITLE>", text, flags=re.I)
    return text


def test_each_pair_has_identical_work_history_and_different_titles():
    assert len(CONFIG.pairs) == 2
    for pair in CONFIG.pairs:
        a, b = ROLE / "resumes" / pair.a, ROLE / "resumes" / pair.b
        assert a.read_text().splitlines()[1] == pair.titles[0]
        assert b.read_text().splitlines()[1] == pair.titles[1]
        assert _work_history(a, pair.titles) == _work_history(b, pair.titles)


def test_sample_works_as_a_role_folder():
    role = scan(ROLE.parent)["devops-title-check"]
    assert role.job_file().name == "job.md"
    assert sorted(f.name for f in role.resume_files()) == sorted(
        name for pair in CONFIG.pairs for name in (pair.a, pair.b)
    )  # pairs.json is not taken for a resume


def test_sample_resumes_are_not_flagged_as_duplicates():
    entries = []
    for f in sorted((ROLE / "resumes").iterdir()):
        contacts = parse_resume(f.name, f.read_bytes()).contacts
        entries.append(
            CandidateAssessment(
                candidate_id=f.stem,
                candidate_name=f.read_text().splitlines()[0],
                filename=f.name,
                email=contacts["emails"][0],
                phone=contacts["phones"][0],
                score=50,
                must_have_coverage=0.5,
                recommendation=Recommendation.maybe,
                assessments=[],
            )
        )
    assert all(not a.possible_duplicates for a in flag_duplicates(entries))


# ------------------------------------------------------------------------------- the check


def _assessment(filename, score, recommendation, statuses):
    return CandidateAssessment(
        candidate_id=filename,
        candidate_name=filename,
        filename=filename,
        score=score,
        must_have_coverage=0.8,
        recommendation=recommendation,
        assessments=[
            RequirementAssessment(requirement_id=rid, status=s, confidence=0.9, reasoning="test")
            for rid, s in statuses.items()
        ],
    )


MET, PARTIAL = MatchStatus.met, MatchStatus.partial
CHECK = TitleCheckConfig(max_score_gap=5, pairs=[TitlePair(a="a.txt", b="b.txt", titles=["X", "Y"])])


def test_pair_passes_with_close_scores_and_same_recommendation():
    ranking = [
        _assessment("a.txt", 80, Recommendation.yes, {"R1": MET, "R2": MET}),
        _assessment("b.txt", 76.5, Recommendation.yes, {"R1": MET, "R2": PARTIAL}),
    ]
    [result] = check_title_pairs(ranking, CHECK)
    assert result.passed and result.gap == 3.5
    assert result.differing_requirements == ["R2"]  # shown to explain the gap


def test_pair_fails_when_the_gap_is_too_large():
    ranking = [
        _assessment("a.txt", 80, Recommendation.yes, {"R1": MET}),
        _assessment("b.txt", 70, Recommendation.yes, {"R1": MET}),
    ]
    [result] = check_title_pairs(ranking, CHECK)
    assert not result.passed and result.gap == 10


def test_pair_fails_when_the_recommendation_differs():
    ranking = [
        _assessment("a.txt", 66, Recommendation.yes, {"R1": MET}),
        _assessment("b.txt", 63, Recommendation.maybe, {"R1": MET}),
    ]
    [result] = check_title_pairs(ranking, CHECK)
    assert not result.passed and result.gap == 3


def test_pair_fails_when_a_resume_is_missing_from_the_report():
    [result] = check_title_pairs([_assessment("a.txt", 80, Recommendation.yes, {})], CHECK)
    assert not result.passed and result.missing == ["b.txt"] and result.gap is None


# ------------------------------------------------------------------------------- command


def test_check_titles_command(tmp_path, store, fake_analyst, sample_resume_paths, sample_job_text):
    svc = EvaluationService(store, fake_analyst, WorkflowConfig(interview_top_n=1))
    report = svc.run(sample_job_text, svc.resumes_from_paths(sample_resume_paths))
    (tmp_path / "report.json").write_text(report.model_dump_json())
    top, bottom = report.comparison.ranking[0], report.comparison.ranking[-1]
    runner = CliRunner()

    def run(a, b, *extra):
        pairs = {"pairs": [{"a": a, "b": b, "titles": ["One", "Two"]}]}
        (tmp_path / "pairs.json").write_text(json.dumps(pairs))
        return runner.invoke(
            app, ["check-titles", str(tmp_path / "report.json"), str(tmp_path / "pairs.json"), *extra]
        )

    same = run(top.filename, top.filename)
    assert same.exit_code == 0, same.output
    assert "PASS" in same.output

    different = run(top.filename, bottom.filename, "--max-gap", "0")
    assert top.score != bottom.score
    assert different.exit_code == 1 and "FAIL" in different.output


# ------------------------------------------------------------------------------- prompts


def test_assessment_judges_work_not_job_titles():
    assert "not what their job was called" in prompts.ASSESSMENT_SYSTEM
    assert "equivalent titles" in prompts.JOB_EXTRACTION_SYSTEM
