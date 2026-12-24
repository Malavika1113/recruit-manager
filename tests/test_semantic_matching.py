"""Evidence levels, the support check and the meaning check (all offline, with a fake AI)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import SAMPLE_JOB, FakeAnalyst
from typer.testing import CliRunner

from talent_agent.cli import app
from talent_agent.config import Settings
from talent_agent.domain.levels import LEVEL_TEXT, level_label, with_level
from talent_agent.domain.schemas import (
    ActivityMatch,
    CandidateAssessment,
    CandidateProfile,
    CandidateRecord,
    ComparisonReport,
    EvaluationReport,
    EvidenceQuote,
    ExperienceType,
    Importance,
    JobRequirements,
    MatchStatus,
    QuoteCheck,
    Recommendation,
    Requirement,
    RequirementAssessment,
    RequirementAssessmentBatch,
    RequirementCategory,
    SubjectMatch,
    SupportCheckBatch,
)
from talent_agent.graph import ResumeInput, WorkflowConfig
from talent_agent.ingestion import parse_resume
from talent_agent.llm import prompts
from talent_agent.llm.analyst import PromptAnalyst
from talent_agent.matching import ScoringPolicy, build_assessment, flag_duplicates, verify_evidence
from talent_agent.matching.pipeline import evidence_query
from talent_agent.matching.semantic_check import SemanticCheckConfig, check_semantics
from talent_agent.matching.support import apply_support, quotes_to_check
from talent_agent.services.evaluation import EvaluationService
from talent_agent.services.forwarding import pdf_text
from talent_agent.services.report import render_markdown

ROLE = Path(__file__).resolve().parent.parent / "sample_data/semantic_check/kubernetes-operations"

K8S = Requirement(
    id="R1",
    description="Operational experience on Kubernetes",
    category=RequirementCategory.experience,
    importance=Importance.must_have,
    keywords=["kubernetes", "k8s"],
    subject="Kubernetes",
    experience_type=ExperienceType.operational,
    accepted_activities=["upgraded clusters", "troubleshot production workloads"],
    excluded_activities=["reported cluster costs"],
)
JOB = JobRequirements(title="Platform", summary="s", requirements=[K8S])
BILLING = "Calculated billing for Kubernetes clusters"
OPERATED = "Operated 10 production Kubernetes clusters"
RESUME = f"Kim Example\n{OPERATED}\n{BILLING}\n"


def _ra(level=None, status=MatchStatus.met, quotes=(), rid="R1", **extra):
    return RequirementAssessment(
        requirement_id=rid,
        level=level,
        status=status,
        confidence=0.9,
        evidence=[EvidenceQuote(quote=q) for q in quotes],
        reasoning="why",
        **extra,
    )


def _score(assessment, job=JOB, policy=None):
    candidate = CandidateRecord(
        candidate_id="c", filename="c.txt", file_hash="c", profile=CandidateProfile(full_name="C", summary="")
    )
    return build_assessment(job, candidate, RequirementAssessmentBatch(assessments=[assessment]), 1.0, policy)


# --------------------------------------------------------------------------- levels and score


@pytest.mark.parametrize(
    ("level", "score", "status"),
    [
        (5, 100, MatchStatus.met),
        (4, 80, MatchStatus.met),
        (3, 50, MatchStatus.partial),
        (2, 25, MatchStatus.not_met),
        (1, 10, MatchStatus.not_met),
        (0, 0, MatchStatus.not_met),
    ],
)
def test_each_level_earns_its_agreed_credit(level, score, status):
    # The status sent by the AI is deliberately wrong: the level decides
    result = _score(_ra(level, MatchStatus.partial))
    assert result.score == score
    assert result.must_have_coverage == score / 100
    assert result.assessments[0].status == status


@pytest.mark.parametrize(
    ("subject", "activity", "full", "level"),
    [
        ("same", "same_kind", True, 5),
        ("same", "same_kind", False, 4),  # small, assisted or fewer years: still the same work
        ("comparable", "same_kind", True, 3),
        ("comparable", "same_kind", False, 3),
        ("same", "near", True, 2),
        ("comparable", "near", False, 1),
        ("same", "mention_only", True, 1),
        ("comparable", "mention_only", False, 0),
        ("none", "same_kind", True, 0),
        ("same", "none", True, 0),
    ],
)
def test_code_sets_the_level_from_the_three_answers(subject, activity, full, level):
    answers = {
        "subject_match": SubjectMatch(subject),
        "activity_match": ActivityMatch(activity),
        "full_depth": full,
    }
    # A level the AI adds by itself is ignored
    [a] = _verified(_ra(5 if level != 5 else 0, quotes=[OPERATED], **answers))
    assert a.level == level


def test_a_lowered_level_is_not_raised_again_when_scoring():
    answers = {
        "subject_match": SubjectMatch.same,
        "activity_match": ActivityMatch.same_kind,
        "full_depth": True,
    }
    [a] = apply_support(JOB, _verified(_ra(quotes=[BILLING], **answers)), [_check("R1-Q1", False)])
    assert _score(a).score == 25


def test_status_without_level_scores_as_before():
    assert _score(_ra(None, MatchStatus.met)).score == 100
    assert _score(_ra(None, MatchStatus.partial)).score == 50
    assert _score(_ra(None, MatchStatus.not_met)).score == 0
    assert _score(_ra(None, MatchStatus.unclear)).score == 15


def test_unclear_cannot_hide_an_unrelated_mention():
    assert with_level(_ra(1, MatchStatus.unclear)).status == MatchStatus.not_met  # 10%, not 15%
    assert with_level(_ra(0, MatchStatus.unclear)).status == MatchStatus.unclear


def test_credits_can_be_changed():
    policy = ScoringPolicy(level_credit={5: 1, 4: 1, 3: 0, 2: 0, 1: 0, 0: 0})
    assert _score(_ra(1), policy=policy).score == 0


def test_billing_line_no_longer_lifts_a_candidate_to_strong_yes():
    """The case that started this: 6 of 7 must-haves met, plus a billing mention for the seventh."""
    reqs = [K8S.model_copy(update={"id": f"R{i}"}) for i in range(1, 8)]
    nice = [K8S.model_copy(update={"id": f"R{i}", "importance": Importance.nice_to_have}) for i in (8, 9)]
    job = JOB.model_copy(update={"requirements": reqs + nice})
    candidate = CandidateRecord(
        candidate_id="c", filename="c", file_hash="c", profile=CandidateProfile(full_name="C", summary="")
    )

    def result(**seventh):
        batch = [_ra(5, rid=r.id) for r in job.requirements if r.id != "R7"] + [_ra(rid="R7", **seventh)]
        return build_assessment(job, candidate, RequirementAssessmentBatch(assessments=batch), 1.0)

    before = result(status=MatchStatus.partial)
    assert (before.score, before.recommendation) == (93.5, Recommendation.strong_yes)
    now = result(level=1)
    assert (now.score, now.recommendation) == (88.3, Recommendation.yes)


# ------------------------------------------------------------------------------ support check


def _verified(*assessments):
    return verify_evidence(list(assessments), RESUME)[0]


def _check(quote_id, supports):
    return QuoteCheck(quote_id=quote_id, supports=supports, reason="because")


def test_real_quote_that_shows_something_else_drops_to_level_2():
    judged = _verified(_ra(5, quotes=[BILLING]))
    assert judged[0].evidence[0].verified and judged[0].level == 5  # the old check alone lets it pass
    [a] = apply_support(JOB, judged, [_check("R1-Q1", False)])
    assert (a.level, a.status) == (2, MatchStatus.not_met)
    assert "operational experience with Kubernetes" in a.flag and "from level 5 to 2" in a.flag
    assert a.evidence[0].supports is False and a.evidence[0].support_note == "because"


def test_one_supporting_quote_keeps_the_level_and_marks_the_other():
    judged = _verified(_ra(4, quotes=[OPERATED, BILLING]))
    [a] = apply_support(JOB, judged, [_check("R1-Q1", True), _check("R1-Q2", False)])
    assert a.level == 4 and not a.flag
    assert [e.supports for e in a.evidence] == [True, False]


def test_only_quotes_behind_high_ratings_are_checked():
    judged = _verified(_ra(3, quotes=[OPERATED]), _ra(5, quotes=[OPERATED, "Invented the internet"]))
    items = quotes_to_check(JOB, judged)
    assert [i.quote_id for i in items] == ["R1-Q1"]  # not the level 3 one, not the invented quote
    assert apply_support(JOB, judged[:1], [])[0] == judged[0]


def test_high_rating_without_any_quote_is_lowered():
    [a] = apply_support(JOB, _verified(_ra(5)), [])
    assert a.level == 2 and a.flag


def test_invented_quote_drops_to_level_3():
    [a] = _verified(_ra(5, quotes=["Invented the internet"]))
    assert (a.level, a.status) == (3, MatchStatus.partial) and "Downgraded" in a.reasoning


def test_ai_cannot_fill_in_system_fields():
    claimed = _ra(5, flag="fine", quotes=[OPERATED])
    claimed.evidence[0].supports, claimed.evidence[0].support_note = True, "trust me"
    [a] = _verified(claimed)
    assert a.evidence[0].supports is None and a.evidence[0].support_note == "" and a.flag == ""


# ------------------------------------------------------------------------------ whole workflow


class _K8sAnalyst(FakeAnalyst):
    """Rates every Kubernetes line at level 5, so only the support check can catch the billing line."""

    def __init__(self, skip_verdicts: int = 0):
        super().__init__(JOB)
        self.skip_verdicts = skip_verdicts

    def assess(self, job, profile, evidence):
        batch = super().assess(job, profile, evidence)
        for a in batch.assessments:
            a.level = 5 if a.evidence else 0
        return batch

    def check_support(self, job, items):
        result = super().check_support(job, items)
        if self.skip_verdicts > 0:
            self.skip_verdicts -= 1
            return SupportCheckBatch(checks=[])
        return result


def _run(store, analyst, **config):
    text = "Kim Example\nkim@example.com\n\nEXPERIENCE\n- {}.\n"
    resumes = [
        ResumeInput(filename=name, data=text.format(line).replace("Kim", name[:3]).encode())
        for name, line in (("ops.txt", OPERATED), ("bill.txt", BILLING))
    ]
    svc = EvaluationService(store, analyst, WorkflowConfig(interview_top_n=0, **config))
    return svc.run("Operational experience on Kubernetes. " * 3, resumes)


def test_workflow_lowers_the_billing_resume(store):
    analyst = _K8sAnalyst()
    report = _run(store, analyst)
    by_file = {a.filename: a for a in report.comparison.ranking}
    assert by_file["ops.txt"].score == 100 and by_file["bill.txt"].score == 25
    assert any("does not show" in r for r in by_file["bill.txt"].risks)
    assert analyst.calls.count("check_support") == 2  # one call per candidate

    md = render_markdown(report)
    assert "## How the job was understood" in md and "operational: Kubernetes" in md
    assert "2/5: near it, but not the required work" in md
    assert "✅ supports" in md and "⚠ does not support" in md


def test_support_check_can_be_turned_off(store):
    analyst = _K8sAnalyst()
    report = _run(store, analyst, support_check=False)
    assert "check_support" not in analyst.calls
    assert {a.score for a in report.comparison.ranking} == {100}
    assert Settings(_env_file=None).evidence_support_check  # on by default
    on, off = (Settings(_env_file=None, evidence_support_check=v) for v in (True, False))
    assert on.results_fingerprint != off.results_fingerprint  # switching re-evaluates saved reports


def test_missing_verdict_is_asked_again_and_never_ignored(store):
    analyst = _K8sAnalyst(skip_verdicts=1)
    assert not _run(store, analyst, max_concurrency=1).errors
    assert analyst.calls.count("check_support") == 3

    report = _run(type(store)(store.embedder), _K8sAnalyst(skip_verdicts=99))
    assert not report.comparison.ranking
    assert any("did not check 1 of 1 quotes" in e for e in report.errors)


def test_search_looks_for_the_work_not_only_the_skill():
    assert "upgraded clusters" in evidence_query(K8S) and "reported cluster costs" not in evidence_query(K8S)


# ------------------------------------------------------------------------------------ prompts


class _Recorder(PromptAnalyst):
    def _structured(self, schema, system, user):
        self.seen = (schema, system, user)


def test_every_prompt_asks_for_neutral_pronouns():
    systems = [getattr(prompts, name) for name in dir(prompts) if name.endswith("_SYSTEM")]
    assert len(systems) >= 6
    assert all('never "he" or "she"' in s for s in systems)


def test_prompts_carry_the_kind_of_experience():
    recorder = _Recorder()
    recorder.assess(JOB, CandidateProfile(full_name="K", summary=""), {})
    schema, system, user = recorder.seen
    assert "Compare meaning, not words" in system
    assert all(f"- {a.value}: " in system for a in [*SubjectMatch, *ActivityMatch])
    assert "Experience asked for: operational, subject: Kubernetes" in user
    assert "Does not count, for example: reported cluster costs" in user

    # The checker sees the quotes, but not the rating or the reasoning it is meant to check
    recorder.check_support(JOB, quotes_to_check(JOB, _verified(_ra(5, quotes=[BILLING]))))
    schema, system, user = recorder.seen
    assert schema is SupportCheckBatch and f"R1-Q1: {BILLING}" in user
    assert "level" not in user.lower() and "why" not in user


def test_ai_must_answer_the_new_fields_but_old_data_still_loads():
    schema = RequirementAssessmentBatch.model_json_schema()["$defs"]["RequirementAssessment"]
    assert {"involvement", "subject_match", "activity_match", "full_depth", "status"} <= set(
        schema["required"]
    )
    assert "level" not in schema["required"]  # set by the system
    schema = JobRequirements.model_json_schema()["$defs"]["Requirement"]
    assert {"experience_type", "subject", "accepted_activities"} <= set(schema["required"])


def test_report_saved_before_levels_still_loads_and_renders(store):
    report = EvaluationService(store, FakeAnalyst(), WorkflowConfig(interview_top_n=0)).run(
        "Backend engineer with Python. " * 5,
        [ResumeInput(filename="a.txt", data=b"Ann Example\n\nEXPERIENCE\nBuilt FastAPI services in Python.")],
    )
    old = json.loads(report.model_dump_json())
    for r in old["job"]["requirements"]:
        for key in ("subject", "experience_type", "accepted_activities", "excluded_activities"):
            del r[key]
    for c in old["comparison"]["ranking"]:
        for a in c["assessments"]:
            for key in ("level", "involvement", "flag", "subject_match", "activity_match", "full_depth"):
                del a[key]
            for e in a["evidence"]:
                del e["supports"], e["support_note"]
    md = render_markdown(EvaluationReport.model_validate(old))
    assert "How the job was understood" not in md and "/5" not in md and "✔ “" in md


def test_level_labels_print_in_the_pdf():
    assert level_label(None) == ""
    for level in LEVEL_TEXT:
        assert pdf_text(level_label(level)) == level_label(level)


# ------------------------------------------------------------------------------ meaning check

CONFIG = SemanticCheckConfig.model_validate_json((ROLE / "expectations.json").read_text())


def _semantic_report(levels):
    ranking = [
        CandidateAssessment(
            candidate_id=s.file,
            candidate_name=s.file,
            filename=s.file,
            score=50,
            must_have_coverage=0.5,
            recommendation=Recommendation.maybe,
            assessments=[_ra(level, MatchStatus.unclear)],
        )
        for s, level in zip(CONFIG.steps, levels, strict=False)
    ]
    return EvaluationReport(
        evaluation_id="e", job=JOB, comparison=ComparisonReport(ranking=ranking, matrix={})
    )


@pytest.mark.parametrize(
    ("levels", "failing"),
    [
        ([5, 4, 2, 1, 0], []),
        ([5, 3, 2, 0, 0], []),  # one off from expected, billing equal to no mention: still fine
        ([5, 5, 2, 1, 0], [0]),  # operating must be above deploying
        ([5, 4, 3, 3, 0], [2, 3]),  # billing rated like related work
        ([5, 4, 2, 0, 1], [3]),
        ([5, 4, 2, 1, None], [4]),
        ([5, 4, 2, 1], [4]),  # resume missing from the report
    ],
)
def test_meaning_check_rules(levels, failing):
    _, results = check_semantics(_semantic_report(levels), CONFIG)
    assert [i for i, r in enumerate(results) if r.problems] == failing


def test_meaning_check_needs_one_matching_requirement():
    with pytest.raises(ValueError, match="found 0"):
        check_semantics(
            _semantic_report([5, 4, 2, 1, 0]).model_copy(
                update={"job": SAMPLE_JOB.model_copy(update={"requirements": SAMPLE_JOB.requirements[:1]})}
            ),
            CONFIG,
        )


def test_check_semantics_command(tmp_path):
    def run(levels):
        path = tmp_path / "report.json"
        path.write_text(_semantic_report(levels).model_dump_json())
        return CliRunner().invoke(app, ["check-semantics", str(path), str(ROLE / "expectations.json")])

    good, bad = run([5, 4, 2, 1, 0]), run([5, 4, 2, 3, 0])
    assert good.exit_code == 0 and "PASS" in good.output and "FAIL" not in good.output
    assert bad.exit_code == 1 and "FAIL" in bad.output


def test_sample_resumes_differ_only_in_the_kubernetes_line():
    bodies, entries = set(), []
    for step in CONFIG.steps:
        path = ROLE / "resumes" / step.file
        lines = path.read_text().splitlines()
        subject_lines = [line for line in lines if "kubernetes" in line.lower()]
        assert subject_lines == ([] if step.expected_level == 0 else [f"- {step.label}"])
        bodies.add("\n".join(x for i, x in enumerate(lines) if i not in (0, 2) and x not in subject_lines))
        contacts = parse_resume(path.name, path.read_bytes()).contacts
        entries.append(
            CandidateAssessment(
                candidate_id=step.file,
                candidate_name=lines[0],
                filename=step.file,
                email=contacts["emails"][0],
                phone=contacts["phones"][0],
                score=50,
                must_have_coverage=0.5,
                recommendation=Recommendation.maybe,
                assessments=[],
            )
        )
    assert len(bodies) == 1 and len(entries) == 5
    assert all(not a.possible_duplicates for a in flag_duplicates(entries))
    # The answer must not be in the prompt: its examples use another subject
    assert "kubernetes clusters" not in (prompts.ASSESSMENT_SYSTEM + prompts.SUPPORT_SYSTEM).lower()
