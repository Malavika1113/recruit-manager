"""Duplicate detection: resumes that may belong to the same person are flagged, never merged."""

from __future__ import annotations

import json
import shutil

from test_inbox import DEVOPS, _counts, _first_run, _inbox, _refresh_and_wait

from talent_agent.domain.schemas import (
    CandidateAssessment,
    ComparisonReport,
    EvaluationReport,
    JobRequirements,
    Recommendation,
)
from talent_agent.matching.duplicates import (
    flag_duplicates,
    interview_shortlist,
    normalize_name,
    normalize_phone,
)
from talent_agent.services.inbox import CONTACTS_VERSION
from talent_agent.services.report import render_markdown


def _entry(cid: str, name: str, email: str | None = None, phone: str | None = None) -> CandidateAssessment:
    return CandidateAssessment(
        candidate_id=cid,
        candidate_name=name,
        filename=f"{cid}.txt",
        email=email,
        phone=phone,
        score=50,
        must_have_coverage=0.5,
        recommendation=Recommendation.maybe,
        assessments=[],
    )


def test_phone_numbers_match_across_formats():
    assert normalize_phone("+44 20 7946 0106") == normalize_phone("020 7946 0106")
    assert normalize_phone("(020) 7946-0106") == normalize_phone("+44 (0)20 7946 0106")
    assert normalize_phone("12345") == ""  # too short to trust


def test_names_match_ignoring_case_accents_punctuation_and_order():
    assert normalize_name("Rossi, Giulia") == normalize_name("giulia ROSSI")
    assert normalize_name("José Núñez") == normalize_name("Jose Nunez")
    assert normalize_name("渡辺 健二") == normalize_name("健二 渡辺")  # any script
    assert normalize_name("Kenji") == ""  # a single word is too weak


def test_flags_same_email_phone_or_name_both_ways():
    ranking = [
        _entry("a", "Ravi Menon", email="Ravi.Menon@Example.com", phone="+44 161 496 0302"),
        _entry("b", "R. Menon", email="ravi.menon@example.com"),
        _entry("c", "Amelia Clarke", phone="0161 496 0302"),
        _entry("d", "Chloe Martin"),
        _entry("e", "Chloe  Martin"),
        _entry("f", "Sofia Almeida", email="sofia@example.com", phone="+351 21 000 0201"),
    ]

    flagged = {a.candidate_id: a for a in flag_duplicates(ranking)}

    assert [(d.candidate_id, d.reasons) for d in flagged["a"].possible_duplicates] == [
        ("b", ["email"]),
        ("c", ["phone"]),
    ]
    assert [(d.candidate_id, d.reasons) for d in flagged["b"].possible_duplicates] == [("a", ["email"])]
    assert [(d.candidate_id, d.reasons) for d in flagged["d"].possible_duplicates] == [("e", ["name"])]
    assert flagged["f"].possible_duplicates == []  # different person: no flag
    assert [a.candidate_id for a in flag_duplicates(ranking)] == list("abcdef")  # order kept


def test_new_version_of_same_person_is_flagged_not_merged(tmp_path):
    role, inbox, analyst, _ = _first_run(tmp_path)
    original = sorted((role / "resumes").iterdir())[0]
    newer = role / "resumes" / f"{original.stem}_2025{original.suffix}"
    newer.write_text(original.read_text() + "\nAlso: led a Kubernetes upgrade in 2025.\n")

    status = _refresh_and_wait(inbox)["devops-architect"]

    assert _counts(analyst)["assess"] == 1  # only the new version
    report = inbox.store.get_report(status.evaluation_id)
    by_file = {a.filename: a for a in report.comparison.ranking}
    assert len(report.comparison.ranking) == 4  # both versions are kept
    pair = by_file[original.name].possible_duplicates
    assert [d.filename for d in pair] == [newer.name]
    assert set(pair[0].reasons) == {"email", "phone", "name"}
    assert [d.filename for d in by_file[newer.name].possible_duplicates] == [original.name]
    others = [a for a in report.comparison.ranking if a.filename not in {original.name, newer.name}]
    assert all(not a.possible_duplicates for a in others)
    saved_md = (tmp_path / "reports" / "devops-architect" / "report.md").read_text()
    assert "Possible duplicates" in saved_md and newer.name in saved_md


def test_exact_copy_added_later_counts_once_without_ai(tmp_path):
    role, inbox, analyst, _ = _first_run(tmp_path)
    original = sorted((role / "resumes").iterdir())[0]
    shutil.copy(original, role / "resumes" / f"copy_of_{original.name}")

    status = _refresh_and_wait(inbox)["devops-architect"]

    assert "assess" not in analyst.calls and "extract_candidate" not in analyst.calls
    report = inbox.store.get_report(status.evaluation_id)
    assert len(report.comparison.ranking) == 3
    assert all(not a.possible_duplicates for a in report.comparison.ranking)


def test_reports_saved_before_duplicate_detection_are_checked_without_ai(tmp_path):
    role = tmp_path / "inbox" / "devops-architect"
    (role / "resumes").mkdir(parents=True)
    shutil.copy(DEVOPS / "job.md", role / "job.md")
    first = sorted((DEVOPS / "resumes").iterdir())[0]
    shutil.copy(first, role / "resumes" / first.name)
    (role / "resumes" / f"old_{first.name}").write_text(first.read_text() + "\nOlder version.\n")
    _refresh_and_wait(_inbox(tmp_path)[0])

    # Make the saved report look like one written before this feature existed
    saved = tmp_path / "reports" / "devops-architect"
    manifest = json.loads((saved / "manifest.json").read_text())
    manifest.pop("contacts_version")
    (saved / "manifest.json").write_text(json.dumps(manifest))
    report = json.loads((saved / "report.json").read_text())
    for a in report["comparison"]["ranking"]:
        a.pop("email"), a.pop("phone"), a.pop("possible_duplicates")
    (saved / "report.json").write_text(json.dumps(report))

    inbox, analyst = _inbox(tmp_path)  # restart
    status = _refresh_and_wait(inbox)["devops-architect"]

    assert analyst.calls == []  # no AI needed
    upgraded = inbox.store.get_report(status.evaluation_id)
    assert all(a.possible_duplicates for a in upgraded.comparison.ranking)
    assert json.loads((saved / "manifest.json").read_text())["contacts_version"] == CONTACTS_VERSION
    assert "Possible duplicates" in (saved / "report.md").read_text()


def test_markdown_keeps_same_name_columns_apart():
    ranking = flag_duplicates([_entry("a", "Chloe Martin"), _entry("b", "Chloe Martin")])
    report = EvaluationReport(
        evaluation_id="x",
        job=JobRequirements(title="HR", summary="s", requirements=[]),
        comparison=ComparisonReport(ranking=ranking, matrix={}),
    )
    md = render_markdown(report)

    assert "Chloe Martin (a.txt) and Chloe Martin (b.txt): same name" in md
    assert md.count("Possible duplicate of") == 2
    assert "| Chloe Martin (a.txt) | Chloe Martin (b.txt) |" in md  # matrix columns stay apart


def test_interview_shortlist_counts_possible_duplicates_once():
    ranking = flag_duplicates(
        [
            _entry("a", "Ravi Menon", email="ravi@example.com"),  # newer version, ranked higher
            _entry("b", "Ravi Menon", email="ravi@example.com"),  # older version of the same person
            _entry("c", "Amelia Clarke"),
            _entry("d", "Chloe Martin"),
        ]
    )

    assert [a.candidate_id for a in interview_shortlist(ranking, 3)] == ["a", "c", "d"]
    assert [a.candidate_id for a in interview_shortlist(ranking, 1)] == ["a"]
    assert interview_shortlist(ranking, 0) == []


def test_interview_questions_go_to_one_version_of_a_duplicate(store, fake_analyst, sample_job_text):
    from talent_agent.graph import ResumeInput, WorkflowConfig
    from talent_agent.services.evaluation import EvaluationService

    first, other = sorted((DEVOPS / "resumes").iterdir())[:2]
    resumes = [
        ResumeInput(filename=first.name, data=first.read_bytes()),
        ResumeInput(
            filename=f"v2_{first.name}", data=first.read_bytes() + b"\nAlso: Kubernetes, Terraform, AWS.\n"
        ),
        ResumeInput(filename=other.name, data=other.read_bytes()),
    ]
    svc = EvaluationService(store, fake_analyst, WorkflowConfig(interview_top_n=2))

    report = svc.run(sample_job_text, resumes)

    by_id = {a.candidate_id: a for a in report.comparison.ranking}
    kit_files = sorted(by_id[k.candidate_id].filename for k in report.interview_kits if k.candidate_id)
    assert len(kit_files) == 2 and other.name in kit_files  # one version of the duplicate + the other person
    assert len({first.name, f"v2_{first.name}"} & set(kit_files)) == 1


def test_saved_reports_get_full_phone_numbers_and_trimmed_kits_without_ai(tmp_path):
    role = tmp_path / "inbox" / "devops-architect"
    (role / "resumes").mkdir(parents=True)
    shutil.copy(DEVOPS / "job.md", role / "job.md")
    first = sorted((DEVOPS / "resumes").iterdir())[0]  # Aarav Mehta, +91 98765 01001
    shutil.copy(first, role / "resumes" / first.name)
    (role / "resumes" / f"old_{first.name}").write_text(first.read_text() + "\nOlder version.\n")
    _refresh_and_wait(_inbox(tmp_path)[0])

    # Make it look like a report saved with the old phone reading and a kit for both versions
    saved = tmp_path / "reports" / "devops-architect"
    manifest = json.loads((saved / "manifest.json").read_text())
    manifest.pop("contacts_version")
    (saved / "manifest.json").write_text(json.dumps(manifest))
    report = json.loads((saved / "report.json").read_text())
    for a in report["comparison"]["ranking"]:
        a["phone"] = "+91 98765 0100"  # last digit lost
    kit = next(k for k in report["interview_kits"] if k["candidate_id"])
    lower = report["comparison"]["ranking"][1]
    report["interview_kits"].append(
        {**kit, "candidate_id": lower["candidate_id"], "candidate_name": lower["candidate_name"]}
    )
    (saved / "report.json").write_text(json.dumps(report))

    inbox, analyst = _inbox(tmp_path)
    status = _refresh_and_wait(inbox)["devops-architect"]

    assert analyst.calls == []
    upgraded = inbox.store.get_report(status.evaluation_id)
    assert {a.phone for a in upgraded.comparison.ranking} == {"+91 98765 01001"}
    assert lower["candidate_id"] not in {k.candidate_id for k in upgraded.interview_kits}
    assert json.loads((saved / "manifest.json").read_text())["contacts_version"] == CONTACTS_VERSION
