"""Folder-based screening: evaluate on refresh, reuse saved reports, re-evaluate only what changed."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from conftest import SAMPLES, FakeAnalyst
from fastapi.testclient import TestClient

from talent_agent.graph import WorkflowConfig
from talent_agent.llm.analyst import UnavailableAnalyst
from talent_agent.llm.embeddings import HashEmbedder
from talent_agent.services import container as container_module
from talent_agent.services.evaluation import EvaluationService
from talent_agent.services.inbox import RoleInbox
from talent_agent.storage.memory import InMemoryStore

DEVOPS = SAMPLES / "inbox" / "devops-architect"


def _add_role(inbox: Path, name: str, resumes: int = 3, source: Path = DEVOPS) -> Path:
    role = inbox / name
    (role / "resumes").mkdir(parents=True)
    shutil.copy(source / "job.md", role / "job.md")
    for f in sorted((source / "resumes").iterdir())[:resumes]:
        shutil.copy(f, role / "resumes" / f.name)
    return role


def _inbox(tmp_path: Path, analyst=None) -> tuple[RoleInbox, FakeAnalyst | None]:
    analyst = analyst if analyst is not None else FakeAnalyst()
    store = InMemoryStore(HashEmbedder(256))
    evaluations = EvaluationService(store, analyst, WorkflowConfig(interview_top_n=1))
    inbox = RoleInbox(evaluations, store, tmp_path / "inbox", tmp_path / "reports", "test-settings")
    return inbox, analyst


def _refresh_and_wait(inbox: RoleInbox):
    inbox.refresh()
    inbox.wait(timeout=60)
    return {r.role: r for r in inbox.list_roles()}


def test_sample_role_has_job_and_ten_resumes():
    assert (DEVOPS / "job.md").is_file()
    assert len(list((DEVOPS / "resumes").iterdir())) == 10


def test_first_refresh_evaluates_and_saves_report(tmp_path):
    _add_role(tmp_path / "inbox", "devops-architect")
    inbox, analyst = _inbox(tmp_path)

    roles = _refresh_and_wait(inbox)

    role = roles["devops-architect"]
    assert role.status == "up_to_date" and role.resume_count == 3 and role.evaluation_id
    assert "extract_job" in analyst.calls
    saved = tmp_path / "reports" / "devops-architect"
    assert {"report.json", "report.md", "manifest.json"} <= {p.name for p in saved.iterdir()}
    assert inbox.store.get_report(role.evaluation_id) is not None
    assert "DevOps Architect" in inbox.job_text("devops-architect")


def test_unchanged_role_is_not_evaluated_again(tmp_path):
    _add_role(tmp_path / "inbox", "devops-architect")
    inbox, analyst = _inbox(tmp_path)
    first = _refresh_and_wait(inbox)["devops-architect"]
    calls = len(analyst.calls)

    again = _refresh_and_wait(inbox)["devops-architect"]

    assert len(analyst.calls) == calls
    assert again.status == "up_to_date" and again.evaluation_id == first.evaluation_id


def test_restart_restores_saved_report_without_llm_calls(tmp_path):
    _add_role(tmp_path / "inbox", "devops-architect")
    first_inbox, _ = _inbox(tmp_path)
    eid = _refresh_and_wait(first_inbox)["devops-architect"].evaluation_id

    restarted, analyst = _inbox(tmp_path)  # new process: empty memory store, same folders
    role = _refresh_and_wait(restarted)["devops-architect"]

    assert analyst.calls == []
    assert role.status == "up_to_date" and role.evaluation_id == eid
    assert restarted.store.get_report(eid) is not None


def test_new_resume_triggers_reevaluation(tmp_path):
    role_dir = _add_role(tmp_path / "inbox", "devops-architect")
    inbox, analyst = _inbox(tmp_path)
    first = _refresh_and_wait(inbox)["devops-architect"]
    calls = len(analyst.calls)

    extra = sorted((DEVOPS / "resumes").iterdir())[5]
    shutil.copy(extra, role_dir / "resumes" / extra.name)
    second = _refresh_and_wait(inbox)["devops-architect"]

    assert len(analyst.calls) > calls
    assert second.resume_count == 4 and second.evaluation_id != first.evaluation_id


def test_edited_job_description_triggers_reevaluation(tmp_path):
    role_dir = _add_role(tmp_path / "inbox", "devops-architect")
    inbox, _ = _inbox(tmp_path)
    first = _refresh_and_wait(inbox)["devops-architect"]

    with (role_dir / "job.md").open("a", encoding="utf-8") as f:
        f.write("\n- Experience with Ansible.\n")
    second = _refresh_and_wait(inbox)["devops-architect"]

    assert second.evaluation_id != first.evaluation_id


def test_incomplete_and_invalid_folders(tmp_path):
    inbox_dir = tmp_path / "inbox"
    (inbox_dir / "no-job" / "resumes").mkdir(parents=True)
    no_resumes = inbox_dir / "no-resumes"
    no_resumes.mkdir()
    shutil.copy(DEVOPS / "job.md", no_resumes / "job.md")
    (inbox_dir / ".hidden").mkdir()
    (inbox_dir / "loose-file.txt").write_text("not a role")
    inbox, analyst = _inbox(tmp_path)

    roles = _refresh_and_wait(inbox)

    assert roles["no-job"].status == "missing_job"
    assert roles["no-resumes"].status == "no_resumes"
    assert ".hidden" not in roles and "loose-file.txt" not in roles
    assert analyst.calls == []


def test_link_pointing_outside_inbox_is_ignored(tmp_path):
    outside = _add_role(tmp_path / "elsewhere", "secret-role")
    inbox_dir = tmp_path / "inbox"
    inbox_dir.mkdir()
    (inbox_dir / "linked-role").symlink_to(outside, target_is_directory=True)
    inbox, _ = _inbox(tmp_path)

    assert _refresh_and_wait(inbox) == {}
    assert inbox.job_text("linked-role") is None


def test_unknown_role_name_is_never_used_as_path(tmp_path):
    _add_role(tmp_path / "inbox", "devops-architect")
    inbox, _ = _inbox(tmp_path)
    _refresh_and_wait(inbox)

    assert inbox.job_text("../elsewhere") is None
    assert inbox.job_text("devops-architect/../../x") is None


def test_without_llm_roles_report_needs_llm(tmp_path):
    _add_role(tmp_path / "inbox", "devops-architect")
    inbox, _ = _inbox(tmp_path, analyst=UnavailableAnalyst())

    assert _refresh_and_wait(inbox)["devops-architect"].status == "needs_llm"


def test_role_endpoints(tmp_path, settings, fake_analyst, monkeypatch):
    _add_role(tmp_path / "inbox", "devops-architect")
    s = settings.model_copy(
        update={"inbox_dir": str(tmp_path / "inbox"), "reports_dir": str(tmp_path / "rep")}
    )
    c = container_module.build_container(s, analyst=fake_analyst)
    monkeypatch.setattr(container_module, "_container", c)
    from talent_agent.api.main import app

    with TestClient(app) as tc:
        assert tc.get("/api/v1/roles").json() == []  # nothing scanned until refresh (start-up scan is off)
        refreshed = tc.post("/api/v1/roles/refresh").json()
        assert [r["role"] for r in refreshed] == ["devops-architect"]
        c.inbox.wait(timeout=60)
        role = tc.get("/api/v1/roles").json()[0]
        assert role["status"] == "up_to_date"
        assert tc.get(f"/api/v1/evaluations/{role['evaluation_id']}").json()["report"]
        assert "DevOps Architect" in tc.get("/api/v1/roles/devops-architect/job").text
        assert tc.get("/api/v1/roles/nope/job").status_code == 404
        assert tc.get("/api/v1/roles/..%2F..%2Fetc/job").status_code == 404


@pytest.mark.parametrize("path", ["/api/v1/roles", "/api/v1/roles/devops-architect/job"])
def test_role_endpoints_require_token(path, settings, fake_analyst, monkeypatch):
    from pydantic import SecretStr

    s = settings.model_copy(update={"auth_token": SecretStr("s3cret")})
    monkeypatch.setattr(
        container_module, "_container", container_module.build_container(s, analyst=fake_analyst)
    )
    from talent_agent.api.main import app

    with TestClient(app) as tc:
        assert tc.get(path).status_code == 401
        assert tc.post("/api/v1/roles/refresh").status_code == 401


class _SkippingAnalyst(FakeAnalyst):
    """Leaves out the last requirement for the first ``skips`` assessment calls."""

    def __init__(self, skips: int):
        super().__init__()
        self.skips = skips

    def assess(self, job, profile, evidence):
        batch = super().assess(job, profile, evidence)
        if self.skips > 0:
            self.skips -= 1
            batch.assessments = batch.assessments[:-1]
        return batch


def test_skipped_requirement_is_asked_again(tmp_path):
    _add_role(tmp_path / "inbox", "devops-architect", resumes=1)
    inbox, analyst = _inbox(tmp_path, _SkippingAnalyst(skips=1))

    role = _refresh_and_wait(inbox)["devops-architect"]

    assert role.status == "up_to_date"
    assert analyst.calls.count("assess") == 2
    report = inbox.store.get_report(role.evaluation_id)
    assert len(report.comparison.ranking) == 1 and not report.errors


def test_incomplete_assessment_fails_role_and_is_not_saved(tmp_path):
    _add_role(tmp_path / "inbox", "devops-architect", resumes=2)
    inbox, analyst = _inbox(tmp_path, _SkippingAnalyst(skips=99))

    role = _refresh_and_wait(inbox)["devops-architect"]

    assert role.status == "failed"
    assert "did not judge 1 of 6 requirements (R6)" in role.error and "Not saved" in role.error
    assert not (tmp_path / "reports" / "devops-architect").exists()

    analyst.skips = 0  # the model behaves on the next try
    retried = _refresh_and_wait(inbox)["devops-architect"]
    assert retried.status == "up_to_date"


def test_prompt_change_reevaluates_saved_reports(tmp_path, monkeypatch):
    from talent_agent.services import inbox as inbox_module

    _add_role(tmp_path / "inbox", "devops-architect", resumes=1)
    _refresh_and_wait(_inbox(tmp_path)[0])
    monkeypatch.setattr(inbox_module, "PROMPT_VERSION", "next")

    inbox, analyst = _inbox(tmp_path)
    _refresh_and_wait(inbox)

    assert "extract_job" in analyst.calls


def test_job_prompt_keeps_one_requirement_per_listed_item():
    from talent_agent.llm import prompts

    assert "One requirement per item the posting lists" in prompts.JOB_EXTRACTION_SYSTEM
    assert "atomic" not in prompts.JOB_EXTRACTION_SYSTEM


def _counts(analyst) -> dict[str, int]:
    return {name: analyst.calls.count(name) for name in set(analyst.calls)}


def _first_run(tmp_path, resumes=3):
    role = _add_role(tmp_path / "inbox", "devops-architect", resumes=resumes)
    inbox, analyst = _inbox(tmp_path)
    first = _refresh_and_wait(inbox)["devops-architect"]
    before = inbox.store.get_report(first.evaluation_id)
    analyst.calls.clear()
    return role, inbox, analyst, before


def test_new_resume_is_the_only_one_assessed(tmp_path):
    role, inbox, analyst, before = _first_run(tmp_path)
    new = sorted((DEVOPS / "resumes").iterdir())[7]  # the principal architect
    shutil.copy(new, role / "resumes" / new.name)

    after_status = _refresh_and_wait(inbox)["devops-architect"]

    calls = _counts(analyst)
    assert "extract_job" not in calls  # job description reused
    assert calls["extract_candidate"] == 1 and calls["assess"] == 1  # only the new resume
    assert calls["compare"] == 1  # ranking summary is redone for everyone
    assert "role_questions" not in calls  # the role-level questions are reused
    after = inbox.store.get_report(after_status.evaluation_id)
    assert len(after.comparison.ranking) == 4
    assert sorted(a.rank for a in after.comparison.ranking) == [1, 2, 3, 4]
    old = {a.filename: a for a in before.comparison.ranking}
    for a in after.comparison.ranking:
        if a.filename in old:  # unchanged candidates keep exactly the same judgement and score
            assert a.score == old[a.filename].score and a.assessments == old[a.filename].assessments
    shortlist = {a.candidate_id for a in after.comparison.ranking[:1]}
    assert {k.candidate_id for k in after.interview_kits} == {None, *shortlist}
    assert set(after.comparison.matrix["R1"]) == {a.candidate_id for a in after.comparison.ranking}


def test_edited_resume_is_assessed_again(tmp_path):
    role, inbox, analyst, _ = _first_run(tmp_path)
    edited = sorted((role / "resumes").iterdir())[0]
    edited.write_text(edited.read_text() + "\nAlso: Kubernetes and Terraform on AWS.\n")

    _refresh_and_wait(inbox)

    assert _counts(analyst)["assess"] == 1


def test_removed_resume_needs_no_assessment(tmp_path):
    role, inbox, analyst, _ = _first_run(tmp_path)
    removed = sorted((role / "resumes").iterdir())[0]
    removed.unlink()

    status = _refresh_and_wait(inbox)["devops-architect"]

    assert "assess" not in analyst.calls and analyst.calls.count("compare") == 1
    report = inbox.store.get_report(status.evaluation_id)
    assert removed.name not in {a.filename for a in report.comparison.ranking}
    assert len(report.comparison.ranking) == 2


def test_changed_job_description_evaluates_everyone_again(tmp_path):
    role, inbox, analyst, _ = _first_run(tmp_path)
    (role / "job.md").write_text((role / "job.md").read_text() + "\n- Experience with Ansible.\n")

    _refresh_and_wait(inbox)

    calls = _counts(analyst)
    assert calls["extract_job"] == 1 and calls["assess"] == 3


def test_new_resume_reused_across_restart(tmp_path):
    role, first_inbox, _, _ = _first_run(tmp_path)
    new = sorted((DEVOPS / "resumes").iterdir())[5]
    shutil.copy(new, role / "resumes" / new.name)

    inbox, analyst = _inbox(tmp_path)  # a fresh start with an empty memory store
    status = _refresh_and_wait(inbox)["devops-architect"]

    assert _counts(analyst).get("assess") == 1 and "extract_job" not in analyst.calls
    assert len(inbox.store.get_report(status.evaluation_id).comparison.ranking) == 4
