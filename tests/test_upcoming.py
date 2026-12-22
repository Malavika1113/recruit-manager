"""Upcoming roles: saved with a planned start date, never evaluated, activated by hand."""

from __future__ import annotations

import json
import shutil
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from test_inbox import DEVOPS, _add_role, _inbox, _refresh_and_wait

from talent_agent.services import container as container_module
from talent_agent.services.upcoming import PLAN_FILE, UPCOMING_DIR, UpcomingRoles

JD = (DEVOPS / "job.md").read_text()
TODAY = date(2027, 1, 10)


def _upcoming(tmp_path):
    inbox, analyst = _inbox(tmp_path)
    return UpcomingRoles(inbox), inbox, analyst


def test_create_saves_job_and_plan_inside_the_inbox(tmp_path):
    upcoming, _, _ = _upcoming(tmp_path)

    role = upcoming.create("data-engineer", JD, date(2027, 3, 1), "Budget approved", "hr-user")

    folder = tmp_path / "inbox" / UPCOMING_DIR / "data-engineer"
    assert (folder / "job.md").read_text().strip() == JD.strip()
    assert (folder / "resumes").is_dir()
    plan = json.loads((folder / PLAN_FILE).read_text())
    assert plan["planned_start"] == "2027-03-01" and plan["note"] == "Budget approved"
    assert plan["created_by"] == "hr-user" and plan["created_at"]
    assert role.role == "data-engineer" and role.has_job and role.resume_count == 0
    assert role.title == "DevOps Architect"  # first line of the job description


def test_upcoming_roles_are_never_scanned_or_evaluated(tmp_path):
    upcoming, inbox, analyst = _upcoming(tmp_path)
    upcoming.create("data-engineer", JD, date(2027, 3, 1))
    shutil.copy(
        sorted((DEVOPS / "resumes").iterdir())[0],
        tmp_path / "inbox" / UPCOMING_DIR / "data-engineer" / "resumes",
    )

    assert _refresh_and_wait(inbox) == {}
    assert analyst.calls == []
    assert upcoming.get("data-engineer").resume_count == 1


def test_listed_soonest_first_with_due_dates(tmp_path):
    upcoming, _, _ = _upcoming(tmp_path)
    upcoming.create("later", JD, TODAY + timedelta(days=40))
    upcoming.create("due-today", JD, TODAY)
    upcoming.create("overdue", JD, TODAY - timedelta(days=3))
    upcoming.create("no-date", JD, None)

    roles = upcoming.list_all(today=TODAY)

    assert [r.role for r in roles] == ["overdue", "due-today", "later", "no-date"]
    assert [r.due for r in roles] == [True, True, False, False]


def test_folder_added_by_hand_is_listed_without_a_date(tmp_path):
    upcoming, _, _ = _upcoming(tmp_path)
    folder = tmp_path / "inbox" / UPCOMING_DIR / "qa-lead"
    folder.mkdir(parents=True)

    role = upcoming.get("qa-lead")

    assert role.planned_start is None and not role.due and not role.has_job
    with pytest.raises(ValueError, match="job description"):
        upcoming.activate("qa-lead")  # nothing to evaluate against yet
    assert folder.is_dir()


@pytest.mark.parametrize("name", ["../outside", "_hidden", ".git", "a/b", "", " ", "x" * 101])
def test_unsafe_or_reserved_names_are_refused(tmp_path, name):
    upcoming, _, _ = _upcoming(tmp_path)

    with pytest.raises(ValueError):
        upcoming.create(name, JD, None)
    assert not (tmp_path / "outside").exists()
    assert upcoming.list_all() == []


def test_short_job_description_is_refused(tmp_path):
    upcoming, _, _ = _upcoming(tmp_path)
    with pytest.raises(ValueError, match="50"):
        upcoming.create("data-engineer", "Too short", None)


def test_name_already_used_by_an_open_or_upcoming_role_is_refused(tmp_path):
    upcoming, _, _ = _upcoming(tmp_path)
    _add_role(tmp_path / "inbox", "devops-architect", resumes=1)
    upcoming.create("data-engineer", JD, None)

    for name in ("devops-architect", "data-engineer"):
        with pytest.raises(FileExistsError):
            upcoming.create(name, JD, None)


def test_update_plan_changes_date_and_note(tmp_path):
    upcoming, _, _ = _upcoming(tmp_path)
    upcoming.create("data-engineer", JD, date(2027, 3, 1), "first")

    role = upcoming.update_plan("data-engineer", date(2027, 4, 15), "moved to Q2")
    assert role.planned_start == date(2027, 4, 15) and role.note == "moved to Q2"
    assert upcoming.update_plan("data-engineer", None).planned_start is None
    assert upcoming.get("data-engineer").note == "moved to Q2"  # note kept when not given
    with pytest.raises(KeyError):
        upcoming.update_plan("missing", None)


def test_activate_moves_role_to_open_roles_and_evaluates_its_resumes(tmp_path):
    upcoming, inbox, analyst = _upcoming(tmp_path)
    upcoming.create("data-engineer", JD, TODAY)
    resumes = tmp_path / "inbox" / UPCOMING_DIR / "data-engineer" / "resumes"
    for f in sorted((DEVOPS / "resumes").iterdir())[:2]:
        shutil.copy(f, resumes / f.name)

    upcoming.activate("data-engineer")
    inbox.wait(timeout=60)

    assert not (tmp_path / "inbox" / UPCOMING_DIR / "data-engineer").exists()
    role = inbox.get_role("data-engineer")
    assert role.status == "up_to_date" and role.resume_count == 2
    assert "extract_job" in analyst.calls
    assert upcoming.list_all() == []


def test_activate_without_resumes_opens_the_role_and_waits_for_resumes(tmp_path):
    upcoming, inbox, analyst = _upcoming(tmp_path)
    upcoming.create("data-engineer", JD, None)

    status = upcoming.activate("data-engineer")

    assert status.status == "no_resumes" and analyst.calls == []
    with pytest.raises(KeyError):
        upcoming.activate("data-engineer")  # no longer upcoming


def test_activate_refuses_when_an_open_role_has_the_same_name(tmp_path):
    upcoming, _, _ = _upcoming(tmp_path)
    upcoming.create("data-engineer", JD, None)
    (tmp_path / "inbox" / "data-engineer").mkdir()  # e.g. created by hand meanwhile

    with pytest.raises(FileExistsError):
        upcoming.activate("data-engineer")
    assert (tmp_path / "inbox" / UPCOMING_DIR / "data-engineer" / "job.md").is_file()


def test_links_inside_the_upcoming_folder_are_ignored(tmp_path):
    upcoming, _, _ = _upcoming(tmp_path)
    outside = tmp_path / "outside-role"
    outside.mkdir()
    (outside / "job.md").write_text(JD)
    (tmp_path / "inbox" / UPCOMING_DIR).mkdir(parents=True)
    (tmp_path / "inbox" / UPCOMING_DIR / "linked").symlink_to(outside)

    assert upcoming.list_all() == []
    assert upcoming.job_text("linked") is None
    with pytest.raises(KeyError):
        upcoming.activate("linked")
    assert (outside / "job.md").is_file()


# ------------------------------------------------------------------------------------ API


@pytest.fixture
def api(settings, fake_analyst, tmp_path, monkeypatch):
    s = settings.model_copy(
        update={"inbox_dir": str(tmp_path / "inbox"), "reports_dir": str(tmp_path / "reports")}
    )
    monkeypatch.setattr(
        container_module, "_container", container_module.build_container(s, analyst=fake_analyst)
    )
    from talent_agent.api.main import app

    return TestClient(app)


def test_upcoming_role_endpoints(api):
    body = {"role": "data-engineer", "job_description": JD, "planned_start": "2027-03-01", "note": "Q1"}
    created = api.post("/api/v1/upcoming-roles", json=body)
    assert created.status_code == 201, created.text
    assert api.post("/api/v1/upcoming-roles", json=body).status_code == 409
    assert api.post("/api/v1/upcoming-roles", json={**body, "role": "../x"}).status_code == 422
    assert (
        api.post("/api/v1/upcoming-roles", json={**body, "role": "x", "job_description": "short"}).status_code
        == 422
    )

    listed = api.get("/api/v1/upcoming-roles").json()
    assert [(r["role"], r["planned_start"]) for r in listed] == [("data-engineer", "2027-03-01")]
    assert api.get("/api/v1/upcoming-roles/data-engineer/job").text.strip() == JD.strip()
    assert api.get("/api/v1/upcoming-roles/missing/job").status_code == 404

    patched = api.patch("/api/v1/upcoming-roles/data-engineer", json={"planned_start": "2027-05-02"})
    assert patched.json()["planned_start"] == "2027-05-02" and patched.json()["note"] == "Q1"

    activated = api.post("/api/v1/upcoming-roles/data-engineer/activate")
    assert activated.status_code == 200 and activated.json()["status"] == "no_resumes"
    assert [r["role"] for r in api.get("/api/v1/roles").json()] == ["data-engineer"]
    assert api.get("/api/v1/upcoming-roles").json() == []
    assert api.post("/api/v1/upcoming-roles/data-engineer/activate").status_code == 404


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/v1/upcoming-roles"),
        ("POST", "/api/v1/upcoming-roles"),
        ("GET", "/api/v1/upcoming-roles/x/job"),
        ("PATCH", "/api/v1/upcoming-roles/x"),
        ("POST", "/api/v1/upcoming-roles/x/activate"),
    ],
)
def test_upcoming_endpoints_require_token(method, path, settings, fake_analyst, tmp_path, monkeypatch):
    s = settings.model_copy(
        update={
            "auth_token": SecretStr("s3cret"),
            "inbox_dir": str(tmp_path / "inbox"),
            "reports_dir": str(tmp_path),
        }
    )
    monkeypatch.setattr(container_module, "_container", container_module.build_container(s, fake_analyst))
    from talent_agent.api.main import app

    assert TestClient(app).request(method, path, json={}).status_code == 401
