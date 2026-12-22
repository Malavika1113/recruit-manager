"""Close and reopen roles: files move to an archive (never deleted), with a retention reminder."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from test_inbox import _add_role, _inbox, _refresh_and_wait

from talent_agent.domain.schemas import utcnow
from talent_agent.services import container as container_module
from talent_agent.services.inbox import CLOSED_DIR, CLOSURE_FILE, RoleBusyError


def _evaluated(tmp_path, roles=("devops-architect",)):
    for name in roles:
        _add_role(tmp_path / "inbox", name, resumes=2)
    inbox, analyst = _inbox(tmp_path)
    statuses = _refresh_and_wait(inbox)
    analyst.calls.clear()
    return inbox, analyst, statuses


def _files(folder):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def test_close_moves_role_and_reports_to_the_archive(tmp_path):
    inbox, _, statuses = _evaluated(tmp_path)
    status = statuses["devops-architect"]
    report = inbox.store.get_report(status.evaluation_id)
    hired = report.comparison.ranking[0]
    role_files = _files(tmp_path / "inbox" / "devops-architect")
    report_files = _files(tmp_path / "reports" / "devops-architect")

    closed = inbox.close_role("devops-architect", "filled", hired.candidate_id, "Offer accepted", "hr-user")

    assert not (tmp_path / "inbox" / "devops-architect").exists()
    archive = tmp_path / "inbox" / CLOSED_DIR / closed.archive_id
    report_archive = tmp_path / "reports" / CLOSED_DIR / closed.archive_id
    assert _files(archive) == role_files  # every file kept, nothing deleted
    assert set(report_files) <= set(_files(report_archive))
    saved = json.loads((report_archive / CLOSURE_FILE).read_text())
    assert saved["reason"] == "filled" and saved["hired_candidate_name"] == hired.candidate_name
    assert saved["note"] == "Offer accepted" and saved["closed_by"] == "hr-user"
    assert closed.keep_until - closed.closed_at == timedelta(days=183)  # about 6 months
    assert "devops-architect" not in {r.role for r in inbox.list_roles()}


def test_closed_role_is_not_scanned_or_evaluated_again(tmp_path):
    inbox, analyst, _ = _evaluated(tmp_path, roles=("devops-architect", "backend"))
    inbox.close_role("devops-architect", "cancelled")

    roles = _refresh_and_wait(inbox)

    assert set(roles) == {"backend"} and analyst.calls == []
    assert [c.role for c in inbox.list_closed()] == ["devops-architect"]


def test_reopen_restores_role_without_ai_calls(tmp_path):
    inbox, analyst, statuses = _evaluated(tmp_path)
    before = statuses["devops-architect"]
    closed = inbox.close_role("devops-architect", "on_hold")

    inbox.reopen_role(closed.archive_id)
    inbox.wait(timeout=30)

    role = inbox.get_role("devops-architect")
    assert role.status == "up_to_date" and role.evaluation_id == before.evaluation_id
    assert analyst.calls == []  # saved results reused
    assert inbox.list_closed() == []
    history = list((tmp_path / "reports" / "devops-architect").glob("closure-*-reopened.json"))
    assert len(history) == 1  # a record that it was closed once is kept


def test_closed_report_stays_viewable_after_restart(tmp_path):
    inbox, _, statuses = _evaluated(tmp_path)
    eid = statuses["devops-architect"].evaluation_id
    inbox.close_role("devops-architect", "filled")

    restarted, _ = _inbox(tmp_path)  # empty memory store
    closed = restarted.list_closed()

    assert closed[0].evaluation_id == eid and restarted.store.get_report(eid) is not None


def test_retention_reminder_after_the_keep_until_date(tmp_path):
    inbox, _, _ = _evaluated(tmp_path)
    closed = inbox.close_role("devops-architect", "filled")
    assert inbox.list_closed()[0].past_retention is False
    path = tmp_path / "reports" / CLOSED_DIR / closed.archive_id / CLOSURE_FILE
    data = json.loads(path.read_text())
    data["keep_until"] = (utcnow() - timedelta(days=1)).isoformat()
    path.write_text(json.dumps(data))

    assert inbox.list_closed()[0].past_retention is True


def test_close_is_refused_when_busy_unknown_or_wrong_hire(tmp_path):
    inbox, _, _ = _evaluated(tmp_path)
    with pytest.raises(KeyError):
        inbox.close_role("../reports", "filled")
    with pytest.raises(ValueError):
        inbox.close_role("devops-architect", "filled", hired_candidate_id="not-in-ranking")
    inbox._roles["devops-architect"].status = "evaluating"
    with pytest.raises(RoleBusyError):
        inbox.close_role("devops-architect", "filled")
    assert (tmp_path / "inbox" / "devops-architect").is_dir()  # nothing moved


def test_reopen_is_refused_for_unknown_archive_or_name_clash(tmp_path):
    inbox, _, _ = _evaluated(tmp_path)
    closed = inbox.close_role("devops-architect", "filled")
    with pytest.raises(KeyError):
        inbox.reopen_role("../../inbox")
    _add_role(tmp_path / "inbox", "devops-architect", resumes=1)  # a new role with the same name

    with pytest.raises(FileExistsError):
        inbox.reopen_role(closed.archive_id)
    assert (tmp_path / "inbox" / CLOSED_DIR / closed.archive_id).is_dir()  # archive untouched


# ------------------------------------------------------------------------------------ API


@pytest.fixture
def api(settings, fake_analyst, tmp_path, monkeypatch):
    _add_role(tmp_path / "inbox", "devops-architect", resumes=2)
    s = settings.model_copy(
        update={"inbox_dir": str(tmp_path / "inbox"), "reports_dir": str(tmp_path / "reports")}
    )
    c = container_module.build_container(s, analyst=fake_analyst)
    monkeypatch.setattr(container_module, "_container", c)
    c.inbox.refresh()
    c.inbox.wait(timeout=60)
    from talent_agent.api.main import app

    return TestClient(app)


def test_close_and_reopen_endpoints(api):
    closed = api.post(
        "/api/v1/roles/devops-architect/close", json={"reason": "filled", "note": "Done", "closed_by": "hr"}
    )
    assert closed.status_code == 200, closed.text
    archive_id = closed.json()["archive_id"]
    assert [r["role"] for r in api.get("/api/v1/roles").json()] == []
    assert [c["archive_id"] for c in api.get("/api/v1/closed-roles").json()] == [archive_id]

    assert api.post("/api/v1/roles/devops-architect/close", json={"reason": "filled"}).status_code == 404
    assert api.post(f"/api/v1/closed-roles/{archive_id}/reopen").status_code == 200
    assert [r["role"] for r in api.get("/api/v1/roles").json()] == ["devops-architect"]
    assert api.post(f"/api/v1/closed-roles/{archive_id}/reopen").status_code == 404
    assert api.post("/api/v1/roles/devops-architect/close", json={"reason": "sold"}).status_code == 422


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/v1/closed-roles"),
        ("POST", "/api/v1/roles/x/close"),
        ("POST", "/api/v1/closed-roles/x/reopen"),
    ],
)
def test_close_endpoints_require_token(method, path, settings, fake_analyst, tmp_path, monkeypatch):
    s = settings.model_copy(update={"auth_token": SecretStr("s3cret"), "reports_dir": str(tmp_path)})
    monkeypatch.setattr(container_module, "_container", container_module.build_container(s, fake_analyst))
    from talent_agent.api.main import app

    assert TestClient(app).request(method, path, json={"reason": "filled"}).status_code == 401
