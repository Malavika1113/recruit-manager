"""Web UI smoke test: render the app in memory (no server, no browser) against a fake API."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import talent_agent.ui.common as common
import talent_agent.ui.login as login
import talent_agent.ui.modules.overview as overview
import talent_agent.ui.modules.screening as screening
import talent_agent.ui.modules.upcoming as upcoming
from talent_agent.graph import WorkflowConfig
from talent_agent.services.evaluation import EvaluationService

APP = Path(__file__).resolve().parents[1] / "src" / "talent_agent" / "ui" / "streamlit_app.py"
ABOUT = "views/about.py"
CLOSED = "views/closed_roles.py"
OPEN = "views/open_roles.py"
UPCOMING = "views/upcoming_roles.py"
TEST_HASH = login.hash_password("test-password-123", iterations=1000)


@pytest.fixture(autouse=True)
def test_login(monkeypatch):
    """A known test login instead of the one in .env, and no delay after a wrong password."""
    monkeypatch.setattr(login, "_credentials", lambda: ("hr-user", TEST_HASH))
    monkeypatch.setattr(login, "FAIL_DELAY_SECONDS", 0)


def logged_in_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state[login.STATE_KEY] = "hr-user"
    return at


def open_roles_app() -> AppTest:
    """Logged in, on the Open roles page (the app itself opens on the Overview)."""
    at = logged_in_app().run()
    return at.switch_page(OPEN).run()


@pytest.fixture
def fake_api(store, fake_analyst, sample_resume_paths, sample_job_text, monkeypatch):
    svc = EvaluationService(store, fake_analyst, WorkflowConfig(interview_top_n=1))
    report = svc.run(sample_job_text, svc.resumes_from_paths(sample_resume_paths))
    eid = report.evaluation_id
    summary = {
        "evaluation_id": eid,
        "status": "completed",
        "job_title": report.job.title,
        "candidate_count": 4,
        "top_candidate": "Priya Raman",
        "created_at": "2026-12-21T10:00:00Z",
    }
    role = {
        "role": "backend",
        "title": report.job.title,
        "status": "up_to_date",
        "resume_count": 4,
        "evaluation_id": eid,
        "stale": False,
        "error": None,
        "updated_at": "2026-12-21T10:00:00Z",
    }
    routes = {
        ("GET", "/health"): {"status": "ok", "llm_mode": "claude_code"},
        ("POST", "/api/v1/session/heartbeat"): {"ok": True},
        ("POST", "/api/v1/session/stop"): {"ok": True},
        ("GET", "/api/v1/roles"): [role],
        ("POST", "/api/v1/roles/refresh"): [role],
        ("GET", "/api/v1/roles/backend/job"): sample_job_text,
        ("GET", "/api/v1/upcoming-roles"): [],
        ("GET", "/api/v1/closed-roles"): [],
        ("GET", "/api/v1/evaluations"): [summary],
        ("GET", f"/api/v1/evaluations/{eid}"): {"summary": summary, "report": report.model_dump(mode="json")},
        ("GET", f"/api/v1/evaluations/{eid}/report.md"): "# report",
    }
    calls: list[tuple[str, str]] = []

    def fake(method: str, path: str, **kwargs) -> httpx.Response:
        calls.append((method, path))
        body = routes[(method, path)]
        request = httpx.Request(method, f"http://test{path}")
        if isinstance(body, str):
            return httpx.Response(200, text=body, request=request)
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(common, "api", fake)
    monkeypatch.setattr(screening, "api", fake)
    monkeypatch.setattr(upcoming, "api", fake)
    monkeypatch.setattr(overview, "api", fake)
    return report, calls


def test_app_opens_on_hiring_operations_with_roles(fake_api):
    report, calls = fake_api
    at = open_roles_app()

    assert not at.exception
    assert [t.value for t in at.title] == ["Open roles"]
    assert [t.label for t in at.tabs][:5] == [
        "Roles",
        "Upload & evaluate",
        "Reports",
        "Forwarded",
        "Semantic search",
    ]
    texts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    assert not any("Each role is a folder" in x for x in texts)  # description removed
    assert at.button(key="ta-refresh").help  # the hint moved to the Refresh button
    assert ("GET", "/health") not in calls  # status and Stop live on the About page
    headers = [h.value for h in at.header]
    assert any(report.job.title.replace(" ", "") in h.replace("\\", "").replace(" ", "") for h in headers)
    assert at.selectbox(key="ta-role").value == "backend"


def test_refresh_button_calls_the_api(fake_api):
    _, calls = fake_api
    at = open_roles_app()
    at.button(key="ta-refresh").click().run()

    assert not at.exception
    assert ("POST", "/api/v1/roles/refresh") in calls


def test_about_page_shows_status_privacy_notice_and_stop(fake_api):
    _, calls = fake_api
    at = open_roles_app()
    assert ("POST", "/api/v1/session/heartbeat") in calls
    at.switch_page(ABOUT).run()

    assert not at.exception
    assert [t.value for t in at.title] == ["About"]
    assert any("API connected" in s.value for s in at.success)
    assert any("not private" in w.value for w in at.warning)
    calls.clear()
    at.button(key="talentenza-stop").click().run()

    assert not at.exception
    assert ("POST", "/api/v1/session/stop") in calls
    assert ("POST", "/api/v1/session/heartbeat") in calls  # the heartbeat runs on every page


# ------------------------------------------------------------------------------------- login


def _log_in(at: AppTest, username: str, password: str) -> AppTest:
    at.text_input(key="login-username").input(username)
    at.text_input(key="login-password").input(password)
    next(b for b in at.button if b.label == "Log in").click()
    return at.run()


def test_nothing_is_shown_before_login(fake_api):
    _, calls = fake_api
    at = AppTest.from_file(str(APP), default_timeout=30).run()

    assert not at.exception
    assert [t.value for t in at.title] == ["Talentenza"]
    assert not at.tabs  # no roles, reports or search
    assert not any(
        path.startswith("/api/v1/roles") or path.startswith("/api/v1/evaluations") for _, path in calls
    )


def test_wrong_password_is_rejected(fake_api):
    at = _log_in(AppTest.from_file(str(APP), default_timeout=30).run(), "hr-user", "wrong-password")

    assert not at.exception
    assert any("Incorrect username or password" in e.value for e in at.error)
    assert not at.tabs
    assert login.STATE_KEY not in at.session_state


def test_wrong_username_is_rejected(fake_api):
    at = _log_in(AppTest.from_file(str(APP), default_timeout=30).run(), "admin", "test-password-123")

    assert any("Incorrect username or password" in e.value for e in at.error)
    assert not at.tabs


def test_correct_login_opens_the_app_and_log_out_locks_it(fake_api):
    at = _log_in(AppTest.from_file(str(APP), default_timeout=30).run(), "hr-user", "test-password-123")

    assert not at.exception
    assert [t.value for t in at.title] == ["Hiring Operations"]  # the landing page
    at.switch_page(OPEN).run()
    assert [t.label for t in at.tabs][:1] == ["Roles"]
    at.switch_page(ABOUT).run()
    at.button(key="talentenza-logout").click().run()

    assert not at.exception
    assert [t.value for t in at.title] == ["Talentenza"]
    assert not at.tabs


def test_page_stays_locked_when_no_login_is_set_up(fake_api, monkeypatch):
    monkeypatch.setattr(login, "_credentials", lambda: ("", ""))
    at = AppTest.from_file(str(APP), default_timeout=30).run()

    assert any("Login is not set up" in e.value for e in at.error)
    assert not at.text_input  # no form to try
    assert not login.check("", "")


def test_password_hash_round_trip():
    stored = login.hash_password("example-password-1", iterations=1000)

    assert "example-password-1" not in stored
    assert "$" not in stored  # safe in .env for Docker Compose
    assert login.verify_password("example-password-1", stored)
    assert not login.verify_password("example-password-1X", stored)
    assert not login.verify_password("example-password-1", "not-a-hash")
    assert login.hash_password("same", iterations=1000) != login.hash_password(
        "same", iterations=1000
    )  # salted


# ------------------------------------------------------------------------------- duplicates


def test_report_shows_levels_job_understanding_and_unsupported_quotes(fake_api, monkeypatch):
    from talent_agent.domain.schemas import ExperienceType

    report, _ = fake_api
    changed = report.model_copy(deep=True)
    req = changed.job.requirements[0]
    req.experience_type, req.subject = ExperienceType.operational, "Python"
    req.excluded_activities = ["reported licence costs"]
    judged = next(a for a in changed.comparison.ranking[0].assessments if a.evidence)
    judged.level, judged.involvement, judged.flag = 2, "costs only", "Lowered from level 5 to 2."
    judged.evidence[0].supports, judged.evidence[0].support_note = False, "shows costs"
    original = screening.api

    def api(method: str, path: str, **kwargs) -> httpx.Response:
        response = original(method, path, **kwargs)
        if path == f"/api/v1/evaluations/{report.evaluation_id}":
            body = response.json() | {"report": changed.model_dump(mode="json")}
            return httpx.Response(200, json=body, request=response.request)
        return response

    monkeypatch.setattr(screening, "api", api)
    at = open_roles_app()

    assert not at.exception
    text = "\n".join(m.value for m in at.markdown)
    assert "2/5: near it, but not the required work" in text and "costs only" in text
    assert "does not support: shows costs" in text
    assert any("Lowered from level 5" in w.value for w in at.warning)
    assert any("How the job was understood" in e.label for e in at.expander)
    tables = [d.value for d in at.dataframe]
    assert any("Does not count, e.g." in t.columns for t in tables)


def test_report_flags_possible_duplicates(fake_api, monkeypatch):
    from talent_agent.domain.schemas import DuplicateMatch

    report, _ = fake_api
    flagged = report.model_copy(deep=True)
    a, b = flagged.comparison.ranking[:2]
    a.possible_duplicates = [
        DuplicateMatch(
            **b.model_dump(include={"candidate_id", "candidate_name", "filename"}), reasons=["email"]
        )
    ]
    b.possible_duplicates = [
        DuplicateMatch(
            **a.model_dump(include={"candidate_id", "candidate_name", "filename"}), reasons=["email"]
        )
    ]
    original = screening.api

    def api(method: str, path: str, **kwargs) -> httpx.Response:
        response = original(method, path, **kwargs)
        if path == f"/api/v1/evaluations/{report.evaluation_id}":
            body = response.json() | {"report": flagged.model_dump(mode="json")}
            return httpx.Response(200, json=body, request=response.request)
        return response

    monkeypatch.setattr(screening, "api", api)
    at = open_roles_app()

    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("Possible duplicates" in w and "same email" in w for w in warnings)
    # The report is shown on both the Roles and the Reports tab: per view, one summary and one note per candidate
    assert sum("Possible duplicates" in w for w in warnings) == 2
    assert sum("Possible duplicate of" in w for w in warnings) == 4


# ---------------------------------------------------------------------------- forward for review


def test_forward_for_review_creates_a_pack_and_lists_it(fake_api, monkeypatch):
    report, _ = fake_api
    top = report.comparison.ranking[0]
    record = {
        "id": "a" * 32,
        "evaluation_id": report.evaluation_id,
        "candidate_id": top.candidate_id,
        "candidate_name": top.candidate_name,
        "filename": top.filename,
        "job_title": report.job.title,
        "reviewer": "Priya Shah",
        "reason": "Worth a call",
        "include_contacts": False,
        "forwarded_by": "hr-user",
        "created_at": "2026-12-22T10:00:00Z",
        "status": "not_sent",
    }
    sent, stored = [], []
    original = screening.api

    def api(method: str, path: str, **kwargs) -> httpx.Response:
        request = httpx.Request(method, f"http://test{path}")
        if path == "/api/v1/forwards":
            return httpx.Response(200, json=stored, request=request)
        if path.endswith("/forward"):
            sent.append((path, kwargs["json"]))
            stored.append(record)
            return httpx.Response(200, json=record, request=request)
        if path.endswith("/pack.pdf"):
            return httpx.Response(200, content=b"%PDF-1.4 test", request=request)
        return original(method, path, **kwargs)

    monkeypatch.setattr(screening, "api", api)
    at = open_roles_app()
    assert any("Nothing forwarded yet" in i.value for i in at.info)
    form = f"roles-fwd-{top.candidate_id}"

    next(b for b in at.button if b.label == "Create review pack (PDF)").click()  # empty "For" field
    at.run()
    assert any("Please enter who the review pack is for" in e.value for e in at.error) and not sent

    at.text_input(key=f"{form}-reviewer").input("Priya Shah")
    at.text_area(key=f"{form}-reason").input("Worth a call")
    next(b for b in at.button if b.label == "Create review pack (PDF)").click()
    at.run()

    assert not at.exception
    path, body = sent[0]
    assert path == f"/api/v1/evaluations/{report.evaluation_id}/candidates/{top.candidate_id}/forward"
    assert body == {
        "reviewer": "Priya Shah",
        "reason": "Worth a call",
        "include_contacts": False,
        "forwarded_by": "hr-user",
    }
    assert any("Review pack for **Priya Shah** is ready" in s.value for s in at.success)
    assert any("Test version: nothing is sent" in c.value for c in at.caption)
    assert any("Forwarded to **Priya Shah**" in c.value for c in at.caption)  # badge on the candidate
    assert at.selectbox(key="ta-forward-pick").value == "a" * 32  # listed on the Forwarded tab


# ------------------------------------------------------------------------------- close & reopen


def test_close_role_form_closed_roles_list_and_reopen(fake_api, monkeypatch):
    report, _ = fake_api
    hired = report.comparison.ranking[0]
    closed_role = {
        "archive_id": "backend-20260601-100000",
        "role": "backend",
        "title": report.job.title,
        "reason": "filled",
        "hired_candidate_id": hired.candidate_id,
        "hired_candidate_name": hired.candidate_name,
        "note": "Offer accepted",
        "closed_by": "hr-user",
        "closed_at": "2026-06-01T10:00:00Z",
        "keep_until": "2026-12-01T10:00:00Z",
        "resume_count": 4,
        "evaluation_id": report.evaluation_id,
        "past_retention": True,
    }
    sent = []
    original = screening.api

    def api(method: str, path: str, **kwargs) -> httpx.Response:
        request = httpx.Request(method, f"http://test{path}")
        if path == "/api/v1/closed-roles":
            return httpx.Response(200, json=[closed_role], request=request)
        if path.endswith("/close") or path.endswith("/reopen"):
            sent.append((path, kwargs.get("json")))
            return httpx.Response(200, json=closed_role, request=request)
        return original(method, path, **kwargs)

    monkeypatch.setattr(screening, "api", api)
    at = open_roles_app()

    assert not at.exception
    assert not any("past their retention period" in w.value for w in at.warning)  # on Closed roles now
    at.selectbox(key="ta-close-backend-reason").select("filled")
    at.selectbox(key="ta-close-backend-hired").select(hired.candidate_id)
    at.text_area(key="ta-close-backend-note").input("Offer accepted")
    next(b for b in at.button if b.label == "Close role").click()
    at.run()

    assert not at.exception
    assert sent[0] == (
        "/api/v1/roles/backend/close",
        {
            "reason": "filled",
            "hired_candidate_id": hired.candidate_id,
            "note": "Offer accepted",
            "closed_by": "hr-user",
        },
    )
    assert any("was closed and archived" in s.value for s in at.success)

    at.switch_page(CLOSED).run()
    assert not at.exception
    assert [t.value for t in at.title] == ["Closed roles"]
    assert not at.tabs  # only the closed roles, not the screening tabs
    assert any("past their retention period" in w.value for w in at.warning)  # 6-month reminder
    assert any("Offer accepted" in c.value for c in at.caption)
    at.toggle(key="ta-closed-show").set_value(True).run()  # read-only report of the closed role
    assert not at.exception
    assert at.header  # the report is shown
    assert not any(b.label == "Create review pack (PDF)" for b in at.button)  # read-only
    at.button(key="ta-reopen").click().run()
    assert sent[-1][0] == "/api/v1/closed-roles/backend-20260601-100000/reopen"
    assert any("was reopened" in s.value for s in at.success)


def test_closed_roles_page_when_nothing_is_closed(fake_api, monkeypatch):
    original = screening.api

    def api(method: str, path: str, **kwargs) -> httpx.Response:
        if path == "/api/v1/closed-roles":
            return httpx.Response(200, json=[], request=httpx.Request(method, f"http://test{path}"))
        return original(method, path, **kwargs)

    monkeypatch.setattr(screening, "api", api)
    at = open_roles_app()
    at.switch_page(CLOSED).run()

    assert not at.exception
    assert any("No closed roles" in i.value for i in at.info)


# ------------------------------------------------------------------------------- upcoming roles


def _upcoming_role(**changes) -> dict:
    role = {
        "role": "data-engineer",
        "title": "Data Engineer",
        "planned_start": (date.today() + timedelta(days=12)).isoformat(),
        "note": "Budget approved",
        "created_by": "hr-user",
        "created_at": "2026-12-20T09:00:00Z",
        "has_job": True,
        "resume_count": 0,
        "due": False,
    }
    return {**role, **changes}


def _upcoming_api(monkeypatch, roles: list[dict]):
    sent = []
    original = upcoming.api

    def api(method: str, path: str, **kwargs) -> httpx.Response:
        request = httpx.Request(method, f"http://test{path}")
        if path.startswith("/api/v1/upcoming-roles"):
            sent.append((method, path, kwargs.get("json")))
            if method == "GET" and path.endswith("/job"):
                return httpx.Response(200, text="# Data Engineer\nBuild pipelines.", request=request)
            if method == "GET":
                return httpx.Response(200, json=roles, request=request)
            if method == "POST" and path == "/api/v1/upcoming-roles":
                return httpx.Response(201, json=_upcoming_role(**kwargs["json"]), request=request)
            return httpx.Response(200, json=roles[0] if roles else {}, request=request)
        return original(method, path, **kwargs)

    monkeypatch.setattr(upcoming, "api", api)
    monkeypatch.setattr(screening, "api", api)
    return sent


def test_upcoming_roles_page_lists_roles_with_a_calendar_date(fake_api, monkeypatch):
    _upcoming_api(monkeypatch, [_upcoming_role()])
    at = open_roles_app()
    at.switch_page(UPCOMING).run()

    assert not at.exception
    assert [t.value for t in at.title] == ["Upcoming roles"]
    assert not at.warning  # nothing due yet
    assert at.date_input(key="ta-up-date-data-engineer").value == date.today() + timedelta(days=12)
    assert not at.button(key="ta-up-activate").disabled
    texts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    assert any("_upcoming/data-engineer/resumes/" in t for t in texts)


def test_add_upcoming_role_sends_date_and_job_description(fake_api, monkeypatch):
    sent = _upcoming_api(monkeypatch, [])
    at = open_roles_app()
    at.switch_page(UPCOMING).run()
    assert any("No upcoming roles yet" in i.value for i in at.info)

    planned = date.today() + timedelta(days=45)
    at.text_input(key="ta-up-name").input("data-engineer")
    at.date_input(key="ta-up-new-date").set_value(planned)
    at.text_area(key="ta-up-jd").input("# Data Engineer\n" + "Build and run data pipelines. " * 4)
    at.text_input(key="ta-up-note").input("Q2 hire")
    next(b for b in at.button if b.label == "Save upcoming role").click()
    at.run()

    assert not at.exception
    method, path, body = next(x for x in sent if x[0] == "POST")
    assert path == "/api/v1/upcoming-roles"
    assert body["role"] == "data-engineer" and body["planned_start"] == planned.isoformat()
    assert body["note"] == "Q2 hire" and body["created_by"] == "hr-user"
    assert body["job_description"].startswith("# Data Engineer")
    assert any("saved as an upcoming role" in s.value for s in at.success)


def test_due_role_is_flagged_and_can_be_activated(fake_api, monkeypatch):
    due = _upcoming_role(planned_start=date.today().isoformat(), due=True, resume_count=2)
    sent = _upcoming_api(monkeypatch, [due])
    at = open_roles_app()

    assert any("reached their planned start date" in i.value for i in at.info)  # reminder on Open roles
    at.switch_page(UPCOMING).run()
    assert any("reached their planned start date" in w.value for w in at.warning)
    assert any("starts their evaluation" in c.value for c in at.caption)  # AI use is made clear

    at.button(key="ta-up-activate").click().run()

    assert not at.exception
    assert ("POST", "/api/v1/upcoming-roles/data-engineer/activate", None) in sent
    assert any("is now an open role" in s.value for s in at.success)


def test_change_planned_date(fake_api, monkeypatch):
    sent = _upcoming_api(monkeypatch, [_upcoming_role()])
    at = open_roles_app()
    at.switch_page(UPCOMING).run()

    new_date = date.today() + timedelta(days=60)
    at.date_input(key="ta-up-date-data-engineer").set_value(new_date)
    next(b for b in at.button if b.label == "Save date and note").click()
    at.run()

    assert not at.exception
    assert (
        "PATCH",
        "/api/v1/upcoming-roles/data-engineer",
        {"planned_start": new_date.isoformat(), "note": "Budget approved"},
    ) in sent


def test_role_without_job_description_cannot_be_activated(fake_api, monkeypatch):
    _upcoming_api(monkeypatch, [_upcoming_role(has_job=False, planned_start=None)])
    at = open_roles_app()
    at.switch_page(UPCOMING).run()

    assert not at.exception
    assert at.button(key="ta-up-activate").disabled


def test_starts_label():
    today = date(2027, 1, 10)
    assert upcoming.starts_label(None, today) == "No date yet"
    assert upcoming.starts_label("2027-01-20", today) == "In 10 days"
    assert upcoming.starts_label("2027-01-11", today) == "Tomorrow"
    assert "Today" in upcoming.starts_label("2027-01-10", today)
    assert "3 days ago" in upcoming.starts_label("2027-01-07", today)
    assert "1 day ago" in upcoming.starts_label("2027-01-09", today)


# ------------------------------------------------------------------------------- landing page


def test_app_opens_on_the_hiring_operations_overview(fake_api):
    report, _ = fake_api
    at = logged_in_app().run()

    assert not at.exception
    assert [t.value for t in at.title] == ["Hiring Operations"]
    assert not at.tabs  # a summary, not the screening tabs
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {"Open roles": "1", "Upcoming roles": "0", "Closed roles": "0"}
    assert any("4 resumes" in c.value for c in at.caption)
    assert any("Nothing needs your attention" in c.value for c in at.caption)
    assert [h.value for h in at.subheader] == ["Needs your attention", "How it works"]


def test_overview_counts_and_attention_items(fake_api, monkeypatch):
    report, _ = fake_api
    data = {
        "/api/v1/roles": [
            {"role": "a", "title": "Backend", "status": "evaluating", "resume_count": 3},
            {"role": "b", "title": "Designer", "status": "no_resumes", "resume_count": 0},
        ],
        "/api/v1/upcoming-roles": [
            {"role": "c", "title": "Data Engineer", "planned_start": "2027-01-18", "due": False},
            {"role": "d", "title": "QA Lead", "planned_start": "2026-12-01", "due": True},
        ],
        "/api/v1/closed-roles": [{"title": "DevOps Architect", "past_retention": True}],
    }

    def api(method: str, path: str, **kwargs) -> httpx.Response:
        return httpx.Response(200, json=data[path], request=httpx.Request(method, f"http://test{path}"))

    monkeypatch.setattr(overview, "api", api)
    at = logged_in_app().run()

    assert not at.exception
    assert {m.label: m.value for m in at.metric} == {
        "Open roles": "2",
        "Upcoming roles": "2",
        "Closed roles": "1",
    }
    captions = [c.value for c in at.caption]
    assert any("1 being evaluated" in c for c in captions)
    assert any("1 due to start" in c for c in captions)
    assert any("1 past retention" in c for c in captions)
    items = [m.value for m in at.markdown]
    assert any("QA Lead" in m and "planned start date" in m for m in items)
    assert any("Designer" in m and "no resumes" in m for m in items)
    assert any("DevOps Architect" in m and "retention" in m for m in items)
    assert not any("Data Engineer" in m and "planned start date" in m for m in items)  # not due yet


def test_overview_still_shows_when_the_api_is_down(fake_api, monkeypatch):
    def api(method: str, path: str, **kwargs) -> httpx.Response:
        raise RuntimeError("connection refused")

    monkeypatch.setattr(overview, "api", api)
    at = logged_in_app().run()

    assert not at.exception
    assert any("could not be loaded" in w.value for w in at.warning)
    assert [t.value for t in at.title] == ["Hiring Operations"]
