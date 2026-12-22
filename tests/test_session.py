"""Page session tracking used by the Talentenza launcher to stop when the web page is closed."""

from __future__ import annotations

from fastapi.testclient import TestClient

from talent_agent.api import main
from talent_agent.api.session import PageSession


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_state_reports_time_since_last_page_heartbeat():
    clock = Clock()
    session = PageSession(clock)
    assert session.state(busy=False)["page_seen"] is False

    clock.now += 30
    session.heartbeat()
    clock.now += 12

    state = session.state(busy=True)
    assert state["page_seen"] and state["seconds_since_page"] == 12.0
    assert state["seconds_since_start"] == 42.0 and state["busy"] is True
    assert state["stop_requested"] is False
    session.request_stop()
    assert session.state(busy=False)["stop_requested"] is True


def test_session_endpoints_need_the_password(monkeypatch, settings, fake_analyst):
    from pydantic import SecretStr

    from talent_agent.services import container as container_module

    s = settings.model_copy(update={"auth_token": SecretStr("secret")})
    monkeypatch.setattr(container_module, "_container", container_module.build_container(s, fake_analyst))
    monkeypatch.setattr(main, "page_session", PageSession())
    client = TestClient(main.app)
    auth = {"Authorization": "Bearer secret"}

    assert client.post("/api/v1/session/heartbeat").status_code == 401
    assert client.get("/api/v1/session").status_code == 401
    assert client.post("/api/v1/session/heartbeat", headers=auth).status_code == 200
    state = client.get("/api/v1/session", headers=auth).json()
    assert state["page_seen"] is True and state["busy"] is False
    assert client.post("/api/v1/session/stop", headers=auth).status_code == 200
    assert client.get("/api/v1/session", headers=auth).json()["stop_requested"] is True
