from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from talent_agent.services import container as container_module


@pytest.fixture
def client(settings, fake_analyst, monkeypatch):
    c = container_module.build_container(settings, analyst=fake_analyst)
    monkeypatch.setattr(container_module, "_container", c)
    from talent_agent.api.main import app

    with TestClient(app) as tc:
        yield tc, c


def test_health(client):
    tc, _ = client
    assert tc.get("/health").json()["status"] == "ok"


def test_text_evaluation_roundtrip(client, sample_job_text, sample_resume_paths):
    tc, _ = client
    body = {
        "job_description": sample_job_text,
        "resumes": [{"name": p.stem, "text": p.read_text(encoding="utf-8")} for p in sample_resume_paths],
        "wait": True,
    }
    report = tc.post("/api/v1/evaluations/text", json=body).json()
    eid = report["evaluation_id"]
    assert report["comparison"]["ranking"][0]["candidate_name"] == "Priya Raman"

    detail = tc.get(f"/api/v1/evaluations/{eid}").json()
    assert detail["summary"]["status"] == "completed"
    assert tc.get(f"/api/v1/evaluations/{eid}/report.md").text.startswith("# Candidate evaluation")

    hits = tc.post("/api/v1/search", json={"query": "Kafka", "k": 3}).json()
    assert hits and len(tc.get("/api/v1/candidates").json()) == 4


def test_multipart_background_evaluation(client, sample_job_text, sample_resume_paths):
    tc, _ = client
    files = [("files", (p.name, p.read_bytes(), "text/plain")) for p in sample_resume_paths[:2]]
    accepted = tc.post("/api/v1/evaluations", data={"job_description": sample_job_text}, files=files).json()
    # TestClient runs background tasks before returning
    detail = tc.get(accepted["status_url"]).json()
    assert detail["summary"]["status"] == "completed"
    assert len(detail["report"]["comparison"]["ranking"]) == 2


def test_validation_errors(client, sample_job_text):
    tc, _ = client
    r = tc.post(
        "/api/v1/evaluations",
        data={"job_description": sample_job_text},
        files=[("files", ("cv.exe", b"MZ", "application/octet-stream"))],
    )
    assert r.status_code == 422
    assert tc.get("/api/v1/evaluations/not-a-uuid").status_code == 404


def test_auth_token_enforced(client, monkeypatch):
    tc, c = client
    from pydantic import SecretStr

    monkeypatch.setattr(c.settings, "auth_token", SecretStr("s3cret"))
    assert tc.get("/api/v1/evaluations").status_code == 401
    assert tc.get("/api/v1/evaluations", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert tc.get("/health").status_code == 200


def test_api_without_llm_returns_503_with_guidance(
    settings, monkeypatch, sample_job_text, sample_resume_paths
):
    from talent_agent.llm.analyst import UnavailableAnalyst

    c = container_module.build_container(settings, analyst=UnavailableAnalyst())
    monkeypatch.setattr(container_module, "_container", c)
    from talent_agent.api.main import app

    with TestClient(app) as tc:
        assert tc.get("/health").json()["llm_mode"] == "host"
        body = {
            "job_description": sample_job_text,
            "resumes": [{"name": "p", "text": sample_resume_paths[0].read_text(encoding="utf-8")}],
        }
        r = tc.post("/api/v1/evaluations/text", json=body)
        assert r.status_code == 503 and "Copilot" in r.json()["detail"]
        assert tc.get("/api/v1/evaluations").json() == []  # nothing half-created
