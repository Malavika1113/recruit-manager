"""Forward for review (test version): PDF review packs and the forward log. Nothing is ever sent."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pypdf import PdfReader
from test_inbox import _add_role, _inbox, _refresh_and_wait

from talent_agent.domain.schemas import DuplicateMatch
from talent_agent.graph import WorkflowConfig
from talent_agent.services import container as container_module
from talent_agent.services.evaluation import EvaluationService
from talent_agent.services.forwarding import ForwardError, ForwardLog, pdf_text


def _pdf_words(pdf: bytes) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)


@pytest.fixture
def evaluated(store, fake_analyst, sample_resume_paths, sample_job_text):
    svc = EvaluationService(store, fake_analyst, WorkflowConfig(interview_top_n=1))
    report = svc.run(sample_job_text, svc.resumes_from_paths(sample_resume_paths))
    top = report.comparison.ranking[0]
    return report, top, store.get_candidate_text(top.candidate_id)


def test_review_pack_hides_contact_details_by_default(tmp_path, evaluated):
    report, top, resume = evaluated
    log = ForwardLog(tmp_path / "_forwards")

    record = log.create(
        report, top.candidate_id, reviewer="Priya Shah, EM", reason="Worth a call?", resume_text=resume
    )

    words = _pdf_words(log.pdf(record.id))
    assert top.candidate_name in words and "Priya Shah, EM" in words and "Worth a call?" in words
    assert "not sent to anyone" in words  # placeholder: nothing is sent
    assert "Requirements and evidence" in words and "Original resume" in words
    assert top.email and top.email not in words  # hidden everywhere, including the resume text
    assert "Hidden in this pack" in words
    assert record.status == "not_sent" and record.include_contacts is False


def test_review_pack_can_include_contact_details(tmp_path, evaluated):
    report, top, resume = evaluated
    log = ForwardLog(tmp_path / "_forwards")

    record = log.create(report, top.candidate_id, reviewer="Priya", include_contacts=True, resume_text=resume)

    assert top.email in _pdf_words(log.pdf(record.id))


def test_review_pack_warns_about_possible_duplicates(tmp_path, evaluated):
    report, top, resume = evaluated
    other = report.comparison.ranking[1]
    top.possible_duplicates = [
        DuplicateMatch(
            candidate_id=other.candidate_id,
            candidate_name=other.candidate_name,
            filename=other.filename,
            reasons=["email"],
        )
    ]
    log = ForwardLog(tmp_path / "_forwards")

    record = log.create(report, top.candidate_id, reviewer="Priya", resume_text=resume)

    assert f"Possible duplicate of {other.candidate_name}" in _pdf_words(log.pdf(record.id))


def test_forward_log_is_saved_and_listed_newest_first(tmp_path, evaluated):
    report, top, _ = evaluated
    second = report.comparison.ranking[1]
    folder = tmp_path / "_forwards"
    assert not folder.exists()  # nothing is created until something is forwarded
    log = ForwardLog(folder)
    log.create(report, top.candidate_id, reviewer="First")
    log.create(report, second.candidate_id, reviewer="Second")

    again = ForwardLog(folder).list()  # e.g. after a restart

    assert [r.reviewer for r in again] == ["Second", "First"]
    assert {p.suffix for p in folder.iterdir()} == {".json", ".pdf"}


def test_unknown_candidate_and_unsafe_ids_are_refused(tmp_path, evaluated):
    report, _, _ = evaluated
    log = ForwardLog(tmp_path / "_forwards")

    with pytest.raises(ForwardError):
        log.create(report, "not-a-candidate", reviewer="Priya")
    assert log.pdf("../../.env") is None and log.pdf("0" * 31) is None


def test_pdf_text_keeps_western_letters_and_replaces_the_rest():
    assert pdf_text("José Núñez – “great” • ok") == 'José Núñez - "great" - ok'
    assert pdf_text("渡辺") == "??"


# ------------------------------------------------------------------------------------ API


@pytest.fixture
def client(settings, fake_analyst, tmp_path, monkeypatch):
    s = settings.model_copy(update={"reports_dir": str(tmp_path / "reports")})
    c = container_module.build_container(s, analyst=fake_analyst)
    monkeypatch.setattr(container_module, "_container", c)
    from talent_agent.api.main import app

    return TestClient(app), c


def test_forward_endpoints(client, sample_resume_paths, sample_job_text):
    http, c = client
    report = c.evaluations.run(sample_job_text, c.evaluations.resumes_from_paths(sample_resume_paths))
    cid = report.comparison.ranking[0].candidate_id

    created = http.post(
        f"/api/v1/evaluations/{report.evaluation_id}/candidates/{cid}/forward",
        json={"reviewer": "Priya", "reason": "Have a look", "forwarded_by": "talentenza"},
    )
    assert created.status_code == 200, created.text
    record = created.json()
    assert record["status"] == "not_sent" and record["forwarded_by"] == "talentenza"

    assert [r["id"] for r in http.get("/api/v1/forwards").json()] == [record["id"]]
    pdf = http.get(f"/api/v1/forwards/{record['id']}/pack.pdf")
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")


def test_forward_endpoint_errors(client, sample_resume_paths, sample_job_text):
    http, c = client
    report = c.evaluations.run(sample_job_text, c.evaluations.resumes_from_paths(sample_resume_paths))
    base = f"/api/v1/evaluations/{report.evaluation_id}/candidates"

    assert (
        http.post("/api/v1/evaluations/nope/candidates/x/forward", json={"reviewer": "P"}).status_code == 404
    )
    assert http.post(f"{base}/nope/forward", json={"reviewer": "P"}).status_code == 404
    assert (
        http.post(f"{base}/x/forward", json={"reviewer": ""}).status_code == 422
    )  # who it is for is required
    assert http.get("/api/v1/forwards/" + "0" * 32 + "/pack.pdf").status_code == 404


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/api/v1/forwards"), ("POST", "/api/v1/evaluations/e/candidates/c/forward")],
)
def test_forward_endpoints_require_token(method, path, settings, fake_analyst, tmp_path, monkeypatch):
    s = settings.model_copy(update={"auth_token": SecretStr("secret-token"), "reports_dir": str(tmp_path)})
    monkeypatch.setattr(container_module, "_container", container_module.build_container(s, fake_analyst))
    from talent_agent.api.main import app

    assert TestClient(app).request(method, path, json={"reviewer": "P"}).status_code == 401


def test_pack_includes_resume_from_role_folder_after_restart(tmp_path):
    _add_role(tmp_path / "inbox", "devops-architect", resumes=2)
    _refresh_and_wait(_inbox(tmp_path)[0])
    inbox, _ = _inbox(tmp_path)  # restart: results come from disk, the memory store is empty
    status = _refresh_and_wait(inbox)["devops-architect"]
    report = inbox.store.get_report(status.evaluation_id)
    top = report.comparison.ranking[0]
    assert inbox.store.get_candidate_text(top.candidate_id) == ""

    text = inbox.resume_text(status.evaluation_id, top.filename)

    assert text and top.candidate_name.split()[0] in text
    assert inbox.resume_text(status.evaluation_id, "../job.md") is None  # only listed resume files
    assert inbox.resume_text("other-evaluation", top.filename) is None
