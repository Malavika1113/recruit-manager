"""FastAPI application.

Run:  uvicorn talent_agent.api.main:app --reload
The OpenAPI schema is at /openapi.json (usable as ChatGPT GPT Actions). The /docs and /redoc
pages are turned off: they load files from the internet (cdn.jsdelivr.net, Google Fonts).
"""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from talent_agent import __version__
from talent_agent.api.schemas import (
    CloseRoleRequest,
    EvaluationAccepted,
    EvaluationResponse,
    ForwardRequest,
    QuestionsRequest,
    RolePlanUpdate,
    SearchRequest,
    TextEvaluationRequest,
    UpcomingRoleRequest,
)
from talent_agent.api.session import PageSession
from talent_agent.config import get_settings
from talent_agent.domain.schemas import CandidateRecord, EvaluationReport, InterviewKit, SearchHit
from talent_agent.graph import ResumeInput
from talent_agent.llm.analyst import LLMUnavailableError
from talent_agent.services import Container, get_container
from talent_agent.services.forwarding import ForwardError, ForwardRecord
from talent_agent.services.inbox import ClosedRole, RoleBusyError, RoleStatus
from talent_agent.services.upcoming import UpcomingRole
from talent_agent.storage.base import EvaluationSummary


@asynccontextmanager
async def lifespan(_: FastAPI):
    c = get_container()  # fail fast on bad configuration
    if c.settings.inbox_evaluate_on_start:
        # Restores unchanged roles from saved reports; new or changed roles evaluate in the background.
        c.inbox.refresh()
    yield


_public_url = get_settings().public_api_url
app = FastAPI(
    title="Talentenza API",
    version=__version__,
    description="Evidence-based resume screening, candidate comparison and interview kit generation.",
    lifespan=lifespan,
    # No /docs or /redoc pages: they would make the browser fetch files from the internet.
    docs_url=None,
    redoc_url=None,
    servers=[{"url": _public_url}] if _public_url else None,
)
_bearer = HTTPBearer(auto_error=False)
page_session = PageSession()


def container() -> Container:
    return get_container()


def require_auth(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer), c: Container = Depends(container)
) -> None:
    token = c.settings.auth_token.get_secret_value() if c.settings.auth_token else ""
    if token and (creds is None or not secrets.compare_digest(creds.credentials, token)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing bearer token")


@app.exception_handler(LLMUnavailableError)
async def llm_unavailable(_: Request, exc: LLMUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health", tags=["system"])
def health() -> dict:
    c = get_container()
    mode = c.settings.effective_llm_provider if c.server_llm_available else "host"
    return {"status": "ok", "version": __version__, "llm_mode": mode}


v1 = [Depends(require_auth)]


# ------------------------------------------------------------------ page session (Talentenza launcher)


def _busy(c: Container) -> bool:
    """True while anything is still being evaluated, so the launcher never stops in the middle."""
    if any(r.status in ("queued", "evaluating") for r in c.inbox.list_roles()):
        return True
    return any(e.status in ("pending", "running") for e in c.evaluations.list_evaluations(50))


@app.post("/api/v1/session/heartbeat", tags=["system"], dependencies=v1, include_in_schema=False)
def session_heartbeat() -> dict:
    page_session.heartbeat()
    return {"ok": True}


@app.post("/api/v1/session/stop", tags=["system"], dependencies=v1, include_in_schema=False)
def session_stop() -> dict:
    page_session.request_stop()
    return {"ok": True}


@app.get("/api/v1/session", tags=["system"], dependencies=v1, include_in_schema=False)
def session_state(c: Container = Depends(container)) -> dict:
    return page_session.state(busy=_busy(c))


def _start(
    c: Container, job_description: str, resumes: list[ResumeInput], wait: bool, tasks: BackgroundTasks
):
    c.evaluations.ensure_llm()  # 503 with guidance in host mode (see handler below)
    try:
        c.evaluations.validate_resumes(resumes)
        evaluation_id = c.evaluations.create(job_description)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if wait:
        try:
            return c.evaluations.run(job_description, resumes, evaluation_id)
        except Exception as exc:
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Evaluation failed: {exc}") from exc
    tasks.add_task(c.evaluations.run_safely, job_description, resumes, evaluation_id)
    return EvaluationAccepted(
        evaluation_id=evaluation_id, status="pending", status_url=f"/api/v1/evaluations/{evaluation_id}"
    )


@app.post(
    "/api/v1/evaluations",
    tags=["evaluations"],
    dependencies=v1,
    response_model=EvaluationReport | EvaluationAccepted,
    summary="Evaluate uploaded resumes (PDF/DOCX/TXT) against a job description",
)
def create_evaluation(
    tasks: BackgroundTasks,
    job_description: str = Form(..., min_length=50),
    files: list[UploadFile] = File(...),
    wait: bool = Form(False),
    c: Container = Depends(container),
):
    resumes = [ResumeInput(filename=f.filename or "resume.pdf", data=f.file.read()) for f in files]
    return _start(c, job_description, resumes, wait, tasks)


@app.post(
    "/api/v1/evaluations/text",
    tags=["evaluations"],
    dependencies=v1,
    response_model=EvaluationReport | EvaluationAccepted,
    operation_id="evaluateCandidates",
    summary="Evaluate plain-text resumes against a job description (JSON body; ideal for LLM tools)",
)
def create_text_evaluation(
    body: TextEvaluationRequest, tasks: BackgroundTasks, c: Container = Depends(container)
):
    resumes = c.evaluations.resumes_from_texts([r.model_dump() for r in body.resumes])
    return _start(c, body.job_description, resumes, body.wait, tasks)


@app.get("/api/v1/evaluations", tags=["evaluations"], dependencies=v1, operation_id="listEvaluations")
def list_evaluations(limit: int = 50, c: Container = Depends(container)) -> list[EvaluationSummary]:
    return c.evaluations.list_evaluations(limit)


@app.get(
    "/api/v1/evaluations/{evaluation_id}", tags=["evaluations"], dependencies=v1, operation_id="getEvaluation"
)
def get_evaluation(evaluation_id: str, c: Container = Depends(container)) -> EvaluationResponse:
    summary = c.evaluations.status(evaluation_id)
    if summary is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Evaluation not found")
    return EvaluationResponse(summary=summary, report=c.evaluations.get(evaluation_id))


@app.get(
    "/api/v1/evaluations/{evaluation_id}/report.md",
    tags=["evaluations"],
    dependencies=v1,
    response_class=PlainTextResponse,
    operation_id="getEvaluationMarkdown",
)
def get_report_markdown(evaluation_id: str, c: Container = Depends(container)) -> str:
    md = c.evaluations.markdown(evaluation_id)
    if md is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Report not found or not finished yet")
    return md


# ------------------------------------------------------------------ forward for review (test version)


@app.post(
    "/api/v1/evaluations/{evaluation_id}/candidates/{candidate_id}/forward",
    tags=["forward for review"],
    dependencies=v1,
    operation_id="forwardCandidate",
)
def forward_candidate(
    evaluation_id: str, candidate_id: str, body: ForwardRequest, c: Container = Depends(container)
) -> ForwardRecord:
    """Builds a PDF review pack and records the forward. Test version: nothing is sent."""
    report = c.evaluations.get(evaluation_id)
    if report is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Report not found or not finished yet")
    candidate = next((a for a in report.comparison.ranking if a.candidate_id == candidate_id), None)
    if candidate is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Candidate not found in this evaluation")
    resume_text = c.store.get_candidate_text(candidate_id) or c.inbox.resume_text(
        evaluation_id, candidate.filename
    )
    try:
        return c.forwards.create(
            report,
            candidate_id,
            reviewer=body.reviewer,
            reason=body.reason,
            include_contacts=body.include_contacts,
            forwarded_by=body.forwarded_by,
            resume_text=resume_text or "",
        )
    except ForwardError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None


@app.get("/api/v1/forwards", tags=["forward for review"], dependencies=v1, operation_id="listForwards")
def list_forwards(c: Container = Depends(container)) -> list[ForwardRecord]:
    return c.forwards.list()


@app.get(
    "/api/v1/forwards/{forward_id}/pack.pdf",
    tags=["forward for review"],
    dependencies=v1,
    response_class=Response,
    operation_id="getForwardPack",
)
def forward_pack(forward_id: str, c: Container = Depends(container)) -> Response:
    pdf = c.forwards.pdf(forward_id)
    if pdf is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Review pack not found")
    return Response(pdf, media_type="application/pdf")


@app.post("/api/v1/search", tags=["knowledge base"], dependencies=v1, operation_id="searchResumes")
def search(body: SearchRequest, c: Container = Depends(container)) -> list[SearchHit]:
    return c.evaluations.search(body.query, body.k, body.candidate_ids)


@app.get("/api/v1/candidates", tags=["knowledge base"], dependencies=v1, operation_id="listCandidates")
def list_candidates(limit: int = 100, c: Container = Depends(container)) -> list[CandidateRecord]:
    return c.store.list_candidates(limit)


@app.post(
    "/api/v1/interview-questions",
    tags=["interview"],
    dependencies=v1,
    operation_id="generateInterviewQuestions",
)
def interview_questions(body: QuestionsRequest, c: Container = Depends(container)) -> InterviewKit:
    return c.evaluations.questions_for_job(body.job_description, body.n)


@app.get("/api/v1/roles", tags=["roles"], dependencies=v1, operation_id="listRoles")
def list_roles(c: Container = Depends(container)) -> list[RoleStatus]:
    """Roles found in the inbox folder, with their evaluation status."""
    return c.inbox.list_roles()


@app.post("/api/v1/roles/refresh", tags=["roles"], dependencies=v1, operation_id="refreshRoles")
def refresh_roles(c: Container = Depends(container)) -> list[RoleStatus]:
    """Rescan the inbox: unchanged roles load from saved reports, new or changed ones are evaluated."""
    return c.inbox.refresh()


@app.get(
    "/api/v1/roles/{role}/job",
    tags=["roles"],
    dependencies=v1,
    response_class=PlainTextResponse,
    operation_id="getRoleJobDescription",
)
def role_job_description(role: str, c: Container = Depends(container)) -> str:
    text = c.inbox.job_text(role)  # looked up among scanned roles; never used as a path
    if text is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Role not found")
    return text


@app.get("/api/v1/closed-roles", tags=["roles"], dependencies=v1, operation_id="listClosedRoles")
def list_closed_roles(c: Container = Depends(container)) -> list[ClosedRole]:
    """Archived roles, newest first, with their keep-until date (retention period)."""
    return c.inbox.list_closed()


@app.post("/api/v1/roles/{role}/close", tags=["roles"], dependencies=v1, operation_id="closeRole")
def close_role(role: str, body: CloseRoleRequest, c: Container = Depends(container)) -> ClosedRole:
    """Archives a fulfilled or cancelled role. Its files are moved, not deleted, and it can be reopened."""
    try:
        return c.inbox.close_role(role, body.reason, body.hired_candidate_id, body.note, body.closed_by)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Role not found") from None
    except (RoleBusyError, FileExistsError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None


@app.post(
    "/api/v1/closed-roles/{archive_id}/reopen", tags=["roles"], dependencies=v1, operation_id="reopenRole"
)
def reopen_role(archive_id: str, c: Container = Depends(container)) -> ClosedRole:
    """Moves a closed role back to the active roles. Its saved results are reused (no AI calls)."""
    try:
        return c.inbox.reopen_role(archive_id)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Closed role not found") from None
    except (FileExistsError, FileNotFoundError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None


@app.get("/api/v1/upcoming-roles", tags=["roles"], dependencies=v1, operation_id="listUpcomingRoles")
def list_upcoming_roles(c: Container = Depends(container)) -> list[UpcomingRole]:
    """Roles saved for later, soonest planned start first. They are not evaluated until activated."""
    return c.upcoming.list_all()


@app.post(
    "/api/v1/upcoming-roles",
    tags=["roles"],
    dependencies=v1,
    status_code=status.HTTP_201_CREATED,
    operation_id="createUpcomingRole",
)
def create_upcoming_role(body: UpcomingRoleRequest, c: Container = Depends(container)) -> UpcomingRole:
    try:
        return c.upcoming.create(
            body.role, body.job_description, body.planned_start, body.note, body.created_by
        )
    except FileExistsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None


@app.get(
    "/api/v1/upcoming-roles/{role}/job",
    tags=["roles"],
    dependencies=v1,
    response_class=PlainTextResponse,
    operation_id="getUpcomingRoleJobDescription",
)
def upcoming_role_job_description(role: str, c: Container = Depends(container)) -> str:
    text = c.upcoming.job_text(role)  # looked up among listed folders; never used as a path
    if text is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Upcoming role not found")
    return text


@app.patch(
    "/api/v1/upcoming-roles/{role}", tags=["roles"], dependencies=v1, operation_id="updateUpcomingRole"
)
def update_upcoming_role(role: str, body: RolePlanUpdate, c: Container = Depends(container)) -> UpcomingRole:
    try:
        return c.upcoming.update_plan(role, body.planned_start, body.note)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Upcoming role not found") from None


@app.post(
    "/api/v1/upcoming-roles/{role}/activate",
    tags=["roles"],
    dependencies=v1,
    operation_id="activateUpcomingRole",
)
def activate_upcoming_role(role: str, c: Container = Depends(container)) -> RoleStatus | None:
    """Moves the role to the open roles. If it has resumes, they are evaluated (uses the AI model)."""
    try:
        return c.upcoming.activate(role)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Upcoming role not found") from None
    except FileExistsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None


def run() -> None:
    import uvicorn

    s = get_container().settings
    uvicorn.run("talent_agent.api.main:app", host=s.api_host, port=s.api_port)
