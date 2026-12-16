"""FastAPI application.

Run:  uvicorn talent_agent.api.main:app --reload
Docs: http://localhost:8000/docs   (OpenAPI schema at /openapi.json, usable as ChatGPT GPT Actions)
"""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from talent_agent import __version__
from talent_agent.api.schemas import (
    EvaluationAccepted,
    EvaluationResponse,
    QuestionsRequest,
    SearchRequest,
    TextEvaluationRequest,
)
from talent_agent.config import get_settings
from talent_agent.domain.schemas import CandidateRecord, EvaluationReport, InterviewKit, SearchHit
from talent_agent.graph import ResumeInput
from talent_agent.llm.analyst import LLMUnavailableError
from talent_agent.services import Container, get_container
from talent_agent.storage.base import EvaluationSummary


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_container()  # fail fast on bad configuration
    yield


_public_url = get_settings().public_api_url
app = FastAPI(
    title="Talent Agent API",
    version=__version__,
    description="Evidence-based resume screening, candidate comparison and interview kit generation.",
    lifespan=lifespan,
    servers=[{"url": _public_url}] if _public_url else None,
)
_bearer = HTTPBearer(auto_error=False)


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


def run() -> None:
    import uvicorn

    s = get_container().settings
    uvicorn.run("talent_agent.api.main:app", host=s.api_host, port=s.api_port)
