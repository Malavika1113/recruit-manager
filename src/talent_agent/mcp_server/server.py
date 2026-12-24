"""Model Context Protocol server: exposes the agent as tools for Claude, ChatGPT and GitHub Copilot.

Transports
  stdio            Claude Desktop, Claude Code, VS Code / GitHub Copilot agent mode (local process)
  streamable-http  ChatGPT connectors and any remote MCP client (http://host:port/mcp)

Run:
  talent-agent mcp                                     # stdio
  talent-agent mcp --transport http --port 8765        # HTTP
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import threading
from pathlib import Path

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from talent_agent import __version__
from talent_agent.domain.schemas import (
    CandidateProfile,
    ComparisonNarrative,
    InterviewKit,
    JobRequirements,
    RequirementAssessmentBatch,
)
from talent_agent.graph import ResumeInput
from talent_agent.ingestion import parse_resume as _parse_resume
from talent_agent.llm import prompts
from talent_agent.mcp_server.reasoning import SAMPLING_CONCURRENCY, choose
from talent_agent.services import EvaluationService, get_container
from talent_agent.services.report import render_markdown

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
Talent Agent screens resumes against a job description with evidence-grounded, structured output.

Start with evaluate_candidates (job description + resume file paths or resume texts). It reasons with
the server's LLM if one is configured, otherwise with your model via MCP sampling. If neither is
possible it returns a host-driven screening: you then do the reasoning yourself, step by step:
submit_job_requirements -> for each candidate get_candidate_evidence then submit_candidate_assessment
-> get_ranking -> finalize_screening. The server parses documents, retrieves evidence, verifies your
quotes against the resume text and computes scores and ranking deterministically.

Afterwards: get_evaluation(format="json") for structured data, search_resumes for follow-up questions.
Scores are decision support only; a human makes hiring decisions."""


mcp = MCPServer("talent-agent", instructions=INSTRUCTIONS, version=__version__)

# File access policy: stdio runs as the local user, so any readable path is fine. Over HTTP,
# resume_paths are only accepted inside an explicitly allowed directory.
_allowed_root: Path | None = None
_paths_enabled = True


def _resolve_paths(paths: list[str]) -> list[str]:
    if not _paths_enabled:
        raise PermissionError(
            "resume_paths are disabled on this HTTP server (start it with --allow-dir). "
            "Pass resume texts via the `resumes` argument instead."
        )
    if _allowed_root is None:
        return paths
    resolved = []
    for p in paths:
        full = (_allowed_root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        if not full.is_relative_to(_allowed_root):
            raise PermissionError(f"{p} is outside the allowed directory {_allowed_root}")
        resolved.append(str(full))
    return resolved


def _collect_inputs(resume_paths: list[str] | None, resumes: list[dict] | None) -> list[ResumeInput]:
    inputs: list[ResumeInput] = []
    if resume_paths:
        inputs += EvaluationService.resumes_from_paths(_resolve_paths(resume_paths))
    if resumes:
        inputs += EvaluationService.resumes_from_texts(resumes)
    if not inputs:
        raise ValueError("Provide resume_paths or resumes.")
    EvaluationService.validate_resumes(inputs)
    return inputs


@mcp.tool()
async def evaluate_candidates(
    job_description: str,
    resume_paths: list[str] | None = None,
    resumes: list[dict] | None = None,
    wait: bool = True,
    ctx: Context | None = None,
) -> str:
    """Screen candidates against a job description and return a ranked, evidence-backed report.

    Runs the full workflow: requirement extraction -> resume parsing (PDF/DOCX/TXT) -> profile
    extraction -> hybrid semantic search for evidence -> per-requirement assessment with verified
    quotes -> deterministic scoring and ranking -> comparison -> tailored interview questions.

    Reasoning uses the server's LLM if an API key is configured, otherwise your own model via MCP
    sampling if your client supports it. If neither is available this tool starts a HOST-DRIVEN
    screening and returns the first step: you then perform the reasoning yourself with
    submit_job_requirements -> get_candidate_evidence / submit_candidate_assessment -> get_ranking
    -> finalize_screening.

    Args:
        job_description: Full job description text.
        resume_paths: Resume files or folders on the server's machine (PDF, DOCX, TXT, MD).
        resumes: Alternatively, resume texts: [{"name": "jane_doe", "text": "..."}].
        wait: If false (server-LLM mode only), start in the background and return the evaluation id
              immediately; poll with get_evaluation.
    Returns: Markdown report, or (host-driven mode) JSON with the next step to perform.
    """
    container = get_container()
    inputs = _collect_inputs(resume_paths, resumes)
    reasoning = choose(container, ctx)
    logger.info("evaluate_candidates: reasoning mode = %s", reasoning.mode)

    if reasoning.mode == "host":
        started = container.host.start(job_description, inputs)
        started["mode"] = reasoning.label
        started["note"] = (
            "This server has no LLM of its own and your client did not offer MCP sampling, so YOU perform "
            "the reasoning steps. Follow next_step; every submission is validated and scored by the server."
        )
        return json.dumps(started, indent=2)

    if reasoning.mode == "client":
        svc = container.evaluations_with(reasoning.analyst, max_concurrency=SAMPLING_CONCURRENCY)
    else:
        svc = container.evaluations
    evaluation_id = svc.create(job_description)

    if not wait and reasoning.mode == "server":
        threading.Thread(
            target=svc.run_safely, args=(job_description, inputs, evaluation_id), daemon=True
        ).start()
        return (
            f"Evaluation started: {evaluation_id}. Call get_evaluation('{evaluation_id}') to check progress."
        )

    # The workflow is synchronous; run it off the event loop so sampling requests can be served.
    report = await asyncio.to_thread(svc.run, job_description, inputs, evaluation_id)
    return f"_Reasoning: {reasoning.label}_\n\n" + render_markdown(report)


@mcp.tool()
def get_evaluation(evaluation_id: str, format: str = "markdown") -> str:
    """Get an evaluation's status and report. format: 'markdown' (readable) or 'json' (structured)."""
    svc = get_container().evaluations
    summary = svc.status(evaluation_id)
    if summary is None:
        return f"No evaluation with id {evaluation_id}."
    report = svc.get(evaluation_id)
    if report is None:
        return f"Evaluation {evaluation_id} is {summary.status}." + (
            f" Error: {summary.error}" if summary.error else ""
        )
    return report.model_dump_json(indent=2) if format == "json" else render_markdown(report)


@mcp.tool()
def list_evaluations(limit: int = 20) -> str:
    """List recent evaluations with status, job title and top candidate."""
    items = get_container().evaluations.list_evaluations(limit)
    return json.dumps([i.model_dump(mode="json") for i in items], indent=2)


@mcp.tool()
def search_resumes(query: str, k: int = 8, candidate_ids: list[str] | None = None) -> str:
    """Hybrid semantic + keyword search over every indexed resume passage.

    Use natural language, e.g. "led a migration to Kubernetes" or "PhD in machine learning".
    Optionally restrict to candidate_ids (from list_candidates or an evaluation).
    """
    hits = get_container().evaluations.search(query, k, candidate_ids)
    return json.dumps([h.model_dump() for h in hits], indent=2)


@mcp.tool()
def list_candidates(limit: int = 50) -> str:
    """List indexed candidates with their extracted profile (skills, experience, education)."""
    records = get_container().store.list_candidates(limit)
    return json.dumps(
        [
            {
                "candidate_id": r.candidate_id,
                "name": r.profile.full_name,
                "headline": r.profile.headline,
                "years_experience": r.profile.total_years_experience,
                "skills": r.profile.skills[:25],
                "filename": r.filename,
            }
            for r in records
        ],
        indent=2,
    )


@mcp.tool()
async def generate_interview_questions(job_description: str, n: int = 8, ctx: Context | None = None) -> str:
    """Generate role-level structured interview questions from a job description alone.

    Without a server LLM or MCP sampling, returns the interviewer guidelines so you can write the
    questions yourself."""
    container = get_container()
    reasoning = choose(container, ctx)
    if reasoning.mode == "host":
        return json.dumps(
            {
                "mode": reasoning.label,
                "job_description": job_description,
                "questions_wanted": n,
                "guidelines": prompts.QUESTIONS_SYSTEM,
                "next_step": "Write the questions yourself following the guidelines.",
            },
            indent=2,
        )
    svc = (
        container.evaluations if reasoning.mode == "server" else container.evaluations_with(reasoning.analyst)
    )
    kit = await asyncio.to_thread(svc.questions_for_job, job_description, n)
    return kit.model_dump_json(indent=2)


# ---- Host-driven screening: the MCP client's model reasons, the server does everything else ----------


@mcp.tool()
def start_screening(
    job_description: str, resume_paths: list[str] | None = None, resumes: list[dict] | None = None
) -> str:
    """HOST-DRIVEN step 1. Parse and index resumes without any server-side LLM.

    Use when the server has no API key (evaluate_candidates also falls back to this automatically).
    Returns evaluation_id, the candidates found, and guidelines for extracting the job requirements.
    Next: submit_job_requirements.
    """
    started = get_container().host.start(job_description, _collect_inputs(resume_paths, resumes))
    return json.dumps(started, indent=2)


@mcp.tool()
def submit_job_requirements(evaluation_id: str, job: JobRequirements) -> str:
    """HOST-DRIVEN step 2. Submit the requirements you extracted from the job description.

    Requirement ids R1, R2, ...; importance must_have only when the posting says required/must/minimum.
    Give 3-8 search keywords per requirement (synonyms help retrieval). Next: get_candidate_evidence.
    """
    return json.dumps(get_container().host.submit_requirements(evaluation_id, job), indent=2)


@mcp.tool()
def get_candidate_evidence(evaluation_id: str, candidate_id: str) -> str:
    """HOST-DRIVEN step 3a. Get the resume text and the evidence passages retrieved for each requirement
    (hybrid semantic + keyword search) for one candidate. Next: submit_candidate_assessment."""
    return json.dumps(get_container().host.candidate_evidence(evaluation_id, candidate_id), indent=2)


@mcp.tool()
def submit_candidate_assessment(
    evaluation_id: str,
    candidate_id: str,
    assessment: RequirementAssessmentBatch,
    profile: CandidateProfile | None = None,
) -> str:
    """HOST-DRIVEN step 3b. Submit your per-requirement judgement for one candidate.

    One entry per requirement id with involvement (what the candidate actually did), the three answers
    subject_match, activity_match and full_depth (the server derives the level 0-5 and the status from
    them), status met | partial | not_met | unclear, confidence 0-1, 0-3 evidence quotes copied VERBATIM
    from the resume, and short reasoning; plus strengths, gaps and risks. Include `profile` when
    get_candidate_evidence said needs_profile. The server verifies every quote against the resume
    (unverifiable 'met' claims are downgraded) and scores deterministically.
    You may resubmit a candidate to correct it.
    """
    result = get_container().host.submit_assessment(evaluation_id, candidate_id, assessment, profile)
    return json.dumps(result, indent=2)


@mcp.tool()
def get_ranking(evaluation_id: str) -> str:
    """HOST-DRIVEN step 4. Deterministic ranking and requirement matrix, plus guidelines for the
    comparison narrative and interview kits. Next: finalize_screening."""
    return json.dumps(get_container().host.ranking(evaluation_id), indent=2)


@mcp.tool()
def finalize_screening(
    evaluation_id: str,
    narrative: ComparisonNarrative | None = None,
    interview_kits: list[InterviewKit] | None = None,
) -> str:
    """HOST-DRIVEN step 5. Store the final report with your comparison narrative and interview kits
    (one role-level kit with candidate_id null, plus one per shortlisted candidate_id). Returns the
    Markdown report; it is also available later through get_evaluation."""
    return get_container().host.finalize(evaluation_id, narrative, interview_kits)


@mcp.tool()
def parse_resume_document(path: str) -> str:
    """Document intelligence only (no LLM): extract text, sections, contacts and chunks from one resume file."""
    file = Path(_resolve_paths([path])[0])
    parsed = _parse_resume(file.name, file.read_bytes())
    return json.dumps(
        {
            "filename": parsed.filename,
            "pages": parsed.page_count,
            "sections": {k: v[:500] for k, v in parsed.sections.items()},
            "contacts": parsed.contacts,
            "chunk_count": len(parsed.chunks),
            "warnings": parsed.warnings,
        },
        indent=2,
    )


# ---- ChatGPT connector compatibility: the `search` / `fetch` pair ChatGPT expects for data sources ----


@mcp.tool()
def search(query: str) -> str:
    """Search indexed resumes. Returns {"results": [{"id", "title", "url"}]}; pass an id to fetch."""
    hits = get_container().evaluations.search(query, k=10)
    seen, results = set(), []
    for h in hits:
        if h.candidate_id in seen:
            continue
        seen.add(h.candidate_id)
        results.append(
            {"id": f"candidate:{h.candidate_id}", "title": f"{h.candidate_name} ({h.section})", "url": ""}
        )
    return json.dumps({"results": results})


@mcp.tool()
def fetch(id: str) -> str:
    """Fetch a full document by id: 'candidate:<uuid>' (resume + profile) or 'evaluation:<uuid>' (report)."""
    c = get_container()
    kind, _, key = id.partition(":")
    if kind == "evaluation":
        report = c.evaluations.get(key)
        text = render_markdown(report) if report else "Not found"
        title = report.job.title if report else id
        return json.dumps(
            {"id": id, "title": title, "text": text, "url": "", "metadata": {"type": "evaluation"}}
        )
    record = c.store.get_candidate(key)
    if record is None:
        return json.dumps({"id": id, "title": "Not found", "text": "", "url": "", "metadata": {}})
    return json.dumps(
        {
            "id": id,
            "title": record.profile.full_name,
            "text": c.store.get_candidate_text(key),
            "url": "",
            "metadata": {"type": "candidate", "profile": record.profile.model_dump(mode="json")},
        }
    )


@mcp.prompt()
def screen_candidates(job_title: str) -> str:
    """Prompt template: run a full screening and summarise it for a hiring manager."""
    return (
        f"I'm hiring for: {job_title}. Ask me for the job description and resume locations if I haven't "
        "given them, then call evaluate_candidates. Summarise the ranking, the evidence behind the top two "
        "candidates, the biggest risks to verify, and the three most important interview questions for each."
    )


# ----------------------------------------------------------------------------------------- runners


def run(
    transport: str = "stdio", host: str = "127.0.0.1", port: int = 8765, allow_dir: str | None = None
) -> None:
    global _allowed_root, _paths_enabled
    get_container()  # load models/DB before the first tool call and fail fast on bad config
    if transport == "stdio":
        mcp.run("stdio")
        return

    _paths_enabled = allow_dir is not None
    _allowed_root = Path(allow_dir).resolve() if allow_dir else None

    import uvicorn

    # Stateless + no DNS-rebinding check: remote clients reach this through tunnels/proxies with their
    # own hostnames. Access control is the bearer token below.
    app = mcp.streamable_http_app(
        stateless_http=True,
        host=host,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    token = get_container().settings.auth_token
    if token and token.get_secret_value():
        app = _BearerAuth(app, token.get_secret_value())
    else:
        logger.warning("MCP HTTP server running WITHOUT authentication. Set AUTH_TOKEN before exposing it.")
    logger.info("MCP endpoint: http://%s:%d/mcp", host, port)
    uvicorn.run(app, host=host, port=port)


class _BearerAuth:
    """Minimal ASGI middleware: require `Authorization: Bearer <AUTH_TOKEN>` on every HTTP request.

    Clients that cannot send headers (e.g. some ChatGPT connector setups) may append `?token=<AUTH_TOKEN>`
    to the URL instead. Prefer the header: URLs end up in logs.
    """

    def __init__(self, app, token: str):
        self.app, self.token = app, token

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            from urllib.parse import parse_qs

            headers = dict(scope.get("headers") or [])
            supplied = headers.get(b"authorization", b"").decode().removeprefix("Bearer ").strip()
            if not supplied:
                supplied = parse_qs(scope.get("query_string", b"").decode()).get("token", [""])[0]
            if not secrets.compare_digest(supplied.encode(), self.token.encode()):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [(b"content-type", b"text/plain")],
                    }
                )
                await send({"type": "http.response.body", "body": b"Unauthorized"})
                return
        await self.app(scope, receive, send)
