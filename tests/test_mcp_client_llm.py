"""End-to-end over the MCP protocol (in-memory transport) with NO server-side API key.

1. A client WITHOUT sampling (like Claude Code / Claude Desktop): evaluate_candidates falls back to the
   host-driven flow and the "assistant" completes it through the step tools.
2. A client WITH sampling (like VS Code + GitHub Copilot): the full LangGraph workflow runs on the
   client's model.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest
from conftest import SAMPLE_JOB, FakeAnalyst
from mcp.client.client import Client
from mcp.types import CreateMessageResult, TextContent

from talent_agent.domain.schemas import (
    CandidateProfile,
    ComparisonNarrative,
    InterviewQuestion,
    InterviewQuestionSet,
    MatchStatus,
    QuestionCategory,
    RequirementAssessment,
    RequirementAssessmentBatch,
    SearchHit,
)
from talent_agent.llm.analyst import UnavailableAnalyst
from talent_agent.mcp_server import server
from talent_agent.services import container as container_module


@pytest.fixture
def no_key_container(settings, monkeypatch):
    c = container_module.build_container(settings, analyst=UnavailableAnalyst())
    monkeypatch.setattr(container_module, "_container", c)
    monkeypatch.setattr(server, "_paths_enabled", True)
    monkeypatch.setattr(server, "_allowed_root", None)
    return c


def _text(result) -> str:
    return "".join(getattr(b, "text", "") for b in result.content)


async def _call(client: Client, tool: str, args: dict):
    result = await client.call_tool(tool, args)
    assert not result.is_error, _text(result)
    return _text(result)


def test_host_driven_over_mcp(no_key_container, sample_job_text, sample_resume_paths):
    fake = FakeAnalyst()

    async def scenario():
        async with Client(server.mcp) as client:
            started = json.loads(
                await _call(
                    client,
                    "evaluate_candidates",
                    {
                        "job_description": sample_job_text,
                        "resume_paths": [str(sample_resume_paths[0].parent)],
                    },
                )
            )
            assert started["mode"].startswith("host-driven")
            eid = started["evaluation_id"]

            # Pydantic-typed tool arguments are sent as plain JSON, exactly as an assistant would
            await _call(
                client,
                "submit_job_requirements",
                {"evaluation_id": eid, "job": SAMPLE_JOB.model_dump(mode="json")},
            )
            for cand in started["candidates"]:
                ev = json.loads(
                    await _call(
                        client,
                        "get_candidate_evidence",
                        {"evaluation_id": eid, "candidate_id": cand["candidate_id"]},
                    )
                )
                hits = {
                    r["id"]: [
                        SearchHit(candidate_id="x", section=e["section"], content=e["passage"], score=1)
                        for e in r["retrieved_evidence"]
                    ]
                    for r in ev["requirements"]
                }
                batch = fake.assess(SAMPLE_JOB, None, hits)
                await _call(
                    client,
                    "submit_candidate_assessment",
                    {
                        "evaluation_id": eid,
                        "candidate_id": cand["candidate_id"],
                        "assessment": batch.model_dump(mode="json"),
                        "profile": CandidateProfile(full_name=cand["name"], summary="s").model_dump(
                            mode="json"
                        ),
                    },
                )
            ranking = json.loads(await _call(client, "get_ranking", {"evaluation_id": eid}))
            assert ranking["ranking"][0]["name"] == "Priya Raman"
            md = await _call(
                client,
                "finalize_screening",
                {"evaluation_id": eid, "narrative": {"executive_summary": "Done by the host."}},
            )
            assert "Done by the host." in md
            return eid

    eid = asyncio.run(scenario())
    assert no_key_container.store.get_evaluation_summary(eid).status == "completed"


def _fake_client_model(system: str, user: str) -> str:
    """Plays the client's LLM: answers with JSON for whichever schema the server asked for."""
    schema = json.loads(system[system.index("JSON Schema:") + len("JSON Schema:") :])
    title = schema.get("title")
    if title == "JobRequirements":
        return SAMPLE_JOB.model_dump_json()
    if title == "CandidateProfile":
        name = re.search(r"<resume[^>]*>\s*(.+)", user).group(1).strip()
        return CandidateProfile(full_name=name, summary="From the client model.").model_dump_json()
    if title == "RequirementAssessmentBatch":
        statuses = MatchStatus.met if "Priya" in user else MatchStatus.partial
        return RequirementAssessmentBatch(
            assessments=[
                RequirementAssessment(requirement_id=r.id, status=statuses, confidence=0.8, reasoning="ok")
                for r in SAMPLE_JOB.requirements
            ]
        ).model_dump_json()
    if title == "ComparisonNarrative":
        return (
            "```json\n"
            + ComparisonNarrative(executive_summary="Client model summary.").model_dump_json()
            + "\n```"
        )
    if title == "InterviewQuestionSet":
        q = InterviewQuestion(
            question="Tell me about Kafka.", category=QuestionCategory.technical, rationale="r"
        )
        return InterviewQuestionSet(questions=[q]).model_dump_json()
    raise AssertionError(f"unexpected schema {title}")


def _sampling_scenario(sample_job_text, sample_resume_paths, mode: str):
    requests: list[str] = []

    async def sampling_callback(context, params):
        system = params.system_prompt or ""
        user = params.messages[0].content.text
        requests.append(system)
        return CreateMessageResult(
            role="assistant",
            content=TextContent(type="text", text=_fake_client_model(system, user)),
            model="copilot-test-model",
        )

    async def scenario():
        async with Client(server.mcp, sampling_callback=sampling_callback, mode=mode) as client:
            return await _call(
                client,
                "evaluate_candidates",
                {
                    "job_description": sample_job_text,
                    "resume_paths": [str(p) for p in sample_resume_paths[:2]],
                },
            )

    return asyncio.run(scenario()), requests


def test_legacy_client_sampling_runs_full_workflow(no_key_container, sample_job_text, sample_resume_paths):
    """Pre-2026-07-28 connection with sampling: the whole LangGraph workflow runs on the client's model."""
    md, requests = _sampling_scenario(sample_job_text, sample_resume_paths, mode="legacy")
    assert "your assistant's model via MCP sampling" in md
    assert "Client model summary." in md and "Tell me about Kafka." in md
    assert len(requests) >= 6  # job + 2 profiles + 2 assessments + comparison + kits


def test_modern_client_falls_back_to_host_driven(no_key_container, sample_job_text, sample_resume_paths):
    """2026-07-28+ forbids mid-call sampling: even a sampling-capable client gets the host-driven flow."""
    out, requests = _sampling_scenario(sample_job_text, sample_resume_paths, mode="auto")
    started = json.loads(out)
    assert started["mode"].startswith("host-driven") and started["evaluation_id"]
    assert requests == []
