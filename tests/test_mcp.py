"""MCP server: tool registration, an end-to-end tool call, path policy and HTTP bearer auth."""

from __future__ import annotations

import asyncio
import json

import pytest

from talent_agent.mcp_server import server
from talent_agent.services import container as container_module


@pytest.fixture
def mcp_container(settings, fake_analyst, monkeypatch):
    c = container_module.build_container(settings, analyst=fake_analyst)
    monkeypatch.setattr(container_module, "_container", c)
    monkeypatch.setattr(server, "_paths_enabled", True)
    monkeypatch.setattr(server, "_allowed_root", None)
    return c


def _text(result) -> str:
    return "".join(block.text for block in result.content if getattr(block, "text", None))


def test_tools_are_registered():
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert {
        "evaluate_candidates",
        "get_evaluation",
        "search_resumes",
        "generate_interview_questions",
        "search",
        "fetch",
    } <= names


def test_evaluate_then_search_and_fetch(mcp_container, sample_job_text, sample_resume_paths):
    resume_dir = str(sample_resume_paths[0].parent)
    result = asyncio.run(
        server.mcp.call_tool(
            "evaluate_candidates", {"job_description": sample_job_text, "resume_paths": [resume_dir]}
        )
    )
    md = _text(result)
    assert "# Candidate evaluation" in md and "Priya Raman" in md
    assert "server-side LLM" in md  # reasoning mode is reported

    found = json.loads(_text(asyncio.run(server.mcp.call_tool("search", {"query": "Kafka pipeline"}))))
    first = found["results"][0]["id"]
    doc = json.loads(_text(asyncio.run(server.mcp.call_tool("fetch", {"id": first}))))
    assert doc["text"] and doc["metadata"]["type"] == "candidate"


def test_paths_disabled_over_http(monkeypatch):
    monkeypatch.setattr(server, "_paths_enabled", False)
    with pytest.raises(PermissionError):
        server._resolve_paths(["resume.pdf"])


def test_allowed_dir_blocks_traversal(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "_paths_enabled", True)
    monkeypatch.setattr(server, "_allowed_root", tmp_path.resolve())
    assert server._resolve_paths(["cv.txt"]) == [str((tmp_path / "cv.txt").resolve())]
    with pytest.raises(PermissionError):
        server._resolve_paths(["../outside.txt"])


def test_bearer_middleware_rejects_missing_token():
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    inner = Starlette(routes=[Route("/mcp", lambda r: PlainTextResponse("ok"))])
    client = TestClient(server._BearerAuth(inner, "tok"))
    assert client.get("/mcp").status_code == 401
    assert client.get("/mcp", headers={"Authorization": "Bearer tok"}).text == "ok"
    assert client.get("/mcp?token=tok").text == "ok"
    assert client.get("/mcp?token=wrong").status_code == 401
