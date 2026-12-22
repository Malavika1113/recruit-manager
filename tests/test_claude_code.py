"""Background Claude Code connector. No test contacts Claude or uses a real sign-in."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from talent_agent.config import Settings
from talent_agent.llm import claude_code
from talent_agent.llm.claude_code import ClaudeCodeAnalyst, ClaudeCodeError, sandbox_command
from talent_agent.llm.factory import LLMConfigurationError

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs the macOS sandbox")
PROFILE = Path(__file__).parent.parent / "scripts" / "claude_sandbox.sb"


class Answer(BaseModel):
    name: str


@pytest.fixture
def analyst(tmp_path):
    return ClaudeCodeAnalyst(Path("/bin/cat"), "secret-token", "claude-sonnet-5-5", tmp_path / "run", PROFILE)


def _reply(monkeypatch, *replies):
    calls, queue = [], list(replies)

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    monkeypatch.setattr(claude_code.subprocess, "run", fake_run)
    return calls


def test_resume_text_and_token_never_on_command_line(analyst, monkeypatch):
    monkeypatch.setenv("AUTH_TOKEN", "api-password")
    calls = _reply(monkeypatch, {"is_error": False, "structured_output": {"name": "Priya"}})
    assert analyst._structured(Answer, "fixed instructions", "RESUME TEXT").name == "Priya"
    cmd, kwargs = calls[0]
    assert cmd[0] == "/usr/bin/sandbox-exec"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert {"--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"} <= set(cmd)
    assert "RESUME TEXT" not in " ".join(cmd) and "secret-token" not in " ".join(cmd)
    assert kwargs["input"] == "RESUME TEXT"
    assert "AUTH_TOKEN" not in kwargs["env"]
    run_dir = str(analyst._run_dir)
    assert all(kwargs["env"][k].startswith(run_dir) for k in ("HOME", "TMPDIR", "CLAUDE_CONFIG_DIR"))


def test_wrong_shape_is_retried_once(analyst, monkeypatch):
    calls = _reply(monkeypatch, {"structured_output": None}, {"structured_output": {"name": "Ok"}})
    assert analyst._structured(Answer, "s", "u").name == "Ok"
    assert len(calls) == 2


def test_errors_are_reported_without_retry_or_leaks(analyst, monkeypatch):
    calls = _reply(monkeypatch, {"is_error": True, "result": "usage limit reached"})
    with pytest.raises(ClaudeCodeError, match="usage limit reached"):
        analyst._structured(Answer, "s", "u")
    assert len(calls) == 1
    _reply(monkeypatch, subprocess.TimeoutExpired(["cmd"], 1))
    with pytest.raises(ClaudeCodeError, match="did not answer") as err:
        analyst._structured(Answer, "s", "RESUME TEXT")
    assert err.value.__suppress_context__


def test_refuses_to_run_without_sandbox_or_token(tmp_path):
    with pytest.raises(LLMConfigurationError, match="Sandbox rules"):
        ClaudeCodeAnalyst(Path("/bin/cat"), "t", "m", tmp_path, tmp_path / "missing.sb")
    settings = Settings(_env_file=None, llm_provider="claude_code", claude_code_oauth_token=None)
    with pytest.raises(LLMConfigurationError, match="ta_claude_login"):
        claude_code.build_claude_code_analyst(settings)


def _sandboxed(program: str, run_dir: Path, *args: str) -> int:
    cmd = [*sandbox_command(Path(program), run_dir, PROFILE), *args]
    return subprocess.run(cmd, capture_output=True, timeout=20).returncode


def test_sandbox_blocks_files_outside_run_folder(tmp_path):
    root = tmp_path.resolve()
    run_dir = root / "run"
    run_dir.mkdir()
    (run_dir / "inside.txt").write_text("ok")
    (root / "resume.txt").write_text("private")
    assert _sandboxed("/bin/cat", run_dir, str(run_dir / "inside.txt")) == 0
    assert _sandboxed("/bin/cat", run_dir, str(root / "resume.txt")) != 0
    assert _sandboxed("/usr/bin/touch", run_dir, str(run_dir / "new")) == 0
    assert _sandboxed("/usr/bin/touch", run_dir, str(root / "new")) != 0
    assert not (root / "new").exists()
    assert _sandboxed("/usr/bin/env", run_dir, "/bin/ls") != 0  # cannot start other programs
