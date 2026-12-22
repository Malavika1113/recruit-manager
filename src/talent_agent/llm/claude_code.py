"""Reasoning through a background Claude Code process (``claude -p``). Personal testing only.

NOT private: every prompt, including full resume text, is sent to Anthropic. Use made-up resumes.

The process gets its text on stdin, has no tools, no MCP servers and no user settings, and runs inside a
macOS sandbox (``scripts/claude_sandbox.sb``) that blocks reading user files and writing anywhere except
the private run folder. If the sandbox is unavailable the connector refuses to start.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from talent_agent.config import Settings
from talent_agent.llm.analyst import PromptAnalyst
from talent_agent.llm.factory import LLMConfigurationError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")
SANDBOX_PROFILE = Path("scripts/claude_sandbox.sb")
TIMEOUT_SECONDS = 600
ATTEMPTS = 2  # only for answers in the wrong shape; sign-in and usage-limit errors are not retried


class ClaudeCodeError(RuntimeError):
    pass


def sandbox_command(program: Path, run_dir: Path, profile: Path) -> list[str]:
    return [
        str(SANDBOX_EXEC),
        *("-D", "HOME_DIR=/Users"),
        *("-D", f"RUN_DIR={run_dir}"),
        *("-D", f"CLAUDE_BIN={program}"),
        *("-f", str(profile)),
        str(program),
    ]


class ClaudeCodeAnalyst(PromptAnalyst):
    def __init__(self, program: Path, token: str, model: str, run_dir: Path, profile: Path = SANDBOX_PROFILE):
        self._program = program.resolve()
        self._profile = profile.resolve()
        self._run_dir = run_dir.resolve()
        self._model = model
        self._token = token
        for path, what in (
            (SANDBOX_EXEC, "macOS sandbox"),
            (self._profile, "Sandbox rules"),
            (self._program, "Claude Code program"),
        ):
            if not path.is_file():
                raise LLMConfigurationError(f"{what} not found at {path}; refusing to run without it.")
        for name in ("config", "home", "tmp", "work"):
            (self._run_dir / name).mkdir(parents=True, exist_ok=True)
        self._run_dir.chmod(0o700)

    def _env(self) -> dict[str, str]:
        """A minimal environment: nothing is inherited, so no other secrets reach the process."""
        return {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self._run_dir / "home"),
            "TMPDIR": str(self._run_dir / "tmp"),
            "CLAUDE_CODE_TMPDIR": str(self._run_dir / "tmp"),
            "CLAUDE_CONFIG_DIR": str(self._run_dir / "config"),
            "CLAUDE_CODE_OAUTH_TOKEN": self._token,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1",
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "DISABLE_UPDATES": "1",
        }

    def _command(self, schema: type[BaseModel], system: str) -> list[str]:
        # Only fixed instructions appear here; candidate text goes through stdin.
        return [
            *sandbox_command(self._program, self._run_dir, self._profile),
            "-p",
            *("--output-format", "json"),
            *("--json-schema", json.dumps(schema.model_json_schema())),
            *("--system-prompt", system),
            *("--model", self._model),
            *("--tools", ""),
            *("--setting-sources", ""),
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]

    def _structured(self, schema: type[T], system: str, user: str) -> T:
        last: Exception | None = None
        for _ in range(ATTEMPTS):
            answer = self._ask(schema, system, user)
            try:
                return schema.model_validate(answer)
            except ValidationError as exc:
                logger.warning("Claude Code answer did not match %s; retrying", schema.__name__)
                last = exc
        raise ClaudeCodeError(f"Claude Code did not return a valid {schema.__name__}.") from last

    def _ask(self, schema: type[BaseModel], system: str, user: str) -> object:
        try:
            done = subprocess.run(
                self._command(schema, system),
                input=user,
                capture_output=True,
                text=True,
                cwd=self._run_dir / "work",
                env=self._env(),
                timeout=TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # "from None": the original exception carries the prompt and command line
            raise ClaudeCodeError(f"Claude Code did not answer within {TIMEOUT_SECONDS} s.") from None
        try:
            result = json.loads(done.stdout)
        except json.JSONDecodeError:
            detail = (done.stderr or done.stdout).strip()[:300]
            raise ClaudeCodeError(f"Claude Code failed (exit {done.returncode}): {detail}") from None
        if not isinstance(result, dict):
            raise ClaudeCodeError("Claude Code returned an unexpected answer.")
        if result.get("is_error"):
            detail = str(result.get("result") or result.get("subtype"))[:300]
            raise ClaudeCodeError(f"Claude Code failed: {detail}")
        return result.get("structured_output")


def build_claude_code_analyst(settings: Settings) -> ClaudeCodeAnalyst:
    token = settings.claude_code_oauth_token
    if not (token and token.get_secret_value().strip()):
        raise LLMConfigurationError("CLAUDE_CODE_OAUTH_TOKEN is empty in .env. Run ta_claude_login once.")
    if not settings.claude_code_path:
        raise LLMConfigurationError("CLAUDE_CODE_PATH is not set. Start the agent with ta_api_claude.")
    return ClaudeCodeAnalyst(
        program=Path(settings.claude_code_path),
        token=token.get_secret_value().strip(),
        model=settings.resolved_llm_model,
        run_dir=Path(settings.claude_code_run_dir),
    )
