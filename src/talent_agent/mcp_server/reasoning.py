"""Decide who does the LLM reasoning for an MCP tool call, and bridge MCP sampling into the sync workflow.

Without an API key the agent never needs an LLM of its own: the MCP client's model does the reasoning,
either through the host-driven tools (works with every client and protocol version; the default no-key
path) or, opportunistically, through legacy MCP sampling when the connection still supports it.

Order of preference (MCP_CLIENT_LLM controls it):
  auto   : server API key  -> client model via sampling -> host-driven tools
  always : client sampling -> server API key            -> host-driven tools
  never  : server API key  -> host-driven tools
"""

from __future__ import annotations

import asyncio
import logging
import warnings
from dataclasses import dataclass
from typing import Literal

from mcp.server.mcpserver import Context
from mcp.shared.exceptions import MCPDeprecationWarning
from mcp.types import ClientCapabilities, ModelPreferences, SamplingCapability, SamplingMessage, TextContent
from mcp_types.version import is_version_at_least

from talent_agent.llm.analyst import Analyst
from talent_agent.llm.sampling import SamplingAnalyst
from talent_agent.services.container import Container

logger = logging.getLogger(__name__)

SAMPLING_TIMEOUT_SECONDS = 600
MODERN_PROTOCOL = "2026-07-28"  # first revision without mid-call server->client requests
# Each sampling call may surface an approval prompt in the client; keep parallelism modest.
SAMPLING_CONCURRENCY = 2

Mode = Literal["server", "client", "host"]


@dataclass
class Reasoning:
    mode: Mode
    analyst: Analyst | None  # None in host mode

    @property
    def label(self) -> str:
        return {
            "server": "server-side LLM (API key)",
            "client": "your assistant's model via MCP sampling",
            "host": "host-driven: your assistant performs the reasoning steps",
        }[self.mode]


def client_supports_sampling(ctx: Context | None) -> bool:
    """True only when the client offers sampling AND the connection can carry it mid-call.

    MCP 2026-07-28 deprecated sampling (SEP-2577) and forbids server-initiated requests during a tool
    call, so mid-workflow sampling is only possible on older protocol connections (<= 2025-11-25).
    Everything else falls back to the host-driven tools, which work on every protocol version.
    """
    if ctx is None:
        return False
    try:
        version = ctx.protocol_version
        if version and is_version_at_least(version, MODERN_PROTOCOL):
            return False
        return bool(ctx.session.check_client_capability(ClientCapabilities(sampling=SamplingCapability())))
    except Exception:  # no session (e.g. direct call in tests) or an unexpected client
        return False


def sampling_analyst(ctx: Context, loop: asyncio.AbstractEventLoop) -> SamplingAnalyst:
    """A SamplingAnalyst whose sync calls (from worker threads) are executed on the MCP event loop."""

    def complete(system: str, user: str, max_tokens: int) -> str:
        with warnings.catch_warnings():  # deliberate: only reached on pre-2026-07-28 connections
            warnings.simplefilter("ignore", MCPDeprecationWarning)
            coro = _create_message(system, user, max_tokens)
        result = asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=SAMPLING_TIMEOUT_SECONDS)
        content = result.content if isinstance(result.content, list) else [result.content]
        return "".join(getattr(block, "text", "") for block in content)

    def _create_message(system: str, user: str, max_tokens: int):
        return ctx.session.create_message(
            messages=[SamplingMessage(role="user", content=TextContent(type="text", text=user))],
            system_prompt=system,
            max_tokens=max_tokens,
            temperature=0,
            model_preferences=ModelPreferences(
                intelligence_priority=0.9, speed_priority=0.3, cost_priority=0.2
            ),
        )

    return SamplingAnalyst(complete)


def choose(container: Container, ctx: Context | None) -> Reasoning:
    preference = container.settings.mcp_client_llm
    server_ok = container.server_llm_available
    can_sample = preference != "never" and client_supports_sampling(ctx)

    if preference == "always" and can_sample:
        return Reasoning("client", sampling_analyst(ctx, asyncio.get_running_loop()))
    if server_ok:
        return Reasoning("server", container.analyst)
    if can_sample:
        return Reasoning("client", sampling_analyst(ctx, asyncio.get_running_loop()))
    return Reasoning("host", None)
