"""Use the MCP client's own model (GitHub Copilot, Claude, ...) through MCP *sampling*.

When the agent runs as an MCP server without an API key, it can ask the connected client to run a
completion on its behalf (`sampling/createMessage`). The client chooses the model, may ask the user to
approve, and bills it to the user's own subscription. This analyst plugs that into the same prompts
the API-key path uses, so the LangGraph workflow runs unchanged.

Sampling has no native structured output, so the JSON schema is embedded in the prompt and the reply is
validated with Pydantic; on a validation error the model gets one corrective retry.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable

from pydantic import ValidationError

from talent_agent.llm.analyst import PromptAnalyst, T

logger = logging.getLogger(__name__)

# complete(system_prompt, user_prompt, max_tokens) -> raw text produced by the client's model
CompletionFn = Callable[[str, str, int], str]

JSON_INSTRUCTIONS = """\

Output format: reply with ONE JSON object that validates against this JSON Schema. No prose, no
markdown fences, no comments.

JSON Schema:
{schema}"""

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may include fences or surrounding prose."""
    cleaned = _FENCE.sub("", text.strip()).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in the model reply.")
    return cleaned[start : end + 1]


class SamplingAnalyst(PromptAnalyst):
    def __init__(self, complete: CompletionFn, max_tokens: int = 8000, max_attempts: int = 2):
        self._complete = complete
        self._max_tokens = max_tokens
        self._max_attempts = max_attempts

    def _structured(self, schema: type[T], system: str, user: str) -> T:
        system = system + JSON_INSTRUCTIONS.format(schema=json.dumps(schema.model_json_schema()))
        prompt = user
        last_error: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            reply = self._complete(system, prompt, self._max_tokens)
            try:
                return schema.model_validate_json(extract_json(reply))
            except (ValueError, ValidationError) as exc:
                last_error = exc
                logger.warning(
                    "Sampling reply for %s invalid (attempt %d): %s", schema.__name__, attempt, exc
                )
                prompt = (
                    f"{user}\n\nYour previous reply was not valid for the schema. Error:\n{str(exc)[:1500]}\n"
                    "Reply again with only the corrected JSON object."
                )
        raise RuntimeError(f"Client model did not return valid {schema.__name__} JSON: {last_error}")
