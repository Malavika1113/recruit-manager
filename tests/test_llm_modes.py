"""LLM mode selection and the client-sampling analyst (no network)."""

from __future__ import annotations

import pytest
from conftest import SAMPLE_JOB

from talent_agent.config import Settings
from talent_agent.domain.schemas import JobRequirements
from talent_agent.llm.analyst import LLMUnavailableError, UnavailableAnalyst
from talent_agent.llm.factory import build_chat_model
from talent_agent.llm.sampling import SamplingAnalyst, extract_json


def _settings(**kw) -> Settings:
    base = {"_env_file": None, "anthropic_api_key": None, "openai_api_key": None}
    return Settings(**(base | kw))


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, "host"),
        ({"anthropic_api_key": "sk-ant"}, "anthropic"),
        ({"openai_api_key": "sk-oa"}, "openai"),
        ({"anthropic_api_key": "sk-ant", "openai_api_key": "sk-oa"}, "anthropic"),
        ({"anthropic_api_key": "   "}, "host"),
        ({"llm_provider": "host", "anthropic_api_key": "sk-ant"}, "host"),
        ({"llm_provider": "openai"}, "openai"),
    ],
)
def test_effective_provider(kwargs, expected):
    assert _settings(**kwargs).effective_llm_provider == expected


def test_host_mode_builds_no_chat_model():
    assert build_chat_model(_settings()) is None


def test_unavailable_analyst_explains_how_to_proceed():
    with pytest.raises(LLMUnavailableError, match="Copilot"):
        UnavailableAnalyst().extract_job("x" * 100)


def test_extract_json_handles_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == '{"a": 1}'
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_sampling_analyst_validates_and_retries():
    calls: list[tuple[str, str]] = []
    replies = iter(['```json\n{"title": 1}\n```', SAMPLE_JOB.model_dump_json()])

    def complete(system: str, user: str, max_tokens: int) -> str:
        calls.append((system, user))
        return next(replies)

    job = SamplingAnalyst(complete).extract_job("A job description " * 10)
    assert isinstance(job, JobRequirements) and job.title == SAMPLE_JOB.title
    assert len(calls) == 2
    assert '"title"' in calls[0][0]  # JSON schema embedded in the system prompt
    assert "not valid" in calls[1][1]  # corrective retry includes the validation error


def test_sampling_analyst_gives_up_after_max_attempts():
    analyst = SamplingAnalyst(lambda s, u, m: "nope", max_attempts=2)
    with pytest.raises(RuntimeError, match="JobRequirements"):
        analyst.extract_job("A job description " * 10)
