"""All LLM reasoning tasks behind one interface.

The workflow depends on the ``Analyst`` protocol, not on LangChain, so tests (and alternative
implementations, e.g. a fine-tuned model) can be dropped in without touching the graph.
"""

from __future__ import annotations

import json
import logging
from typing import Protocol, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from talent_agent.domain.levels import EXPERIENCE_TEXT, level_label
from talent_agent.domain.schemas import (
    CandidateAssessment,
    CandidateProfile,
    ComparisonNarrative,
    InterviewQuestion,
    InterviewQuestionSet,
    JobRequirements,
    ParsedResume,
    Requirement,
    RequirementAssessmentBatch,
    SearchHit,
    SupportCheckBatch,
)
from talent_agent.llm import prompts
from talent_agent.matching.support import SupportItem

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

MAX_RESUME_CHARS = 30_000


class Analyst(Protocol):
    def extract_job(self, job_description: str) -> JobRequirements: ...

    def extract_candidate(self, resume: ParsedResume) -> CandidateProfile: ...

    def assess(
        self,
        job: JobRequirements,
        profile: CandidateProfile,
        evidence: dict[str, list[SearchHit]],
    ) -> RequirementAssessmentBatch: ...

    def check_support(self, job: JobRequirements, items: list[SupportItem]) -> SupportCheckBatch: ...

    def compare(self, job: JobRequirements, ranking: list[CandidateAssessment]) -> ComparisonNarrative: ...

    def candidate_questions(
        self, job: JobRequirements, assessment: CandidateAssessment, n: int
    ) -> list[InterviewQuestion]: ...

    def role_questions(self, job: JobRequirements, n: int) -> list[InterviewQuestion]: ...


def requirements_block(job: JobRequirements) -> str:
    return "\n".join(
        f"- {r.id} [{r.importance.value}, {r.category.value}"
        f"{f', min {r.min_years}y' if r.min_years else ''}]: {r.description}"
        for r in job.requirements
    )


def experience_block(req: Requirement) -> str:
    """What the job analysis says about the kind of experience asked for (empty for older analyses)."""
    if req.experience_type is None:
        return ""
    subject = f", subject: {req.subject}" if req.subject else ""
    lines = [f"Experience asked for: {EXPERIENCE_TEXT[req.experience_type]}{subject}"]
    if req.accepted_activities:
        lines.append(f"Counts, for example: {'; '.join(req.accepted_activities)}")
    if req.excluded_activities:
        lines.append(f"Does not count, for example: {'; '.join(req.excluded_activities)}")
    return "\n".join(lines) + "\n"


class LLMUnavailableError(RuntimeError):
    """Raised when a step needs an LLM but none is configured server-side (host mode)."""

    def __init__(self, message: str | None = None):
        super().__init__(
            message
            or "No server-side LLM is configured (LLM_PROVIDER=host or no API key). Either set "
            "ANTHROPIC_API_KEY / OPENAI_API_KEY, or run the agent from an MCP client such as GitHub "
            "Copilot or Claude: it can lend its model via MCP sampling or drive the host-mode tools "
            "(start_screening ... finalize_screening)."
        )


class PromptAnalyst:
    """All prompt construction lives here; subclasses only decide how a structured call is executed."""

    def _structured(self, schema: type[T], system: str, user: str) -> T:
        raise NotImplementedError

    # ---------------------------------------------------------------- extraction

    def extract_job(self, job_description: str) -> JobRequirements:
        return self._structured(
            JobRequirements,
            prompts.JOB_EXTRACTION_SYSTEM,
            prompts.JOB_EXTRACTION_USER.format(job_description=job_description.strip()),
        )

    def extract_candidate(self, resume: ParsedResume) -> CandidateProfile:
        text = resume.text
        if len(text) > MAX_RESUME_CHARS:
            logger.warning("%s truncated from %d chars for extraction", resume.filename, len(text))
            text = text[:MAX_RESUME_CHARS]
        return self._structured(
            CandidateProfile,
            prompts.CANDIDATE_EXTRACTION_SYSTEM,
            prompts.CANDIDATE_EXTRACTION_USER.format(
                contacts=json.dumps(resume.contacts), filename=resume.filename, resume_text=text
            ),
        )

    # ------------------------------------------------------------------ matching

    def assess(
        self,
        job: JobRequirements,
        profile: CandidateProfile,
        evidence: dict[str, list[SearchHit]],
    ) -> RequirementAssessmentBatch:
        blocks = []
        for req in job.requirements:
            hits = evidence.get(req.id, [])
            passages = "\n".join(f"  [{h.section}] {h.content}" for h in hits) or "  (no passages retrieved)"
            blocks.append(
                f"### {req.id} ({req.importance.value}, {req.category.value}"
                f"{f', min {req.min_years} years' if req.min_years else ''}): {req.description}\n"
                f"{experience_block(req)}"
                f"Evidence passages:\n{passages}"
            )
        profile_json = profile.model_dump_json(
            include={
                "full_name",
                "headline",
                "total_years_experience",
                "skills",
                "certifications",
                "education",
            }
        )
        return self._structured(
            RequirementAssessmentBatch,
            prompts.ASSESSMENT_SYSTEM,
            prompts.ASSESSMENT_USER.format(
                job_title=job.title, profile_json=profile_json, requirements_block="\n\n".join(blocks)
            ),
        )

    def check_support(self, job: JobRequirements, items: list[SupportItem]) -> SupportCheckBatch:
        blocks: dict[str, list[str]] = {}
        for i in items:
            lines = blocks.setdefault(
                i.requirement.id,
                [
                    f"### {i.requirement.id}: {i.requirement.description}\n{experience_block(i.requirement)}Quotes:"
                ],
            )
            section = f" [{i.section}]" if i.section else ""
            lines.append(f"  {i.quote_id}{section}: {i.quote}")
        return self._structured(
            SupportCheckBatch,
            prompts.SUPPORT_SYSTEM,
            prompts.SUPPORT_USER.format(
                job_title=job.title, quotes_block="\n\n".join("\n".join(b) for b in blocks.values())
            ),
        )

    # ---------------------------------------------------------------- comparison

    def compare(self, job: JobRequirements, ranking: list[CandidateAssessment]) -> ComparisonNarrative:
        lines = []
        for a in ranking:
            lines.append(
                f"{a.rank}. {a.candidate_name}: score {a.score:.0f}, must-have {a.must_have_coverage:.0%}, "
                f"{a.recommendation.value}, years {a.years_experience}\n"
                f"   strengths: {'; '.join(a.strengths)}\n   gaps: {'; '.join(a.gaps)}\n"
                f"   risks: {'; '.join(a.risks)}"
            )
        return self._structured(
            ComparisonNarrative,
            prompts.COMPARISON_SYSTEM,
            prompts.COMPARISON_USER.format(
                job_title=job.title, job_summary=job.summary, ranking_block="\n".join(lines)
            ),
        )

    # ----------------------------------------------------------------- questions

    def candidate_questions(
        self, job: JobRequirements, assessment: CandidateAssessment, n: int
    ) -> list[InterviewQuestion]:
        status_block = "\n".join(
            f"- {a.requirement_id}: {a.status.value}"
            f"{f', level {level_label(a.level)}' if a.level is not None else ''} ({a.flag or a.reasoning})"
            for a in assessment.assessments
        )
        result = self._structured(
            InterviewQuestionSet,
            prompts.QUESTIONS_SYSTEM,
            prompts.QUESTIONS_CANDIDATE_USER.format(
                n=n,
                job_title=job.title,
                requirements_block=requirements_block(job),
                candidate_name=assessment.candidate_name,
                strengths="; ".join(assessment.strengths) or "-",
                gaps="; ".join(assessment.gaps) or "-",
                risks="; ".join(assessment.risks) or "-",
                status_block=status_block,
            ),
        )
        return result.questions[:n]

    def role_questions(self, job: JobRequirements, n: int) -> list[InterviewQuestion]:
        result = self._structured(
            InterviewQuestionSet,
            prompts.QUESTIONS_SYSTEM,
            prompts.QUESTIONS_ROLE_USER.format(
                n=n,
                job_title=job.title,
                job_summary=job.summary,
                responsibilities="\n".join(f"- {r}" for r in job.responsibilities) or "-",
                requirements_block=requirements_block(job),
            ),
        )
        return result.questions[:n]


class LLMAnalyst(PromptAnalyst):
    """Server-side LLM via LangChain (Anthropic, OpenAI or any OpenAI-compatible endpoint)."""

    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    def _structured(self, schema: type[T], system: str, user: str) -> T:
        runnable = self._llm.with_structured_output(schema).with_retry(stop_after_attempt=3)
        result = runnable.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        if not isinstance(result, schema):  # some providers return dicts
            result = schema.model_validate(result)
        return result


class UnavailableAnalyst(PromptAnalyst):
    """Placeholder used in host mode so non-LLM features keep working and LLM steps fail clearly."""

    def _structured(self, schema: type[T], system: str, user: str) -> T:
        raise LLMUnavailableError()
