"""Support check: does a quote show the experience the requirement asks for?

``evidence.py`` checks that a quote is really in the resume. That is not enough: "calculated billing for
Kubernetes clusters" can be a real quote and still say nothing about operating Kubernetes. So a second,
separate LLM call judges the quotes behind every high rating (level 4-5) without seeing the rating. The
consequence is fixed here in code: if no quote passes, the level drops to at most 2.
"""

from __future__ import annotations

from dataclasses import dataclass

from talent_agent.domain.levels import MET_LEVEL, experience_label, lowered
from talent_agent.domain.schemas import (
    JobRequirements,
    QuoteCheck,
    Requirement,
    RequirementAssessment,
)

UNSUPPORTED_LEVEL = 2


@dataclass(frozen=True)
class SupportItem:
    quote_id: str
    requirement: Requirement
    quote: str
    section: str | None = None


def _quote_id(requirement_id: str, index: int) -> str:
    return f"{requirement_id}-Q{index + 1}"


def _is_high(a: RequirementAssessment) -> bool:
    return a.level is not None and a.level >= MET_LEVEL


def quotes_to_check(job: JobRequirements, assessments: list[RequirementAssessment]) -> list[SupportItem]:
    """Quotes that were found in the resume and stand behind a level 4-5 rating."""
    requirements = {r.id: r for r in job.requirements}
    return [
        SupportItem(_quote_id(a.requirement_id, i), requirements[a.requirement_id], e.quote, e.section)
        for a in assessments
        if _is_high(a) and a.requirement_id in requirements
        for i, e in enumerate(a.evidence)
        if e.verified
    ]


def apply_support(
    job: JobRequirements, assessments: list[RequirementAssessment], checks: list[QuoteCheck]
) -> list[RequirementAssessment]:
    """Record each verdict; lower a level 4-5 rating to 2 when none of its quotes shows the experience."""
    requirements = {r.id: r for r in job.requirements}
    verdicts = {c.quote_id: c for c in checks}
    out = []
    for a in assessments:
        if not _is_high(a) or a.requirement_id not in requirements:
            out.append(a)
            continue
        evidence = []
        for i, e in enumerate(a.evidence):
            verdict = verdicts.get(_quote_id(a.requirement_id, i)) if e.verified else None
            if verdict:
                e = e.model_copy(update={"supports": verdict.supports, "support_note": verdict.reason})
            evidence.append(e)
        if any(e.supports for e in evidence):
            out.append(a.model_copy(update={"evidence": evidence}))
            continue
        wanted = experience_label(requirements[a.requirement_id]) or "what the job asks for"
        flag = f"The evidence does not show {wanted}: lowered from level {a.level} to {UNSUPPORTED_LEVEL}."
        out.append(lowered(a, UNSUPPORTED_LEVEL, evidence=evidence, flag=flag))
    return out
