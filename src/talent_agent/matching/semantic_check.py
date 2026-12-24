"""Meaning check: resumes that differ only in one line must be ranked by what that line *means*.

The sample role (``sample_data/semantic_check/``) asks for operational experience with a subject. Its
resumes are identical except for the line about that subject: from operating it down to only reporting
its costs. The check passes when the evidence levels fall in that order and an unrelated mention stays
at or below its ``max_level``. ``expected_level`` is shown for information; being one off is not a failure.

Offline: it only reads a report that was already produced; it calls no AI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from talent_agent.domain.schemas import EvaluationReport, Requirement


class SemanticStep(BaseModel):
    file: str
    label: str = Field(description="The line that differs, for display.")
    expected_level: int = Field(ge=0, le=5)
    max_level: int | None = Field(default=None, ge=0, le=5)
    than_next: Literal["higher", "same_or_higher"] = "higher"


class SemanticCheckConfig(BaseModel):
    description: str = ""
    requirement_contains: str = Field(description="Text that identifies the requirement under test.")
    steps: list[SemanticStep] = Field(min_length=2, description="Best match first.")


@dataclass
class StepResult:
    step: SemanticStep
    level: int | None = None
    score: float | None = None
    problems: list[str] = field(default_factory=list)


def check_semantics(
    report: EvaluationReport, config: SemanticCheckConfig
) -> tuple[Requirement, list[StepResult]]:
    text = config.requirement_contains.lower()
    found = [r for r in report.job.requirements if text in f"{r.subject} {r.description}".lower()]
    if len(found) != 1:
        raise ValueError(
            f"Expected one requirement about '{config.requirement_contains}' in the report, found {len(found)}."
        )
    requirement = found[0]
    by_file = {a.filename: a for a in report.comparison.ranking}
    results = []
    for step in config.steps:
        result = StepResult(step)
        results.append(result)
        candidate = by_file.get(step.file)
        if candidate is None:
            result.problems.append(f"{step.file} is not in the report")
            continue
        result.score = candidate.score
        result.level = next(
            (a.level for a in candidate.assessments if a.requirement_id == requirement.id), None
        )
        if result.level is None:
            result.problems.append("no level (unclear, or the report is from before levels)")
        elif step.max_level is not None and result.level > step.max_level:
            result.problems.append(f"level must be {step.max_level} or lower")
    for here, below in zip(results, results[1:], strict=False):
        if here.level is None or below.level is None:
            continue
        strict = here.step.than_next == "higher"
        if here.level < below.level or (strict and here.level == below.level):
            here.problems.append(f"must be {'above' if strict else 'at least'} the next line")
    return requirement, results
