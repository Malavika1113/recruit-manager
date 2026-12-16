"""Workflow state. List fields with ``operator.add`` reducers collect results from parallel branches."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel

from talent_agent.domain.schemas import (
    CandidateAssessment,
    CandidateRecord,
    ComparisonReport,
    EvaluationReport,
    InterviewKit,
    JobRequirements,
)


class ResumeInput(BaseModel):
    filename: str
    data: bytes


class WorkflowState(TypedDict, total=False):
    # inputs
    evaluation_id: str
    job_description: str
    resumes: list[ResumeInput]
    # intermediate results
    job: JobRequirements
    candidates: Annotated[list[CandidateRecord], operator.add]
    assessments: Annotated[list[CandidateAssessment], operator.add]
    comparison: ComparisonReport
    interview_kits: Annotated[list[InterviewKit], operator.add]
    errors: Annotated[list[str], operator.add]
    # output
    report: EvaluationReport


class IngestTask(TypedDict):
    resume: ResumeInput


class AssessTask(TypedDict):
    job: JobRequirements
    candidate: CandidateRecord


class InterviewTask(TypedDict):
    job: JobRequirements
    assessment: CandidateAssessment | None  # None -> role-level kit
