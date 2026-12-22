"""Request/response models for the REST API."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from talent_agent.domain.schemas import EvaluationReport
from talent_agent.storage.base import EvaluationSummary


class TextResume(BaseModel):
    name: str = Field(description="Candidate or file name, e.g. 'jane_doe'.")
    text: str = Field(min_length=50, description="Full plain-text resume.")


class TextEvaluationRequest(BaseModel):
    job_description: str = Field(min_length=50)
    resumes: list[TextResume] = Field(min_length=1, max_length=50)
    wait: bool = Field(default=True, description="Block until the report is ready.")


class EvaluationAccepted(BaseModel):
    evaluation_id: str
    status: str
    status_url: str


class EvaluationResponse(BaseModel):
    summary: EvaluationSummary
    report: EvaluationReport | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=2)
    k: int = Field(default=8, ge=1, le=50)
    candidate_ids: list[str] | None = None


class ForwardRequest(BaseModel):
    reviewer: str = Field(
        min_length=1, max_length=100, description="Who should review, e.g. 'Priya, Engineering Manager'."
    )
    reason: str = Field(default="", max_length=1000)
    include_contacts: bool = Field(default=False, description="Include email, phone and links in the pack.")
    forwarded_by: str = Field(default="", max_length=100)


class CloseRoleRequest(BaseModel):
    reason: Literal["filled", "cancelled", "on_hold"]
    hired_candidate_id: str | None = Field(default=None, max_length=100)
    note: str = Field(default="", max_length=500)
    closed_by: str = Field(default="", max_length=100)


class UpcomingRoleRequest(BaseModel):
    role: str = Field(min_length=1, max_length=100, description="Folder name, e.g. 'data-engineer'.")
    job_description: str = Field(min_length=50, max_length=50_000)
    planned_start: date | None = Field(default=None, description="When hiring should start (a reminder).")
    note: str = Field(default="", max_length=500)
    created_by: str = Field(default="", max_length=100)


class RolePlanUpdate(BaseModel):
    planned_start: date | None = None
    note: str | None = Field(default=None, max_length=500)


class QuestionsRequest(BaseModel):
    job_description: str = Field(min_length=50)
    n: int = Field(default=8, ge=1, le=30)
