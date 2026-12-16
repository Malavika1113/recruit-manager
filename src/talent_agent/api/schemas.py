"""Request/response models for the REST API."""

from __future__ import annotations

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


class QuestionsRequest(BaseModel):
    job_description: str = Field(min_length=50)
    n: int = Field(default=8, ge=1, le=30)
