"""Shared fixtures. Everything here runs offline: no API keys, no database, no model downloads."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from talent_agent.config import Settings
from talent_agent.domain.schemas import (
    CandidateAssessment,
    CandidateProfile,
    ComparisonNarrative,
    EvidenceQuote,
    Importance,
    InterviewQuestion,
    JobRequirements,
    MatchStatus,
    ParsedResume,
    QuestionCategory,
    QuoteCheck,
    Requirement,
    RequirementAssessment,
    RequirementAssessmentBatch,
    RequirementCategory,
    SearchHit,
    SupportCheckBatch,
)
from talent_agent.llm.embeddings import HashEmbedder
from talent_agent.storage.memory import InMemoryStore

SAMPLES = Path(__file__).resolve().parent.parent / "sample_data"


def _req(rid, desc, keywords, importance=Importance.must_have, category=RequirementCategory.skill):
    return Requirement(id=rid, description=desc, category=category, importance=importance, keywords=keywords)


SAMPLE_JOB = JobRequirements(
    title="Senior Backend Engineer",
    summary="Build Python services and event pipelines.",
    responsibilities=["Build APIs", "Operate Kubernetes services"],
    requirements=[
        _req(
            "R1", "Production Python with FastAPI, Django or Flask", ["python", "fastapi", "django", "flask"]
        ),
        _req("R2", "PostgreSQL schema design and query optimisation", ["postgresql", "indexes"]),
        _req("R3", "Docker and Kubernetes in production", ["kubernetes", "docker"]),
        _req("R4", "Event-driven systems with Kafka or RabbitMQ", ["kafka", "rabbitmq"]),
        _req("R5", "AWS experience", ["aws", "eks"], importance=Importance.nice_to_have),
        _req("R6", "Terraform", ["terraform"], importance=Importance.nice_to_have),
    ],
)


class FakeAnalyst:
    """Deterministic keyword-driven stand-in for the LLM. Quotes come verbatim from retrieved passages."""

    def __init__(self, job: JobRequirements = SAMPLE_JOB, fail_on: str | None = None):
        self.job = job
        self.fail_on = fail_on
        self.calls: list[str] = []

    def extract_job(self, job_description: str) -> JobRequirements:
        self.calls.append("extract_job")
        return self.job

    def extract_candidate(self, resume: ParsedResume) -> CandidateProfile:
        self.calls.append("extract_candidate")
        name = resume.text.strip().splitlines()[0].strip()
        if self.fail_on and self.fail_on in name:
            raise RuntimeError("simulated LLM failure")
        years = re.search(r"(\d+) years", resume.text)
        return CandidateProfile(
            full_name=name,
            summary="Fake summary.",
            total_years_experience=float(years.group(1)) if years else None,
            skills=sorted(set(re.findall(r"\b(Python|Kafka|Kubernetes|PostgreSQL|AWS)\b", resume.text))),
        )

    def assess(self, job, profile, evidence: dict[str, list[SearchHit]]) -> RequirementAssessmentBatch:
        self.calls.append("assess")
        out = []
        for req in job.requirements:
            quote = None
            for hit in evidence.get(req.id, []):
                for line in hit.content.splitlines():
                    if any(k in line.lower() for k in req.keywords):
                        quote = line.strip("- ").strip()
                        break
                if quote:
                    break
            out.append(
                RequirementAssessment(
                    requirement_id=req.id,
                    status=MatchStatus.met if quote else MatchStatus.not_met,
                    confidence=0.9 if quote else 0.7,
                    evidence=[EvidenceQuote(quote=quote)] if quote else [],
                    reasoning="keyword match" if quote else "no evidence",
                )
            )
        met = [a.requirement_id for a in out if a.status == MatchStatus.met]
        return RequirementAssessmentBatch(
            assessments=out, strengths=[f"Meets {', '.join(met)}"], gaps=[], risks=[]
        )

    def check_support(self, job, items) -> SupportCheckBatch:
        self.calls.append("check_support")
        return SupportCheckBatch(
            checks=[
                QuoteCheck(
                    quote_id=i.quote_id, supports="billing" not in i.quote.lower(), reason="fake verdict"
                )
                for i in items
            ]
        )

    def compare(self, job, ranking: list[CandidateAssessment]) -> ComparisonNarrative:
        self.calls.append("compare")
        return ComparisonNarrative(executive_summary=f"{ranking[0].candidate_name} leads.")

    def _questions(self, n: int, prefix: str) -> list[InterviewQuestion]:
        return [
            InterviewQuestion(
                question=f"{prefix} question {i}?",
                category=QuestionCategory.technical,
                requirement_ids=["R1"],
                rationale="test",
            )
            for i in range(n)
        ]

    def candidate_questions(self, job, assessment, n):
        self.calls.append("candidate_questions")
        return self._questions(n, assessment.candidate_name)

    def role_questions(self, job, n):
        self.calls.append("role_questions")
        return self._questions(n, "Role")


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        storage_backend="memory",
        embedding_provider="hash",
        embedding_dim=256,
        llm_provider="anthropic",
    )


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore(HashEmbedder(256))


@pytest.fixture
def fake_analyst() -> FakeAnalyst:
    return FakeAnalyst()


@pytest.fixture
def sample_resume_paths() -> list[Path]:
    return sorted((SAMPLES / "resumes").glob("*.txt"))


@pytest.fixture
def sample_job_text() -> str:
    return (SAMPLES / "job_descriptions" / "senior_backend_engineer.md").read_text(encoding="utf-8")
