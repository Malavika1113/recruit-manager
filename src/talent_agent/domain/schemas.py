"""Domain models.

Two families of models live here:

* **LLM output schemas** (``JobRequirements``, ``CandidateProfile``, ``RequirementAssessmentBatch``,
  ``ComparisonNarrative``, ``InterviewQuestionSet``) are passed to ``with_structured_output`` so the
  model must answer in a validated shape. Field descriptions double as extraction instructions.
* **Workflow records** (``ParsedResume``, ``CandidateRecord``, ``CandidateAssessment``,
  ``EvaluationReport`` ...) are produced by the pipeline and persisted / returned by the API.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, Field

__all__ = [
    "Importance",
    "RequirementCategory",
    "Requirement",
    "JobRequirements",
    "Experience",
    "Education",
    "CandidateProfile",
    "ResumeChunk",
    "ParsedResume",
    "CandidateRecord",
    "MatchStatus",
    "EvidenceQuote",
    "RequirementAssessment",
    "RequirementAssessmentBatch",
    "Recommendation",
    "CandidateAssessment",
    "ComparisonNarrative",
    "ComparisonReport",
    "QuestionCategory",
    "InterviewQuestion",
    "InterviewQuestionSet",
    "InterviewKit",
    "EvaluationReport",
    "SearchHit",
    "utcnow",
]


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- job


class Importance(str, Enum):
    must_have = "must_have"
    nice_to_have = "nice_to_have"


class RequirementCategory(str, Enum):
    skill = "skill"
    experience = "experience"
    education = "education"
    certification = "certification"
    domain = "domain"
    soft_skill = "soft_skill"
    other = "other"


class Requirement(BaseModel):
    id: str = Field(description="Short stable identifier, e.g. 'R1', 'R2' ... in order of appearance.")
    description: str = Field(
        description=(
            "One requirement per item listed in the posting, in its own words, "
            "e.g. '5+ years of Python in production'."
        )
    )
    category: RequirementCategory
    importance: Importance = Field(
        description="must_have if the posting says required/must/minimum; otherwise nice_to_have."
    )
    min_years: float | None = Field(
        default=None, description="Minimum years of experience if the requirement states one."
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="3-8 search keywords/synonyms used to find evidence in resumes.",
    )


class JobRequirements(BaseModel):
    title: str = Field(description="Job title.")
    seniority: str | None = Field(default=None, description="e.g. junior, mid, senior, staff, lead.")
    location: str | None = None
    summary: str = Field(description="Two-sentence summary of the role.")
    responsibilities: list[str] = Field(default_factory=list)
    requirements: list[Requirement] = Field(
        description="Every distinct requirement (skills, experience, education, certifications)."
    )


# --------------------------------------------------------------------- candidate


class Experience(BaseModel):
    title: str
    company: str | None = None
    start: str | None = Field(default=None, description="As written, e.g. 'Jan 2020' or '2020'.")
    end: str | None = Field(default=None, description="As written, or 'Present'.")
    duration_years: float | None = Field(default=None, description="Estimated duration in years.")
    highlights: list[str] = Field(
        default_factory=list, description="Key achievements, verbatim where possible."
    )
    technologies: list[str] = Field(default_factory=list)


class Education(BaseModel):
    degree: str | None = None
    field: str | None = None
    institution: str | None = None
    year: str | None = None


class CandidateProfile(BaseModel):
    full_name: str = Field(description="Candidate's name as written on the resume.")
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    links: list[str] = Field(default_factory=list, description="LinkedIn, GitHub, portfolio URLs.")
    headline: str | None = Field(default=None, description="Current title or one-line professional headline.")
    summary: str = Field(description="Neutral 2-3 sentence summary of the candidate's background.")
    total_years_experience: float | None = Field(
        default=None, description="Total professional experience in years, computed from the work history."
    )
    skills: list[str] = Field(default_factory=list, description="Normalised technical and domain skills.")
    soft_skills: list[str] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)


class ResumeChunk(BaseModel):
    section: str
    chunk_index: int
    content: str


class ParsedResume(BaseModel):
    """Output of the document-intelligence layer (no LLM involved)."""

    filename: str
    file_hash: str
    text: str
    page_count: int = 0
    sections: dict[str, str] = Field(default_factory=dict)
    chunks: list[ResumeChunk] = Field(default_factory=list)
    contacts: dict[str, list[str]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class CandidateRecord(BaseModel):
    candidate_id: str
    filename: str
    file_hash: str
    profile: CandidateProfile
    parse_warnings: list[str] = Field(default_factory=list)
    reused: bool = Field(default=False, description="True when the resume was already indexed.")


# ---------------------------------------------------------------------- matching


class MatchStatus(str, Enum):
    met = "met"
    partial = "partial"
    not_met = "not_met"
    unclear = "unclear"


class EvidenceQuote(BaseModel):
    quote: str = Field(description="Verbatim excerpt copied from the provided resume evidence.")
    section: str | None = None
    verified: bool = Field(
        default=False, description="Set by the system: True if the quote was found in the resume text."
    )


class RequirementAssessment(BaseModel):
    requirement_id: str
    status: MatchStatus
    confidence: float = Field(ge=0, le=1, description="0-1 confidence in the status.")
    evidence: list[EvidenceQuote] = Field(
        default_factory=list, description="0-3 verbatim quotes. Empty when nothing supports the requirement."
    )
    reasoning: str = Field(description="One or two sentences justifying the status.")


class RequirementAssessmentBatch(BaseModel):
    assessments: list[RequirementAssessment]
    strengths: list[str] = Field(default_factory=list, description="Top 3 strengths relative to this job.")
    gaps: list[str] = Field(default_factory=list, description="Most important missing or weak areas.")
    risks: list[str] = Field(
        default_factory=list,
        description="Things to verify: vague claims, job hopping, unexplained gaps, unverifiable metrics.",
    )


class Recommendation(str, Enum):
    strong_yes = "strong_yes"
    yes = "yes"
    maybe = "maybe"
    no = "no"


class DuplicateMatch(BaseModel):
    """Another resume in the same ranking that may belong to the same person."""

    candidate_id: str
    candidate_name: str
    filename: str
    reasons: list[str] = Field(description="What matched: email, phone and/or name.")


class CandidateAssessment(BaseModel):
    candidate_id: str
    candidate_name: str
    filename: str
    email: str | None = None
    phone: str | None = None
    score: float = Field(description="0-100 weighted requirement coverage.")
    must_have_coverage: float = Field(description="0-1 share of must-have requirements met (partial = 0.5).")
    recommendation: Recommendation
    rank: int | None = None
    years_experience: float | None = None
    assessments: list[RequirementAssessment]
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    evidence_verification_rate: float = Field(
        default=0.0, description="Share of quoted evidence that was found verbatim in the resume."
    )
    possible_duplicates: list[DuplicateMatch] = Field(
        default_factory=list,
        description="Other resumes in this ranking with the same email, phone or name. A person decides.",
    )


# -------------------------------------------------------------------- comparison


class ComparisonNarrative(BaseModel):
    executive_summary: str = Field(description="3-5 sentences comparing the shortlist for a hiring manager.")
    differentiators: list[str] = Field(
        default_factory=list, description="What separates the top candidates from each other."
    )
    hiring_considerations: list[str] = Field(
        default_factory=list, description="Open questions or trade-offs the hiring team should weigh."
    )


class ComparisonReport(BaseModel):
    ranking: list[CandidateAssessment]
    matrix: dict[str, dict[str, MatchStatus]] = Field(
        default_factory=dict, description="requirement_id -> candidate_id -> status"
    )
    narrative: ComparisonNarrative | None = None


# --------------------------------------------------------------------- interview


class QuestionCategory(str, Enum):
    technical = "technical"
    behavioral = "behavioral"
    gap_probe = "gap_probe"
    verification = "verification"
    situational = "situational"


class InterviewQuestion(BaseModel):
    question: str
    category: QuestionCategory
    requirement_ids: list[str] = Field(
        default_factory=list, description="Requirement ids this question tests."
    )
    rationale: str = Field(description="Why this question matters for this job/candidate.")
    strong_answer_signals: list[str] = Field(
        default_factory=list, description="What a strong answer would include."
    )
    difficulty: str = Field(default="medium", description="easy | medium | hard")


class InterviewQuestionSet(BaseModel):
    questions: list[InterviewQuestion]


class InterviewKit(BaseModel):
    candidate_id: str | None = Field(default=None, description="None for the generic, role-level kit.")
    candidate_name: str | None = None
    questions: list[InterviewQuestion]


# ------------------------------------------------------------------------ report


class EvaluationReport(BaseModel):
    evaluation_id: str
    created_at: datetime = Field(default_factory=utcnow)
    job: JobRequirements
    comparison: ComparisonReport
    interview_kits: list[InterviewKit] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Decision support only. Scores summarise documentary evidence in resumes and must be reviewed "
        "by a human. Do not use them as the sole basis for a hiring decision."
    )


class SearchHit(BaseModel):
    candidate_id: str
    candidate_name: str | None = None
    section: str
    content: str
    score: float
