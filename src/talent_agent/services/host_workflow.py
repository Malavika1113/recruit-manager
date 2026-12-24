"""Host-driven screening: the MCP client's own model does the reasoning, this server does everything else.

Used when the agent has no LLM of its own (no API key) and the client does not support MCP sampling,
e.g. Claude Code, Claude Desktop or GitHub Copilot with sampling disabled. The assistant drives a short
sequence of tool calls; every step it submits is schema-validated, and everything that needs no LLM
stays here and stays deterministic:

  start_screening          parse + index resumes (document intelligence, embeddings)
  submit_job_requirements  host extracts requirements from the JD          -> validated JobRequirements
  get_candidate_evidence   hybrid RAG evidence per requirement for one candidate
  submit_candidate_assessment  host judges evidence (+ optional profile)   -> quotes verified, scored
  get_ranking              deterministic ranking + requirement matrix
  finalize_screening       host adds narrative + interview kits            -> stored report
"""

from __future__ import annotations

import logging

from talent_agent.domain.schemas import (
    CandidateAssessment,
    CandidateProfile,
    ComparisonNarrative,
    InterviewKit,
    JobRequirements,
    MatchStatus,
    RequirementAssessmentBatch,
)
from talent_agent.graph import ResumeInput, WorkflowConfig
from talent_agent.ingestion import parse_resume
from talent_agent.ingestion.sections import guess_name
from talent_agent.llm import prompts
from talent_agent.matching import ScoringPolicy, interview_shortlist
from talent_agent.matching.pipeline import build_comparison, build_report, gather_evidence, score_candidate
from talent_agent.services.report import render_markdown
from talent_agent.storage.base import Store

logger = logging.getLogger(__name__)

STATUS_AWAITING_HOST = "awaiting_host"
MAX_RESUME_CHARS = 30_000
MAX_PASSAGE_CHARS = 700
PROVISIONAL_SUMMARY = "(provisional profile: not yet extracted)"


def is_provisional(profile: CandidateProfile) -> bool:
    return profile.summary == PROVISIONAL_SUMMARY


class HostWorkflowError(ValueError):
    """A host-driven step was called out of order or with inconsistent data."""


class HostWorkflow:
    def __init__(self, store: Store, config: WorkflowConfig, policy: ScoringPolicy | None = None):
        self.store = store
        self.config = config
        self.policy = policy or ScoringPolicy()

    # ------------------------------------------------------------------ helpers

    def _draft(self, evaluation_id: str) -> dict:
        draft = self.store.get_draft(evaluation_id)
        if draft is None:
            raise HostWorkflowError(
                f"No host-driven screening with id {evaluation_id}. Call start_screening first."
            )
        return draft

    def _job(self, draft: dict) -> JobRequirements:
        if not draft.get("job"):
            raise HostWorkflowError("Requirements not submitted yet. Call submit_job_requirements first.")
        return JobRequirements.model_validate(draft["job"])

    def _remaining(self, draft: dict) -> list[str]:
        return [c for c in draft["candidate_ids"] if c not in draft["assessments"]]

    # -------------------------------------------------------------------- steps

    def start(self, job_description: str, resumes: list[ResumeInput]) -> dict:
        if len(job_description.strip()) < 50:
            raise HostWorkflowError("The job description is too short (min 50 characters).")
        evaluation_id = self.store.create_evaluation(job_description)
        candidates, errors = [], []
        for resume in resumes:
            try:
                parsed = parse_resume(resume.filename, resume.data)
                if not parsed.text.strip():
                    errors.append(f"{resume.filename}: {'; '.join(parsed.warnings) or 'empty document'}")
                    continue
                record = self.store.find_candidate_by_hash(parsed.file_hash)
                if record is None:
                    contacts = parsed.contacts
                    provisional = CandidateProfile(
                        full_name=guess_name(parsed.text, parsed.filename),
                        email=(contacts.get("emails") or [None])[0],
                        phone=(contacts.get("phones") or [None])[0],
                        links=contacts.get("links", []),
                        summary=PROVISIONAL_SUMMARY,
                    )
                    record = self.store.save_candidate(parsed, provisional)
                if record.candidate_id not in {c["candidate_id"] for c in candidates}:
                    candidates.append(
                        {
                            "candidate_id": record.candidate_id,
                            "name": record.profile.full_name,
                            "filename": record.filename,
                            "profile_extracted": not is_provisional(record.profile),
                            "parse_warnings": record.parse_warnings,
                        }
                    )
            except Exception as exc:
                logger.exception("Failed to ingest %s", resume.filename)
                errors.append(f"{resume.filename}: {exc}")

        if not candidates:
            self.store.set_evaluation_status(evaluation_id, "failed", "; ".join(errors) or "No resumes")
            raise HostWorkflowError(f"No resume could be read. {'; '.join(errors)}")

        draft = {
            "job_description": job_description,
            "candidate_ids": [c["candidate_id"] for c in candidates],
            "job": None,
            "assessments": {},
            "errors": errors,
        }
        self.store.save_draft(evaluation_id, draft)
        self.store.set_evaluation_status(evaluation_id, STATUS_AWAITING_HOST)
        return {
            "evaluation_id": evaluation_id,
            "candidates": candidates,
            "errors": errors,
            "job_description": job_description,
            "guidelines": prompts.JOB_EXTRACTION_SYSTEM,
            "next_step": (
                "Extract the job requirements from job_description following the guidelines, then call "
                "submit_job_requirements(evaluation_id, job)."
            ),
        }

    def submit_requirements(self, evaluation_id: str, job: JobRequirements) -> dict:
        draft = self._draft(evaluation_id)
        if not job.requirements:
            raise HostWorkflowError("job.requirements is empty: extract at least one requirement.")
        ids = [r.id for r in job.requirements]
        if len(ids) != len(set(ids)):
            raise HostWorkflowError(f"Requirement ids must be unique, got {ids}.")
        draft["job"] = job.model_dump(mode="json")
        draft["assessments"] = {}  # requirements changed: earlier assessments are stale
        self.store.save_draft(evaluation_id, draft)
        return {
            "evaluation_id": evaluation_id,
            "requirements": len(ids),
            "must_have": sum(r.importance.value == "must_have" for r in job.requirements),
            "candidates_to_assess": draft["candidate_ids"],
            "next_step": (
                "For each candidate_id: call get_candidate_evidence(evaluation_id, candidate_id), judge the "
                "evidence, then call submit_candidate_assessment(...)."
            ),
        }

    def candidate_evidence(self, evaluation_id: str, candidate_id: str) -> dict:
        draft = self._draft(evaluation_id)
        job = self._job(draft)
        if candidate_id not in draft["candidate_ids"]:
            raise HostWorkflowError(f"{candidate_id} is not part of evaluation {evaluation_id}.")
        record = self.store.get_candidate(candidate_id)
        if record is None:
            raise HostWorkflowError(f"Candidate {candidate_id} not found.")
        evidence = gather_evidence(self.store, job, candidate_id, self.config.retrieval_top_k)
        text = self.store.get_candidate_text(candidate_id)
        needs_profile = is_provisional(record.profile)
        return {
            "evaluation_id": evaluation_id,
            "candidate_id": candidate_id,
            "filename": record.filename,
            "provisional_name": record.profile.full_name,
            "needs_profile": needs_profile,
            "resume_text": text[:MAX_RESUME_CHARS],
            "requirements": [
                {
                    "id": r.id,
                    "description": r.description,
                    "importance": r.importance.value,
                    "category": r.category.value,
                    "min_years": r.min_years,
                    "experience_type": r.experience_type.value if r.experience_type else None,
                    "subject": r.subject,
                    "accepted_activities": r.accepted_activities,
                    "excluded_activities": r.excluded_activities,
                    "retrieved_evidence": [
                        {"section": h.section, "passage": h.content[:MAX_PASSAGE_CHARS]}
                        for h in evidence[r.id]
                    ],
                }
                for r in job.requirements
            ],
            "guidelines": prompts.ASSESSMENT_SYSTEM
            + (
                "\n\nAlso extract the candidate profile:\n" + prompts.CANDIDATE_EXTRACTION_SYSTEM
                if needs_profile
                else ""
            ),
            "next_step": (
                "Assess every requirement (quotes must be copied verbatim from resume_text), then call "
                "submit_candidate_assessment(evaluation_id, candidate_id, assessment"
                + (", profile)." if needs_profile else ").")
            ),
        }

    def submit_assessment(
        self,
        evaluation_id: str,
        candidate_id: str,
        assessment: RequirementAssessmentBatch,
        profile: CandidateProfile | None = None,
    ) -> dict:
        draft = self._draft(evaluation_id)
        job = self._job(draft)
        if candidate_id not in draft["candidate_ids"]:
            raise HostWorkflowError(f"{candidate_id} is not part of evaluation {evaluation_id}.")
        if profile is not None:
            self.store.update_candidate_profile(candidate_id, profile)
        record = self.store.get_candidate(candidate_id)
        scored = score_candidate(self.store, job, record, assessment, self.policy)
        draft["assessments"][candidate_id] = scored.model_dump(mode="json")
        self.store.save_draft(evaluation_id, draft)

        submitted = {a.requirement_id for a in assessment.assessments}
        unverified = [
            {"requirement_id": a.requirement_id, "quote": e.quote}
            for a in scored.assessments
            for e in a.evidence
            if not e.verified
        ]
        remaining = self._remaining(draft)
        return {
            "candidate": scored.candidate_name,
            "score": scored.score,
            "must_have_coverage": scored.must_have_coverage,
            "recommendation": scored.recommendation.value,
            "missing_requirement_ids": [r.id for r in job.requirements if r.id not in submitted],
            "unverified_quotes": unverified,
            "downgraded": [
                a.requirement_id
                for a in scored.assessments
                if a.status == MatchStatus.partial and "Downgraded" in a.reasoning
            ],
            "remaining_candidates": remaining,
            "next_step": (
                "Assess the remaining candidates."
                if remaining
                else "All candidates assessed. Call get_ranking(evaluation_id)."
            )
            + (
                " Some quotes were not found verbatim in the resume; you may resubmit this candidate with "
                "exact quotes."
                if unverified
                else ""
            ),
        }

    def ranking(self, evaluation_id: str) -> dict:
        draft = self._draft(evaluation_id)
        job = self._job(draft)
        assessments = [CandidateAssessment.model_validate(a) for a in draft["assessments"].values()]
        if not assessments:
            raise HostWorkflowError("No candidate has been assessed yet.")
        comparison = build_comparison(job, assessments)
        shortlist = interview_shortlist(comparison.ranking, self.config.interview_top_n)
        return {
            "evaluation_id": evaluation_id,
            "not_yet_assessed": self._remaining(draft),
            "ranking": [
                {
                    "rank": a.rank,
                    "candidate_id": a.candidate_id,
                    "name": a.candidate_name,
                    "score": a.score,
                    "must_have_coverage": a.must_have_coverage,
                    "recommendation": a.recommendation.value,
                    "years_experience": a.years_experience,
                    "strengths": a.strengths,
                    "gaps": a.gaps,
                    "risks": a.risks,
                    "requirement_status": {x.requirement_id: x.status.value for x in a.assessments},
                    "requirement_level": {x.requirement_id: x.level for x in a.assessments},
                }
                for a in comparison.ranking
            ],
            "requirements": [
                {"id": r.id, "description": r.description, "importance": r.importance.value}
                for r in job.requirements
            ],
            "interview_kits_needed": [None] + [a.candidate_id for a in shortlist],
            "questions_per_candidate": self.config.questions_per_candidate,
            "role_questions": self.config.role_questions,
            "guidelines": prompts.COMPARISON_SYSTEM + "\n\n" + prompts.QUESTIONS_SYSTEM,
            "next_step": (
                "Write a comparison narrative (do not change scores or ranking) and interview kits: one "
                "role-level kit (candidate_id null) plus one per candidate_id in interview_kits_needed. "
                "Then call finalize_screening(evaluation_id, narrative, interview_kits)."
            ),
        }

    def finalize(
        self,
        evaluation_id: str,
        narrative: ComparisonNarrative | None = None,
        interview_kits: list[InterviewKit] | None = None,
    ) -> str:
        draft = self._draft(evaluation_id)
        job = self._job(draft)
        assessments = [CandidateAssessment.model_validate(a) for a in draft["assessments"].values()]
        if not assessments:
            raise HostWorkflowError("No candidate has been assessed yet.")
        comparison = build_comparison(job, assessments)
        if narrative:
            comparison = comparison.model_copy(update={"narrative": narrative})

        errors = list(draft.get("errors", []))
        names = {a.candidate_id: a.candidate_name for a in comparison.ranking}
        kits = []
        for kit in interview_kits or []:
            if kit.candidate_id is not None and kit.candidate_id not in names:
                errors.append(f"Ignored interview kit for unknown candidate_id {kit.candidate_id}.")
                continue
            if kit.candidate_id:
                kit = kit.model_copy(update={"candidate_name": names[kit.candidate_id]})
            kits.append(kit)
        errors += [f"Not assessed: {cid}" for cid in self._remaining(draft)]

        report = build_report(evaluation_id, job, comparison, kits, errors)
        self.store.save_report(report)
        return render_markdown(report)
