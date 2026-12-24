"""Workflow nodes. Each node is a small, testable function with its dependencies injected."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial

from talent_agent.domain.schemas import CandidateRecord, InterviewKit, QuoteCheck
from talent_agent.graph.state import AssessTask, IngestTask, InterviewTask, WorkflowState
from talent_agent.ingestion import parse_resume
from talent_agent.llm.analyst import Analyst
from talent_agent.matching import ScoringPolicy, interview_shortlist
from talent_agent.matching.pipeline import build_comparison, build_report, gather_evidence, score_candidate
from talent_agent.storage.base import Store

logger = logging.getLogger(__name__)

# Errors starting with this mean a candidate could not be fully assessed. The folder screening
# (services/inbox.py) then marks the role as failed instead of saving an incomplete ranking.
ASSESSMENT_FAILED = "Assessment failed for"
ASSESS_ATTEMPTS = 2


class IncompleteAssessmentError(RuntimeError):
    pass


@dataclass
class WorkflowConfig:
    retrieval_top_k: int = 6
    support_check: bool = True  # a second LLM call per candidate, see matching/support.py
    interview_top_n: int = 3
    questions_per_candidate: int = 8
    role_questions: int = 6
    max_concurrency: int = 4


class Nodes:
    def __init__(
        self, analyst: Analyst, store: Store, config: WorkflowConfig, policy: ScoringPolicy | None = None
    ):
        self.analyst = analyst
        self.store = store
        self.config = config
        self.policy = policy or ScoringPolicy()

    # 1. Understand the job --------------------------------------------------------------
    def parse_job(self, state: WorkflowState) -> dict:
        if state.get("job"):  # reused from an earlier evaluation of the same job description
            return {}
        job = self.analyst.extract_job(state["job_description"])
        if not job.requirements:
            raise ValueError("No requirements could be extracted from the job description.")
        logger.info("Job parsed: %s (%d requirements)", job.title, len(job.requirements))
        return {"job": job}

    # 2. Document intelligence + extraction + indexing (one branch per resume) ------------
    def ingest_resume(self, task: IngestTask) -> dict:
        resume = task["resume"]
        try:
            parsed = parse_resume(resume.filename, resume.data)
            if not parsed.text.strip():
                return {"errors": [f"{resume.filename}: {'; '.join(parsed.warnings) or 'empty document'}"]}

            existing = self.store.find_candidate_by_hash(parsed.file_hash)
            if existing:
                logger.info("Reusing indexed resume %s", resume.filename)
                return {"candidates": [existing]}

            profile = self.analyst.extract_candidate(parsed)
            # Deterministic extraction backs up the LLM for contact fields
            if not profile.email and parsed.contacts.get("emails"):
                profile.email = parsed.contacts["emails"][0]
            if not profile.phone and parsed.contacts.get("phones"):
                profile.phone = parsed.contacts["phones"][0]
            profile.links = sorted(set(profile.links) | set(parsed.contacts.get("links", [])))

            record = self.store.save_candidate(parsed, profile)
            logger.info(
                "Indexed %s as %s (%d chunks)", resume.filename, profile.full_name, len(parsed.chunks)
            )
            return {"candidates": [record]}
        except Exception as exc:
            logger.exception("Failed to ingest %s", resume.filename)
            return {"errors": [f"{resume.filename}: {exc}"]}

    # 3. Evidence matching (one branch per candidate) -------------------------------------
    def assess_candidate(self, task: AssessTask) -> dict:
        job, candidate = task["job"], task["candidate"]
        try:
            evidence = gather_evidence(self.store, job, candidate.candidate_id, self.config.retrieval_top_k)
            batch = self._complete_assessment(job, candidate, evidence)
            checker = partial(self._complete_support, job, candidate) if self.config.support_check else None
            return {"assessments": [score_candidate(self.store, job, candidate, batch, self.policy, checker)]}
        except Exception as exc:
            logger.exception("Failed to assess %s", candidate.profile.full_name)
            return {"errors": [f"{ASSESSMENT_FAILED} {candidate.profile.full_name}: {exc}"]}

    def _complete_assessment(self, job, candidate, evidence):
        """Ask again if the model skipped requirements; never score a partly assessed candidate."""
        expected = {r.id for r in job.requirements}
        missing: list[str] = []
        for attempt in range(1, ASSESS_ATTEMPTS + 1):
            batch = self.analyst.assess(job, candidate.profile, evidence)
            missing = sorted(expected - {a.requirement_id for a in batch.assessments}, key=_req_order)
            if not missing:
                return batch
            logger.warning(
                "%s: no judgement for %s (attempt %d of %d)",
                candidate.profile.full_name,
                ", ".join(missing),
                attempt,
                ASSESS_ATTEMPTS,
            )
        raise IncompleteAssessmentError(
            f"the AI did not judge {len(missing)} of {len(expected)} requirements ({', '.join(missing)})"
        )

    def _complete_support(self, job, candidate, items) -> list[QuoteCheck]:
        """Ask again if a quote got no verdict; an unchecked quote must never look like a checked one."""
        expected = {i.quote_id for i in items}
        missing: list[str] = []
        for attempt in range(1, ASSESS_ATTEMPTS + 1):
            checks = self.analyst.check_support(job, items).checks
            missing = sorted(expected - {c.quote_id for c in checks})
            if not missing:
                return checks
            logger.warning(
                "%s: no support verdict for %s (attempt %d of %d)",
                candidate.profile.full_name,
                ", ".join(missing),
                attempt,
                ASSESS_ATTEMPTS,
            )
        raise IncompleteAssessmentError(
            f"the AI did not check {len(missing)} of {len(expected)} quotes ({', '.join(missing)})"
        )

    # 4. Deterministic scoring and ranking ------------------------------------------------
    def rank(self, state: WorkflowState) -> dict:
        return {"comparison": build_comparison(state["job"], state.get("assessments", []))}

    # 5. Narrative comparison --------------------------------------------------------------
    def compare(self, state: WorkflowState) -> dict:
        comparison = state["comparison"]
        if not comparison.ranking:
            return {}
        try:
            narrative = self.analyst.compare(state["job"], comparison.ranking)
            return {"comparison": comparison.model_copy(update={"narrative": narrative})}
        except Exception as exc:
            logger.exception("Comparison narrative failed")
            return {"errors": [f"Comparison narrative failed: {exc}"]}

    # 6. Interview kits (one branch per shortlisted candidate + one role-level kit) -------
    def interview_kit(self, task: InterviewTask) -> dict:
        job, assessment = task["job"], task["assessment"]
        try:
            if assessment is None:
                questions = self.analyst.role_questions(job, self.config.role_questions)
                return {"interview_kits": [InterviewKit(questions=questions)]}
            questions = self.analyst.candidate_questions(job, assessment, self.config.questions_per_candidate)
            return {
                "interview_kits": [
                    InterviewKit(
                        candidate_id=assessment.candidate_id,
                        candidate_name=assessment.candidate_name,
                        questions=questions,
                    )
                ]
            }
        except Exception as exc:
            who = assessment.candidate_name if assessment else "role-level kit"
            logger.exception("Interview question generation failed for %s", who)
            return {"errors": [f"Interview questions failed for {who}: {exc}"]}

    # 7. Assemble and persist --------------------------------------------------------------
    def finalize(self, state: WorkflowState) -> dict:
        comparison = state["comparison"]
        shortlist = {
            a.candidate_id for a in interview_shortlist(comparison.ranking, self.config.interview_top_n)
        }
        kits = [
            k
            for k in [*state.get("reused_kits", []), *state.get("interview_kits", [])]
            if k.candidate_id is None or k.candidate_id in shortlist  # drop kits of candidates who left
        ]
        report = build_report(state["evaluation_id"], state["job"], comparison, kits, state.get("errors", []))
        self.store.save_report(report)
        return {"report": report}


def unique_candidates(candidates: list[CandidateRecord]) -> list[CandidateRecord]:
    """The same file uploaded twice in one batch must only be assessed once."""
    return list({c.candidate_id: c for c in candidates}.values())


def _req_order(rid: str) -> tuple[int, str]:
    digits = "".join(ch for ch in rid if ch.isdigit())
    return (int(digits) if digits else 0, rid)
