"""Use-case layer: run evaluations, query results, search resumes, render reports."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from talent_agent.domain.schemas import EvaluationReport, InterviewKit, SearchHit
from talent_agent.graph import ResumeInput, ReusePlan, WorkflowConfig, build_workflow
from talent_agent.ingestion.loaders import SUPPORTED_EXTENSIONS
from talent_agent.llm.analyst import Analyst, LLMUnavailableError, UnavailableAnalyst
from talent_agent.services.report import render_markdown
from talent_agent.storage.base import EvaluationSummary, Store

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, dict], None]
MAX_FILE_BYTES = 10 * 1024 * 1024


class EvaluationService:
    def __init__(self, store: Store, analyst: Analyst, config: WorkflowConfig):
        self.store = store
        self.analyst = analyst
        self.config = config
        self.graph = build_workflow(analyst, store, config)

    # ------------------------------------------------------------------ inputs

    @staticmethod
    def resumes_from_paths(paths: list[str | Path]) -> list[ResumeInput]:
        """Expand files and directories into resume inputs (directories: supported files, non-recursive)."""
        files: list[Path] = []
        for raw in paths:
            p = Path(raw).expanduser()
            if p.is_dir():
                files.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS))
            elif p.is_file():
                files.append(p)
            else:
                raise FileNotFoundError(f"Resume path not found: {p}")
        return [ResumeInput(filename=f.name, data=f.read_bytes()) for f in files]

    @staticmethod
    def resumes_from_texts(items: list[dict]) -> list[ResumeInput]:
        """items: [{"name": "jane_doe", "text": "..."}] -> treated as plain-text resumes."""
        out = []
        for i, item in enumerate(items, start=1):
            name = Path(str(item.get("name") or f"resume_{i}")).stem
            out.append(ResumeInput(filename=f"{name}.txt", data=str(item["text"]).encode("utf-8")))
        return out

    @staticmethod
    def validate_resumes(resumes: list[ResumeInput]) -> None:
        for r in resumes:
            if Path(r.filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"{r.filename}: unsupported type. Use one of {sorted(SUPPORTED_EXTENSIONS)}")
            if len(r.data) > MAX_FILE_BYTES:
                raise ValueError(f"{r.filename}: larger than {MAX_FILE_BYTES // 1024 // 1024} MB")

    # --------------------------------------------------------------- execution

    @property
    def llm_available(self) -> bool:
        return not isinstance(self.analyst, UnavailableAnalyst)

    def ensure_llm(self) -> None:
        if not self.llm_available:
            raise LLMUnavailableError()

    def create(self, job_description: str) -> str:
        if len(job_description.strip()) < 50:
            raise ValueError("The job description is too short to extract requirements (min 50 characters).")
        return self.store.create_evaluation(job_description)

    def run(
        self,
        job_description: str,
        resumes: list[ResumeInput],
        evaluation_id: str | None = None,
        on_progress: ProgressCallback | None = None,
        reuse: ReusePlan | None = None,
    ) -> EvaluationReport:
        """Evaluate ``resumes``. With ``reuse``, they are only the new ones: earlier candidates keep their
        assessment and the job is not extracted again; ranking, comparison and missing kits are redone."""
        self.ensure_llm()
        self.validate_resumes(resumes)
        evaluation_id = evaluation_id or self.create(job_description)
        self.store.set_evaluation_status(evaluation_id, "running")
        state = {"evaluation_id": evaluation_id, "job_description": job_description, "resumes": resumes}
        if reuse is not None:
            state.update(
                job=reuse.job, assessments=list(reuse.assessments), reused_kits=list(reuse.interview_kits)
            )
        config = {"max_concurrency": self.config.max_concurrency, "run_name": f"evaluation-{evaluation_id}"}
        try:
            final: dict = {}
            for chunk in self.graph.stream(state, config=config, stream_mode=["updates", "values"]):
                mode, payload = chunk
                if mode == "values":
                    final = payload
                elif on_progress:
                    for node, update in payload.items():
                        on_progress(node, update or {})
            report = final.get("report")
            if report is None:
                raise RuntimeError("Workflow finished without producing a report.")
            return report
        except Exception as exc:
            logger.exception("Evaluation %s failed", evaluation_id)
            self.store.set_evaluation_status(evaluation_id, "failed", str(exc))
            raise

    def run_safely(self, job_description: str, resumes: list[ResumeInput], evaluation_id: str) -> None:
        """For background tasks: failures are recorded on the evaluation instead of raised."""
        try:
            self.run(job_description, resumes, evaluation_id)
        except Exception:
            pass

    # ---------------------------------------------------------------- queries

    def get(self, evaluation_id: str) -> EvaluationReport | None:
        return self.store.get_report(evaluation_id)

    def status(self, evaluation_id: str) -> EvaluationSummary | None:
        return self.store.get_evaluation_summary(evaluation_id)

    def list_evaluations(self, limit: int = 50) -> list[EvaluationSummary]:
        return self.store.list_evaluations(limit)

    def markdown(self, evaluation_id: str) -> str | None:
        report = self.get(evaluation_id)
        return render_markdown(report) if report else None

    def search(self, query: str, k: int = 8, candidate_ids: list[str] | None = None) -> list[SearchHit]:
        return self.store.search(query, k=k, candidate_ids=candidate_ids)

    def questions_for_job(self, job_description: str, n: int = 8) -> InterviewKit:
        """Standalone: interview questions from a job description only (no resumes)."""
        self.ensure_llm()
        job = self.analyst.extract_job(job_description)
        return InterviewKit(questions=self.analyst.role_questions(job, n))
