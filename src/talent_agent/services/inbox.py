"""Folder-based screening ("inbox"): one folder per role, evaluated automatically.

Layout under INBOX_DIR (default ``my_inputs/``)::

    <role-folder>/
        job.md  (or job.txt)      the job description
        resumes/                  .pdf, .docx, .txt, .md

``refresh()`` scans every role folder and fingerprints its inputs (job description, every resume file,
and the settings that change results). A role whose fingerprint matches the report saved under
REPORTS_DIR (default ``reports/``) is served from disk with no LLM calls. New or changed roles are
evaluated one at a time on a background thread, and their reports are saved for the next start.

Only folders and files inside INBOX_DIR are read. Role names coming from the API are looked up in the
scanned list and never used to build paths, so nothing outside the inbox can be reached.

Closing a role moves its folder to ``INBOX_DIR/_closed/<archive-id>/`` and its reports to
``REPORTS_DIR/_closed/<archive-id>/`` (with ``closure.json``: why, who was hired, keep-until date).
Folders starting with ``_`` are never scanned, so a closed role is not evaluated again. Reopening moves
both back. Nothing is deleted.

Roles can also come from an Amazon S3 bucket (``sources/s3.py``, read-only), next to the local ones. For an
S3 role, closing moves only its reports to the archive and records it as closed (the bucket is unchanged);
the role is skipped until it is reopened. If a local and an S3 role share a name, the local one is used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from talent_agent.domain.schemas import CandidateAssessment, EvaluationReport, utcnow
from talent_agent.graph import ResumeInput, ReusePlan
from talent_agent.graph.nodes import ASSESSMENT_FAILED
from talent_agent.ingestion.pipeline import parse_resume
from talent_agent.llm.prompts import PROMPT_VERSION
from talent_agent.matching import flag_duplicates, interview_shortlist
from talent_agent.services.evaluation import EvaluationService
from talent_agent.services.report import render_markdown
from talent_agent.sources.base import JOB_FILES, RESUMES_DIR, InputFile, RoleFolder, SourceKind
from talent_agent.sources.base import ROLE_NAME as _ROLE_NAME
from talent_agent.sources.local import job_file as _job_file
from talent_agent.sources.local import resume_files as _resume_files
from talent_agent.sources.local import scan as _scan_local
from talent_agent.sources.s3 import S3RoleSource
from talent_agent.storage.base import Store

# Re-exported for services/upcoming.py
__all__ = ["JOB_FILES", "RESUMES_DIR", "_ROLE_NAME", "_job_file", "_resume_files"]

logger = logging.getLogger(__name__)

FINGERPRINT_VERSION = "2"
# Bumped when the way contact details are read changes: saved reports then re-read them once (no AI).
# 2: duplicate detection; 3: phone numbers in any grouping (e.g. "+91 98450 00107").
CONTACTS_VERSION = 3
CLOSED_DIR = "_closed"  # starts with "_", so the role scan never picks it up
CLOSURE_FILE = "closure.json"
CloseReason = Literal["filled", "cancelled", "on_hold"]

RoleState = Literal["up_to_date", "queued", "evaluating", "failed", "missing_job", "no_resumes", "needs_llm"]


class RoleStatus(BaseModel):
    role: str
    title: str
    status: RoleState
    resume_count: int = 0
    evaluation_id: str | None = None
    stale: bool = False  # True while showing an older report for a role that is being re-evaluated
    error: str | None = None
    updated_at: datetime | None = None
    source: SourceKind = "local"  # where its job description and resumes are read from


class ClosedRole(BaseModel):
    archive_id: str
    role: str
    title: str
    reason: CloseReason
    hired_candidate_id: str | None = None
    hired_candidate_name: str | None = None
    note: str = ""
    closed_by: str = ""
    closed_at: datetime
    keep_until: datetime  # end of the retention period
    resume_count: int = 0
    evaluation_id: str | None = None
    past_retention: bool = False  # worked out when listed
    source: SourceKind = "local"  # an S3 role's files stay in the bucket while it is closed


class RoleBusyError(Exception):
    """The role is queued or being evaluated."""


@dataclass
class _RoleInputs:
    job_text: str
    resumes: list[ResumeInput]
    fingerprint: str
    base: str  # job, settings and prompts only
    hashes: dict[str, str]  # resume filename -> content hash


class RoleInbox:
    def __init__(
        self,
        evaluations: EvaluationService,
        store: Store,
        inbox_dir: str | Path,
        reports_dir: str | Path,
        settings_fingerprint: str = "",
        retention_days: int = 183,
        s3: S3RoleSource | None = None,
    ):
        self.evaluations = evaluations
        self.store = store
        self.inbox_dir = Path(inbox_dir)
        self.reports_dir = Path(reports_dir)
        self.settings_fingerprint = settings_fingerprint
        self.retention_days = retention_days
        self.s3 = s3
        self._lock = threading.RLock()
        self._roles: dict[str, RoleStatus] = {}
        self._paths: dict[str, RoleFolder] = {}
        self._queue: deque[str] = deque()
        self._worker: threading.Thread | None = None

    # ------------------------------------------------------------------ queries

    def list_roles(self) -> list[RoleStatus]:
        with self._lock:
            return [self._status_copy(r) for r in sorted(self._roles.values(), key=lambda r: r.title.lower())]

    def get_role(self, role: str) -> RoleStatus | None:
        with self._lock:
            status = self._roles.get(role)
            return self._status_copy(status) if status else None

    def _status_copy(self, status: RoleStatus) -> RoleStatus:
        folder = self._paths.get(status.role)
        return status.model_copy(update={"source": folder.source if folder else status.source})

    def job_text(self, role: str) -> str | None:
        with self._lock:
            folder = self._paths.get(role)
        job_file = folder.job_file() if folder else None
        return _read_text(job_file) if job_file else None

    def resume_text(self, evaluation_id: str, filename: str) -> str | None:
        """Text of a resume in the role whose current report is ``evaluation_id``. Only files the
        role folder lists are read; the name is matched, never used as a path."""
        with self._lock:
            role = next((r.role for r in self._roles.values() if r.evaluation_id == evaluation_id), None)
            folder = self._paths.get(role) if role else None
        if folder is None:
            return None
        for f in folder.resume_files():
            if f.name == filename:
                return parse_resume(f.name, f.read_bytes()).text
        return None

    # ------------------------------------------------------------ close & reopen

    def close_role(
        self,
        role: str,
        reason: CloseReason,
        hired_candidate_id: str | None = None,
        note: str = "",
        closed_by: str = "",
    ) -> ClosedRole:
        """Archives a role: its folder and reports move under ``_closed``. Nothing is deleted."""
        with self._lock:
            status, folder = self._roles.get(role), self._paths.get(role)
            if status is None or folder is None:
                raise KeyError(role)
            if status.status in ("queued", "evaluating"):
                raise RoleBusyError("The role is being evaluated. Close it when the evaluation has finished.")
            inbox_root = self.inbox_dir.resolve()
            local = folder.source == "local"
            path = folder.path if local else None  # an S3 role's files stay in the bucket
            if local and (path.parent != inbox_root or path.is_symlink()):
                raise ValueError("Only role folders directly inside the inbox can be closed.")
            hired_name = None
            if hired_candidate_id:
                report = self.store.get_report(status.evaluation_id) if status.evaluation_id else None
                hired = next(
                    (
                        a
                        for a in (report.comparison.ranking if report else [])
                        if a.candidate_id == hired_candidate_id
                    ),
                    None,
                )
                if hired is None:
                    raise ValueError("The hired candidate is not in this role's ranking.")
                hired_name = hired.candidate_name

            now = utcnow()
            archive_id = f"{role}-{now:%Y%m%d-%H%M%S}"
            inbox_archive = inbox_root / CLOSED_DIR / archive_id
            reports_archive = self.reports_dir.resolve() / CLOSED_DIR / archive_id
            if (local and inbox_archive.exists()) or reports_archive.exists():
                raise FileExistsError("An archive with this name already exists. Try again in a second.")
            report_folder = self._report_folder(role)
            reports_archive.parent.mkdir(parents=True, exist_ok=True)
            if local:
                inbox_archive.parent.mkdir(parents=True, exist_ok=True)
                path.rename(inbox_archive)
            try:
                if report_folder.is_dir() and not report_folder.is_symlink():
                    report_folder.rename(reports_archive)
                else:
                    reports_archive.mkdir()
            except OSError:
                if local:
                    inbox_archive.rename(path)  # undo, so the role is not left half-closed
                raise
            closed = ClosedRole(
                archive_id=archive_id,
                role=role,
                title=status.title,
                reason=reason,
                hired_candidate_id=hired_candidate_id or None,
                hired_candidate_name=hired_name,
                note=note.strip(),
                closed_by=closed_by.strip(),
                closed_at=now,
                keep_until=now + timedelta(days=self.retention_days),
                resume_count=status.resume_count,
                evaluation_id=status.evaluation_id,
                source=folder.source,
            )
            _write_atomic(reports_archive / CLOSURE_FILE, closed.model_dump_json(indent=2))
            self._roles.pop(role, None)
            self._paths.pop(role, None)
            logger.info("Inbox: role '%s' closed (%s), archived as '%s'", role, reason, archive_id)
            return closed

    def list_closed(self) -> list[ClosedRole]:
        """Closed roles, newest first. Their saved reports are made viewable again (read-only)."""
        root = self.reports_dir / CLOSED_DIR
        if not root.is_dir():
            return []
        now = utcnow()
        closed = []
        for entry in root.iterdir():
            path = entry / CLOSURE_FILE
            if entry.is_symlink() or not entry.is_dir() or not path.is_file():
                continue
            try:
                item = ClosedRole.model_validate_json(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if item.archive_id != entry.name:
                continue
            item.past_retention = now > item.keep_until
            self._restore_closed_report(entry, item)
            closed.append(item)
        return sorted(closed, key=lambda c: c.closed_at, reverse=True)

    def reopen_role(self, archive_id: str) -> ClosedRole:
        """Moves a closed role back to the inbox and its reports back to REPORTS_DIR."""
        with self._lock:
            closed = next((c for c in self.list_closed() if c.archive_id == archive_id), None)
            if closed is None:  # only archives that are listed, never a path from the request
                raise KeyError(archive_id)
            inbox_root, reports_root = self.inbox_dir.resolve(), self.reports_dir.resolve()
            source = inbox_root / CLOSED_DIR / archive_id
            target = inbox_root / closed.role
            report_source = reports_root / CLOSED_DIR / archive_id
            report_target = reports_root / closed.role
            local = closed.source == "local"  # an S3 role's files never left the bucket
            if local and not source.is_dir():
                raise FileNotFoundError("The archived role folder is missing.")
            if (local and target.exists()) or closed.role in self._roles or report_target.exists():
                raise FileExistsError(
                    f"A role named '{closed.role}' already exists. Rename one of them first."
                )
            if local:
                source.rename(target)
            history = report_source / f"closure-{closed.closed_at:%Y%m%d-%H%M%S}-reopened.json"
            (report_source / CLOSURE_FILE).rename(history)  # keeps a record that it was closed once
            report_source.rename(report_target)
            logger.info("Inbox: role '%s' reopened from '%s'", closed.role, archive_id)
        self.refresh()
        return closed

    def _restore_closed_report(self, folder: Path, closed: ClosedRole) -> None:
        if not closed.evaluation_id or self.store.get_report(closed.evaluation_id) is not None:
            return
        try:
            report = EvaluationReport.model_validate_json(
                (folder / "report.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return
        if report.evaluation_id == closed.evaluation_id:
            self.store.save_report(report)

    # ------------------------------------------------------------------ refresh

    def refresh(self) -> list[RoleStatus]:
        """Rescan the inbox: restore unchanged roles from disk, queue new or changed ones."""
        found = self._scan_role_folders()
        with self._lock:
            for gone in set(self._roles) - set(found):
                self._roles.pop(gone, None)
                self._paths.pop(gone, None)
            for role, folder in found.items():
                self._paths[role] = folder
                self._refresh_role(role, folder)
            self._start_worker_if_needed()
        return self.list_roles()

    def wait(self, timeout: float | None = None) -> None:
        """Block until queued evaluations finish (used by tests and scripts)."""
        worker = self._worker
        if worker:
            worker.join(timeout)

    def _refresh_role(self, role: str, folder: RoleFolder) -> None:
        current = self._roles.get(role)
        if current and current.status in ("queued", "evaluating"):
            return  # already being handled; a later refresh picks up further changes

        job_file = folder.job_file()
        resume_files = folder.resume_files()
        title = _title_from_job(job_file, role)
        if job_file is None:
            self._roles[role] = RoleStatus(role=role, title=title, status="missing_job")
            return
        if not resume_files:
            self._roles[role] = RoleStatus(role=role, title=title, status="no_resumes")
            return

        try:
            inputs = self._read_inputs(job_file, resume_files)
        except Exception as exc:  # unreadable file, too large, ...
            self._roles[role] = RoleStatus(role=role, title=title, status="failed", error=str(exc))
            return

        saved = self._load_saved(role)
        if saved and saved[0].get("fingerprint") == inputs.fingerprint:
            report = saved[1]
            if saved[0].get("contacts_version") != CONTACTS_VERSION:
                report = self._add_duplicate_check(role, inputs, report)
            self._roles[role] = RoleStatus(
                role=role,
                title=report.job.title or title,
                status="up_to_date",
                resume_count=len(inputs.resumes),
                evaluation_id=report.evaluation_id,
                updated_at=report.created_at,
            )
            return

        previous = saved[1] if saved else None
        status = RoleStatus(
            role=role,
            title=previous.job.title if previous else title,
            status="queued",
            resume_count=len(inputs.resumes),
            evaluation_id=previous.evaluation_id if previous else None,
            stale=previous is not None,
            updated_at=previous.created_at if previous else None,
        )
        if not self.evaluations.llm_available:
            status.status = "needs_llm"
            status.error = "No server-side AI model is configured (see LLM settings in .env)."
            self._roles[role] = status
            return
        self._roles[role] = status
        if role not in self._queue:
            self._queue.append(role)

    # ------------------------------------------------------------------- worker

    def _start_worker_if_needed(self) -> None:
        if self._queue and not (self._worker and self._worker.is_alive()):
            self._worker = threading.Thread(target=self._work, name="role-inbox", daemon=True)
            self._worker.start()

    def _work(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    return
                role = self._queue.popleft()
                folder = self._paths.get(role)
                if folder is None or role not in self._roles:
                    continue
                self._roles[role].status = "evaluating"
            self._evaluate(role, folder)

    def _evaluate(self, role: str, folder: RoleFolder) -> None:
        try:
            job_file = folder.job_file()
            resume_files = folder.resume_files()
            if job_file is None or not resume_files:
                raise FileNotFoundError("The job description or resumes were removed during evaluation.")
            inputs = self._read_inputs(job_file, resume_files)
            to_assess, reuse = self._reuse_plan(role, inputs)
            if reuse:
                logger.info(
                    "Inbox: role '%s': %d new or changed resume(s), %d reused",
                    role,
                    len(to_assess),
                    len(reuse.assessments),
                )
            else:
                logger.info("Inbox: evaluating role '%s' (%d resumes)", role, len(to_assess))
            report = self.evaluations.run(inputs.job_text, to_assess, reuse=reuse)
            incomplete = [e for e in report.errors if e.startswith(ASSESSMENT_FAILED)]
            if incomplete:
                # Never save or show a ranking that silently leaves candidates out
                raise RuntimeError("; ".join(incomplete) + ". Not saved: click Refresh to try again.")
            self._save(role, inputs, report)
            with self._lock:
                self._roles[role] = RoleStatus(
                    role=role,
                    title=report.job.title or role,
                    status="up_to_date",
                    resume_count=len(inputs.resumes),
                    evaluation_id=report.evaluation_id,
                    updated_at=report.created_at,
                )
            logger.info("Inbox: role '%s' done", role)
        except Exception as exc:
            logger.exception("Inbox: role '%s' failed", role)
            with self._lock:
                if role in self._roles:
                    self._roles[role].status = "failed"
                    self._roles[role].error = str(exc)

    # ----------------------------------------------------------- inputs & disk

    def _scan_role_folders(self) -> dict[str, RoleFolder]:
        roles: dict[str, RoleFolder] = dict(_scan_local(self.inbox_dir))
        if self.s3 is None:
            return roles
        try:
            remote = self.s3.scan()
        except Exception:  # no network, expired login, missing permission: keep the local roles working
            logger.exception("Inbox: could not list %s; showing local roles only", self.s3.label)
            with self._lock:  # keep what was listed before
                remote = {role: folder for role, folder in self._paths.items() if folder.source == "s3"}
        closed = {c.role for c in self.list_closed() if c.source == "s3"}
        for role, folder in remote.items():
            if role in closed:
                continue  # closed: its files stay in the bucket, but it is not evaluated
            if role in roles:
                logger.warning(
                    "Inbox: '%s' exists locally and in %s; using the local folder", role, self.s3.label
                )
                continue
            roles[role] = folder
        return roles

    def _read_inputs(self, job_file: InputFile, resume_files: list[InputFile]) -> _RoleInputs:
        job_bytes = job_file.read_bytes()
        resumes = [ResumeInput(filename=f.name, data=f.read_bytes()) for f in resume_files]
        self.evaluations.validate_resumes(resumes)
        job_text = job_bytes.decode("utf-8", errors="replace")
        if len(job_text.strip()) < 50:
            raise ValueError(f"{job_file.name} is too short to extract requirements (min 50 characters).")
        hashes = {r.filename: _sha256(r.data) for r in resumes}
        # "base": everything except the resumes. While it is unchanged, earlier assessments stay valid.
        base = _sha256(
            json.dumps(
                {
                    "version": FINGERPRINT_VERSION,
                    "prompts": PROMPT_VERSION,
                    "settings": self.settings_fingerprint,
                    "job": _sha256(job_bytes),
                },
                sort_keys=True,
            ).encode()
        )
        fingerprint = _sha256(json.dumps([base, sorted(hashes.items())]).encode())
        return _RoleInputs(
            job_text=job_text, resumes=resumes, fingerprint=fingerprint, base=base, hashes=hashes
        )

    def _reuse_plan(self, role: str, inputs: _RoleInputs) -> tuple[list[ResumeInput], ReusePlan | None]:
        """Which resumes need the AI. Only when the job, settings and prompts are unchanged; else all."""
        saved = self._load_saved(role)
        if not saved or saved[0].get("base") != inputs.base:
            return inputs.resumes, None
        manifest, report = saved
        saved_hash = manifest.get("resume_hashes", {})
        by_hash = {saved_hash[a.filename]: a for a in report.comparison.ranking if a.filename in saved_hash}
        reused, to_assess, seen = [], [], set()
        for resume in inputs.resumes:
            digest = inputs.hashes[resume.filename]
            if digest in seen:
                continue  # an identical copy of a file already listed counts once, as in a full evaluation
            seen.add(digest)
            earlier = by_hash.get(digest)
            if earlier is None:
                to_assess.append(resume)  # new, edited, or not assessed last time
            else:
                reused.append(_with_contacts(earlier, resume))
        kept = {a.candidate_id for a in reused}
        kits = [k for k in report.interview_kits if k.candidate_id is None or k.candidate_id in kept]
        return to_assess, ReusePlan(job=report.job, assessments=reused, interview_kits=kits)

    def _add_duplicate_check(
        self, role: str, inputs: _RoleInputs, report: EvaluationReport
    ) -> EvaluationReport:
        """Reports saved with older contact reading: re-read contacts, flag duplicates and keep interview
        questions only for the duplicate-aware shortlist. No AI; the report is saved again."""
        by_file = {r.filename: r for r in inputs.resumes}
        ranking = flag_duplicates(
            [
                _with_contacts(a, by_file[a.filename]) if a.filename in by_file else a
                for a in report.comparison.ranking
            ]
        )
        shortlist = {
            a.candidate_id for a in interview_shortlist(ranking, self.evaluations.config.interview_top_n)
        }
        kits = [k for k in report.interview_kits if k.candidate_id is None or k.candidate_id in shortlist]
        comparison = report.comparison.model_copy(update={"ranking": ranking})
        report = report.model_copy(update={"comparison": comparison, "interview_kits": kits})
        self.store.save_report(report)
        self._save(role, inputs, report)
        return report

    def _report_folder(self, role: str) -> Path:
        return self.reports_dir / role

    def _load_saved(self, role: str) -> tuple[dict, EvaluationReport] | None:
        folder = self._report_folder(role)
        try:
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            report = EvaluationReport.model_validate_json(
                (folder / "report.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None
        if self.store.get_report(report.evaluation_id) is None:
            self.store.save_report(report)  # make it visible to the API and UI again
        return manifest, report

    def _save(self, role: str, inputs: _RoleInputs, report: EvaluationReport) -> None:
        folder = self._report_folder(role)
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {
            "role": role,
            "fingerprint": inputs.fingerprint,
            "evaluation_id": report.evaluation_id,
            "saved_at": utcnow().isoformat(),
            "base": inputs.base,
            "resumes": [r.filename for r in inputs.resumes],
            "resume_hashes": inputs.hashes,
            "contacts_version": CONTACTS_VERSION,
        }
        _write_atomic(folder / "report.json", report.model_dump_json(indent=2))
        _write_atomic(folder / "report.md", render_markdown(report))
        _write_atomic(folder / "manifest.json", json.dumps(manifest, indent=2))


# --------------------------------------------------------------------- helpers


def _title_from_job(job_file: InputFile | None, fallback: str) -> str:
    """Before the LLM has read the job description, use its first line (or the folder name) as title."""
    if job_file is None:
        return fallback
    for line in _read_text(job_file).splitlines():
        cleaned = re.sub(r"^\s*#+\s*|\*\*", "", line).strip()
        cleaned = re.sub(r"^(job\s*title|title|role)\s*:\s*", "", cleaned, flags=re.I)
        if cleaned:
            return cleaned[:120]
    return fallback


def _read_text(path: InputFile) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def _with_contacts(assessment: CandidateAssessment, resume: ResumeInput) -> CandidateAssessment:
    """A reused result under the file's current name, with contact details read again from the resume
    itself (deterministic, no AI). Older reports may have none, or a phone number read incompletely."""
    contacts = parse_resume(resume.filename, resume.data).contacts
    return assessment.model_copy(
        update={
            "filename": resume.filename,
            "email": assessment.email or next(iter(contacts.get("emails", [])), None),
            "phone": next(iter(contacts.get("phones", [])), None) or assessment.phone,
        }
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
