"""Upcoming roles: job descriptions saved ahead of time, with a planned start date.

They live in ``INBOX_DIR/_upcoming/<role>/`` (``job.md``, optional ``resumes/``, and ``plan.json``
with the planned start date). Folders starting with ``_`` are never scanned, so an upcoming role is
not evaluated. Activating it moves the folder into the inbox, where it becomes an open role.

Nothing activates by itself: the planned date is a reminder (roles on or past it are shown as due).
Role names from the API are checked against a strict pattern and looked up among the listed folders,
so nothing outside the inbox can be reached.
"""

from __future__ import annotations

import logging
import threading
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from talent_agent.domain.schemas import utcnow
from talent_agent.services.inbox import (
    _ROLE_NAME,
    JOB_FILES,
    RoleInbox,
    RoleStatus,
    _job_file,
    _read_text,
    _resume_files,
    _title_from_job,
    _write_atomic,
)

logger = logging.getLogger(__name__)

UPCOMING_DIR = "_upcoming"  # starts with "_", so the role scan never picks it up
PLAN_FILE = "plan.json"
MIN_JOB_CHARS = 50
MAX_JOB_CHARS = 50_000


class RolePlan(BaseModel):
    planned_start: date | None = None
    note: str = Field(default="", max_length=500)
    created_by: str = Field(default="", max_length=100)
    created_at: datetime | None = None


class UpcomingRole(RolePlan):
    role: str
    title: str
    has_job: bool = False
    resume_count: int = 0
    due: bool = False  # the planned start date is today or has passed (worked out when listed)


class UpcomingRoles:
    def __init__(self, inbox: RoleInbox):
        self.inbox = inbox
        self._lock = threading.Lock()

    @property
    def root(self) -> Path:
        return self.inbox.inbox_dir.resolve() / UPCOMING_DIR

    # ------------------------------------------------------------------ queries

    def list_all(self, today: date | None = None) -> list[UpcomingRole]:
        """Upcoming roles, soonest planned start first (roles without a date last)."""
        today = today or date.today()
        if not self.root.is_dir():
            return []
        roles = [self._describe(f, today) for f in self._folders().values()]
        return sorted(
            roles, key=lambda r: (r.planned_start is None, r.planned_start or date.max, r.title.lower())
        )

    def get(self, role: str, today: date | None = None) -> UpcomingRole | None:
        folder = self._folders().get(role)
        return self._describe(folder, today or date.today()) if folder else None

    def job_text(self, role: str) -> str | None:
        folder = self._folders().get(role)
        job = _job_file(folder) if folder else None
        return _read_text(job) if job else None

    # ------------------------------------------------------------------ changes

    def create(
        self,
        role: str,
        job_description: str,
        planned_start: date | None,
        note: str = "",
        created_by: str = "",
    ) -> UpcomingRole:
        """Saves a new upcoming role. ``role`` becomes its folder name."""
        role = role.strip()
        if not _ROLE_NAME.match(role):
            raise ValueError(
                "Use letters, numbers, spaces, '-', '_' or '.', starting with a letter or number (max 100)."
            )
        text = job_description.strip()
        if not MIN_JOB_CHARS <= len(text) <= MAX_JOB_CHARS:
            raise ValueError(f"The job description must be {MIN_JOB_CHARS} to {MAX_JOB_CHARS} characters.")
        with self._lock:
            inbox_root = self.inbox.inbox_dir.resolve()
            folder = self.root / role
            if (inbox_root / role).exists() or folder.exists() or self.inbox.get_role(role) is not None:
                raise FileExistsError(f"A role named '{role}' already exists.")  # also an S3 role
            (folder / "resumes").mkdir(parents=True)
            _write_atomic(folder / JOB_FILES[0], text + "\n")
            plan = RolePlan(
                planned_start=planned_start,
                note=note.strip(),
                created_by=created_by.strip(),
                created_at=utcnow(),
            )
            _write_atomic(folder / PLAN_FILE, plan.model_dump_json(indent=2))
            logger.info("Upcoming: role '%s' saved (planned start %s)", role, planned_start)
            return self._describe(folder, date.today())

    def update_plan(self, role: str, planned_start: date | None, note: str | None = None) -> UpcomingRole:
        with self._lock:
            folder = self._folders().get(role)
            if folder is None:
                raise KeyError(role)
            plan = _read_plan(folder)
            plan.planned_start = planned_start
            if note is not None:
                plan.note = note.strip()
            _write_atomic(folder / PLAN_FILE, plan.model_dump_json(indent=2))
            return self._describe(folder, date.today())

    def activate(self, role: str) -> RoleStatus | None:
        """Moves the role into the inbox: it becomes an open role. If it has resumes, they are evaluated."""
        with self._lock:
            folder = self._folders().get(role)  # only listed folders, never a path from the request
            if folder is None:
                raise KeyError(role)
            if _job_file(folder) is None:
                raise ValueError("Add a job description (job.md or job.txt) before activating this role.")
            target = self.inbox.inbox_dir.resolve() / role
            if target.exists() or self.inbox.get_role(role) is not None:  # also an open S3 role
                raise FileExistsError(
                    f"An open role named '{role}' already exists. Rename one of them first."
                )
            folder.rename(target)
            logger.info("Upcoming: role '%s' activated", role)
        self.inbox.refresh()
        return self.inbox.get_role(role)

    # ------------------------------------------------------------------ helpers

    def _folders(self) -> dict[str, Path]:
        root = self.root
        if not root.is_dir() or root.is_symlink():
            return {}
        return {
            entry.name: entry
            for entry in sorted(root.iterdir())
            if entry.is_dir() and not entry.is_symlink() and _ROLE_NAME.match(entry.name)
        }

    @staticmethod
    def _describe(folder: Path, today: date) -> UpcomingRole:
        plan = _read_plan(folder)
        job = _job_file(folder)
        return UpcomingRole(
            **plan.model_dump(),
            role=folder.name,
            title=_title_from_job(job, folder.name),
            has_job=job is not None,
            resume_count=len(_resume_files(folder)),
            due=plan.planned_start is not None and plan.planned_start <= today,
        )


def _read_plan(folder: Path) -> RolePlan:
    """The saved plan; a folder added by hand (no plan.json) simply has no date yet."""
    path = folder / PLAN_FILE
    if not path.is_file() or path.is_symlink():
        return RolePlan()
    try:
        return RolePlan.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return RolePlan()
