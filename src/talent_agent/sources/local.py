"""Role inputs from a folder on this machine (``INBOX_DIR``): the default source.

Only folders directly inside the inbox are used. Links pointing outside it are ignored, and files are
only read from a role's own folder and its ``resumes/`` folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from talent_agent.ingestion.loaders import SUPPORTED_EXTENSIONS
from talent_agent.sources.base import JOB_FILES, RESUMES_DIR, ROLE_NAME, is_resume_name


class LocalRoleFolder:
    source: Literal["local"] = "local"

    def __init__(self, path: Path):
        self.path = path

    @property
    def name(self) -> str:
        return self.path.name

    def job_file(self) -> Path | None:
        return job_file(self.path)

    def resume_files(self) -> list[Path]:
        return resume_files(self.path)


def scan(root: Path) -> dict[str, LocalRoleFolder]:
    """Role folders directly inside ``root``. Skips files, hidden or ``_`` folders and unusual names."""
    root = root.resolve()
    if not root.is_dir():
        return {}
    roles = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not ROLE_NAME.match(entry.name):
            continue
        if not entry.resolve().is_relative_to(root):
            continue  # a link pointing outside the inbox
        roles[entry.name] = LocalRoleFolder(entry.resolve())
    return roles


def job_file(folder: Path) -> Path | None:
    for name in JOB_FILES:
        candidate = folder / name
        if candidate.is_file() and candidate.resolve().is_relative_to(folder.resolve()):
            return candidate
    return None


def resume_files(folder: Path) -> list[Path]:
    resumes = folder / RESUMES_DIR
    if not resumes.is_dir():
        return []
    root = resumes.resolve()
    return [
        f
        for f in sorted(resumes.iterdir())
        if f.is_file() and is_resume_name(f.name, SUPPORTED_EXTENSIONS) and f.resolve().is_relative_to(root)
    ]
