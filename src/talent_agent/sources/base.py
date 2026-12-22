"""Where role inputs come from.

A role is a folder-like place with a job description (``job.md`` or ``job.txt``) and a ``resumes/`` folder.
It can be a folder on this machine (``local.py``) or a prefix in an Amazon S3 bucket (``s3.py``). The rest
of the app only needs each file's name and contents, so it works the same for every source.
"""

from __future__ import annotations

import re
from typing import Literal, Protocol

JOB_FILES = ("job.md", "job.txt")
RESUMES_DIR = "resumes"
# Role names are shown in the UI and reused as folder names under REPORTS_DIR.
ROLE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,99}$")

SourceKind = Literal["local", "s3"]


class InputFile(Protocol):
    """A job description or resume: a name and its bytes (``pathlib.Path`` already fits)."""

    @property
    def name(self) -> str: ...

    def read_bytes(self) -> bytes: ...


class RoleFolder(Protocol):
    """One role's inputs."""

    source: SourceKind

    @property
    def name(self) -> str: ...

    def job_file(self) -> InputFile | None: ...

    def resume_files(self) -> list[InputFile]: ...


def is_resume_name(name: str, extensions: set[str] | frozenset[str]) -> bool:
    """Skips hidden files, Word lock files and unsupported types."""
    suffix = name[name.rfind(".") :].lower() if "." in name else ""
    return bool(name) and not name.startswith((".", "~$")) and suffix in extensions
