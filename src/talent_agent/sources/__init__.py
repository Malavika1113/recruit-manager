"""Where role inputs come from: a local folder (default) and, optionally, an Amazon S3 bucket."""

from talent_agent.sources.base import JOB_FILES, RESUMES_DIR, ROLE_NAME, InputFile, RoleFolder, SourceKind
from talent_agent.sources.local import LocalRoleFolder
from talent_agent.sources.s3 import S3RoleSource

__all__ = [
    "JOB_FILES",
    "RESUMES_DIR",
    "ROLE_NAME",
    "InputFile",
    "LocalRoleFolder",
    "RoleFolder",
    "S3RoleSource",
    "SourceKind",
]
