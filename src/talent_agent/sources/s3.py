"""Role inputs from an Amazon S3 bucket (read-only), used alongside the local inbox folder.

Layout under ``s3://<INBOX_S3_BUCKET>/<INBOX_S3_PREFIX>``, the same as a local inbox::

    <role>/job.md  (or job.txt)
    <role>/resumes/<file>.pdf | .docx | .txt | .md

Only reads: objects are listed and downloaded, never written or deleted. Closing an S3 role is recorded
locally (its reports move to the archive) and the role is skipped until reopened; the bucket is unchanged.

Sign-in uses the standard AWS credential chain on this machine (an AWS profile or SSO login, or the
instance/role credentials when deployed). Never put AWS keys in .env or the repository. A read-only policy
is enough: ``s3:ListBucket`` on the bucket (limited to the prefix) and ``s3:GetObject`` on the prefix.

Needs the ``boto3`` package, which is imported only when a bucket is configured.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Literal

from talent_agent.ingestion.loaders import SUPPORTED_EXTENSIONS
from talent_agent.sources.base import JOB_FILES, RESUMES_DIR, ROLE_NAME, is_resume_name

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "Reading resumes from S3 needs the boto3 package. Add it to this project's environment first "
    "(see 'Resumes from Amazon S3' in README.md)."
)


class S3File:
    """A job description or resume in the bucket. Its bytes are downloaded on first use."""

    def __init__(self, source: S3RoleSource, key: str, size: int, etag: str):
        self._source = source
        self.key = key
        self.size = size
        self.etag = etag

    @property
    def name(self) -> str:
        return self.key.rsplit("/", 1)[-1]

    def read_bytes(self) -> bytes:
        return self._source.download(self)


class S3RoleFolder:
    """One role in the bucket, as listed at the last refresh."""

    source: Literal["s3"] = "s3"

    def __init__(self, name: str, job: S3File | None, resumes: list[S3File]):
        self._name = name
        self._job = job
        self._resumes = resumes

    @property
    def name(self) -> str:
        return self._name

    def job_file(self) -> S3File | None:
        return self._job

    def resume_files(self) -> list[S3File]:
        return list(self._resumes)


class S3RoleSource:
    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        *,
        region: str | None = None,
        profile: str | None = None,
        endpoint_url: str | None = None,
        max_file_bytes: int,
        client: Any = None,
    ):
        if not bucket:
            raise ValueError("No S3 bucket configured.")
        self.bucket = bucket
        prefix = prefix.strip("/")
        self.prefix = f"{prefix}/" if prefix else ""
        self.max_file_bytes = max_file_bytes
        self._client = client or _make_client(region=region, profile=profile, endpoint_url=endpoint_url)
        self._lock = threading.Lock()
        # key -> (etag, bytes): unchanged files are not downloaded again on the next refresh
        self._cache: dict[str, tuple[str, bytes]] = {}

    @property
    def label(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}"

    def scan(self) -> dict[str, S3RoleFolder]:
        """Lists the bucket once and groups the objects by role. Anything outside the layout is ignored."""
        jobs: dict[str, dict[str, S3File]] = {}
        resumes: dict[str, list[S3File]] = {}
        seen: set[str] = set()
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                parts = key[len(self.prefix) :].split("/")
                if not parts or not ROLE_NAME.match(parts[0]):
                    continue  # also skips "_closed", "_upcoming", hidden and unusual names
                role = parts[0]
                file = S3File(self, key, int(obj.get("Size", 0)), str(obj.get("ETag", "")))
                if len(parts) == 2 and parts[1] in JOB_FILES:
                    jobs.setdefault(role, {})[parts[1]] = file
                elif (
                    len(parts) == 3
                    and parts[1] == RESUMES_DIR
                    and is_resume_name(parts[2], SUPPORTED_EXTENSIONS)
                ):
                    resumes.setdefault(role, []).append(file)
                else:
                    continue
                seen.add(key)
        with self._lock:  # forget cached files that were removed from the bucket
            for key in set(self._cache) - seen:
                del self._cache[key]
        roles = {}
        for role in sorted(set(jobs) | set(resumes)):
            job = next((jobs[role][n] for n in JOB_FILES if n in jobs.get(role, {})), None)
            files = sorted(resumes.get(role, []), key=lambda f: f.name)
            roles[role] = S3RoleFolder(role, job, files)
        return roles

    def download(self, file: S3File) -> bytes:
        if file.size > self.max_file_bytes:
            raise ValueError(f"{file.name}: larger than {self.max_file_bytes // 1024 // 1024} MB")
        with self._lock:
            cached = self._cache.get(file.key)
        if cached and cached[0] == file.etag:
            return cached[1]
        args = {"Bucket": self.bucket, "Key": file.key}
        if file.etag:
            args["IfMatch"] = file.etag  # the same version that was listed, or an error
        response = self._client.get_object(**args)
        body = response["Body"]
        try:
            data = body.read(self.max_file_bytes + 1)
        finally:
            body.close()
        if len(data) > self.max_file_bytes:
            raise ValueError(f"{file.name}: larger than {self.max_file_bytes // 1024 // 1024} MB")
        with self._lock:
            self._cache[file.key] = (file.etag, data)
        return data


def _make_client(*, region: str | None, profile: str | None, endpoint_url: str | None) -> Any:
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise RuntimeError(INSTALL_HINT) from exc
    session = boto3.Session(profile_name=profile or None, region_name=region or None)
    config = Config(connect_timeout=10, read_timeout=60, retries={"max_attempts": 3, "mode": "standard"})
    return session.client("s3", endpoint_url=endpoint_url or None, config=config)
