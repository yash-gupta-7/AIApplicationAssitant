"""Resume file storage abstraction.

Uploaded/generated resume artifacts (``.tex`` files, and later PDFs) are
stored behind a small ``ResumeStorage`` protocol so the rest of the app never
needs to know whether bytes live on local disk or in S3. ``LocalStorage`` is
used for local dev/tests; ``S3Storage`` is used in production, selected via
``Settings.STORAGE_BACKEND``.

Content is always written/read as raw bytes -- callers must not
reformat/reflow ``.tex`` content before calling ``save``, since later tasks
depend on exact round-trip fidelity of the original LaTeX.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from app.config import settings


class ResumeStorage(Protocol):
    """Storage backend for resume artifacts, keyed by an opaque string key."""

    def save(self, key: str, content: bytes) -> str:
        """Persist ``content`` under ``key`` and return the key it was stored
        under (backends may return the same key or a canonicalized form)."""
        ...

    def load(self, key: str) -> bytes:
        """Return the raw bytes previously stored under ``key``."""
        ...


class LocalStorage:
    """Filesystem-backed storage rooted at ``base_dir`` (default
    ``./data/resumes``). Used for local dev and tests."""

    def __init__(self, base_dir: str | Path = "./data/resumes") -> None:
        self.base_dir = Path(base_dir)

    def _path_for(self, key: str) -> Path:
        return self.base_dir / key

    def save(self, key: str, content: bytes) -> str:
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return key

    def load(self, key: str) -> bytes:
        return self._path_for(key).read_bytes()


class S3Storage:
    """S3-backed storage for production. Takes a pre-configured boto3 S3
    client so credentials/region setup stays outside this class."""

    def __init__(self, bucket: str, client) -> None:
        self.bucket = bucket
        self.client = client

    def save(self, key: str, content: bytes) -> str:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=content)
        return key

    def load(self, key: str) -> bytes:
        """Return the raw bytes stored under ``key``.

        Raises ``FileNotFoundError`` for a missing key, normalizing
        ``botocore``'s ``ClientError``/``NoSuchKey`` into the same exception
        ``LocalStorage.load`` raises for a missing file (``FileNotFoundError``
        is a subclass of ``OSError``), so callers -- e.g. the artifact
        download route in ``app.reports.routes`` -- can catch one exception
        type and get a consistent "not found" contract regardless of which
        storage backend is configured.
        """
        from botocore.exceptions import ClientError

        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code in ("NoSuchKey", "404"):
                raise FileNotFoundError(key) from exc
            raise
        return response["Body"].read()


def get_storage() -> ResumeStorage:
    """FastAPI dependency that returns the configured storage backend."""
    if settings.STORAGE_BACKEND == "s3":
        import boto3

        client = boto3.client("s3")
        return S3Storage(bucket=settings.S3_BUCKET, client=client)

    return LocalStorage()
