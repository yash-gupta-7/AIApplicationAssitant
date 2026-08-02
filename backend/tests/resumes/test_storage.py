"""Unit tests for the ResumeStorage backends."""

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from app.resumes.storage import LocalStorage, S3Storage


def test_local_storage_round_trips_bytes_unmodified(tmp_path: Path) -> None:
    storage = LocalStorage(base_dir=tmp_path)
    content = b"\\documentclass{article}\n\\begin{document}Hi\\end{document}\n"

    key = storage.save("user1/resume1/v1.tex", content)

    assert key == "user1/resume1/v1.tex"
    assert storage.load("user1/resume1/v1.tex") == content
    assert (tmp_path / "user1" / "resume1" / "v1.tex").read_bytes() == content


def test_s3_storage_save_calls_put_object() -> None:
    client = MagicMock()
    storage = S3Storage(bucket="my-bucket", client=client)
    content = b"some tex bytes"

    key = storage.save("user1/resume1/v1.tex", content)

    client.put_object.assert_called_once_with(
        Bucket="my-bucket", Key="user1/resume1/v1.tex", Body=content
    )
    assert key == "user1/resume1/v1.tex"


def test_s3_storage_load_calls_get_object_and_reads_body() -> None:
    client = MagicMock()
    content = b"some tex bytes"
    client.get_object.return_value = {"Body": BytesIO(content)}
    storage = S3Storage(bucket="my-bucket", client=client)

    result = storage.load("user1/resume1/v1.tex")

    client.get_object.assert_called_once_with(Bucket="my-bucket", Key="user1/resume1/v1.tex")
    assert result == content


def test_s3_storage_load_raises_file_not_found_for_missing_key() -> None:
    """A missing S3 key must surface as ``FileNotFoundError`` -- the same
    exception ``LocalStorage.load`` raises for a missing file -- so callers
    like ``app.reports.routes.download_artifact`` (which catches
    ``(FileNotFoundError, OSError)`` to turn a missing artifact into a clean
    404) behave consistently regardless of which storage backend is
    configured. Without this normalization, ``botocore.exceptions.ClientError``
    doesn't derive from ``OSError`` and would surface as an unhandled 500."""
    client = MagicMock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "not found"}}, "GetObject"
    )
    storage = S3Storage(bucket="my-bucket", client=client)

    with pytest.raises(FileNotFoundError):
        storage.load("user1/resume1/v1.tex")


def test_s3_storage_load_reraises_other_client_errors() -> None:
    """A non-"not found" ``ClientError`` (e.g. access denied) must not be
    swallowed into a false 404 -- only a missing-key error is normalized."""
    client = MagicMock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetObject"
    )
    storage = S3Storage(bucket="my-bucket", client=client)

    with pytest.raises(ClientError):
        storage.load("user1/resume1/v1.tex")
