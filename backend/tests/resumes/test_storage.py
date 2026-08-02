"""Unit tests for the ResumeStorage backends."""

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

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
