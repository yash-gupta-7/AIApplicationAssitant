"""Tests for the job description ingestion endpoint (paste/pdf/docx/txt)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import JobDescription, JobDescriptionSourceType
from app.db.session import Base, get_db
from app.main import app

FIXTURES = Path(__file__).parent.parent / "fixtures"

KNOWN_SENTENCE = (
    "We are hiring a Senior Backend Engineer with strong Python and Kubernetes experience."
)


@pytest.fixture()
def session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(engine)
    return TestingSessionLocal


@pytest.fixture()
def client(session_factory) -> TestClient:
    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _signup_and_get_token(client: TestClient) -> str:
    response = client.post(
        "/auth/signup",
        json={"email": "jane@example.com", "password": "correct-horse-battery-staple"},
    )
    assert response.status_code == 201
    return response.json()["access_token"]


def test_ingest_pasted_jd_persists_raw_text(client: TestClient) -> None:
    token = _signup_and_get_token(client)

    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "paste", "text": KNOWN_SENTENCE},
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["raw_text"] == KNOWN_SENTENCE
    assert body["source_type"] == JobDescriptionSourceType.PASTE.value
    assert "id" in body


def test_ingest_txt_upload_persists_extracted_text(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    content = (FIXTURES / "sample_jd.txt").read_bytes()

    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "txt"},
        files={"file": ("sample_jd.txt", content, "text/plain")},
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert KNOWN_SENTENCE in body["raw_text"]
    assert body["source_type"] == JobDescriptionSourceType.FILE.value


def test_ingest_pdf_upload_persists_extracted_text(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    content = (FIXTURES / "sample_jd.pdf").read_bytes()

    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "pdf"},
        files={"file": ("sample_jd.pdf", content, "application/pdf")},
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert KNOWN_SENTENCE in body["raw_text"]


def test_ingest_docx_upload_persists_extracted_text(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    content = (FIXTURES / "sample_jd.docx").read_bytes()

    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "docx"},
        files={
            "file": (
                "sample_jd.docx",
                content,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert KNOWN_SENTENCE in body["raw_text"]


def test_ingest_requires_auth(client: TestClient) -> None:
    response = client.post(
        "/job-descriptions",
        data={"source_type": "paste", "text": KNOWN_SENTENCE},
    )
    assert response.status_code in (401, 403)


def test_ingest_paste_without_text_is_rejected(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "paste"},
    )
    assert response.status_code == 422


def test_ingest_file_source_without_file_is_rejected(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "txt"},
    )
    assert response.status_code == 422


def test_ingest_garbage_pdf_upload_returns_422_not_500(client: TestClient) -> None:
    token = _signup_and_get_token(client)

    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "pdf"},
        files={"file": ("garbage.pdf", b"not a real pdf", "application/pdf")},
    )

    assert response.status_code == 422, response.text
    assert "parse" in response.json()["detail"].lower()


def test_ingest_corrupt_docx_upload_returns_422_not_500(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    content = (FIXTURES / "sample_jd.docx").read_bytes()
    truncated = content[: len(content) // 3]

    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "docx"},
        files={
            "file": (
                "corrupt.docx",
                truncated,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 422, response.text
    assert "parse" in response.json()["detail"].lower()


def test_ingest_persists_row_in_db_for_the_current_user(
    client: TestClient, session_factory
) -> None:
    token = _signup_and_get_token(client)
    response = client.post(
        "/job-descriptions",
        headers={"Authorization": f"Bearer {token}"},
        data={"source_type": "paste", "text": KNOWN_SENTENCE},
    )
    assert response.status_code == 201
    jd_id = response.json()["id"]

    db = session_factory()
    try:
        row = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
        assert row is not None
        assert row.raw_text == KNOWN_SENTENCE
        assert row.source_type == JobDescriptionSourceType.PASTE
    finally:
        db.close()
