"""Tests for the resume upload endpoint and storage abstraction."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base, get_db
from app.main import app
from app.resumes.storage import LocalStorage, get_storage

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_resume.tex"


@pytest.fixture()
def storage_dir(tmp_path: Path) -> Path:
    return tmp_path / "resumes"


@pytest.fixture()
def client(storage_dir: Path) -> TestClient:
    """A TestClient wired to a fresh in-memory SQLite DB and a temp-dir-backed
    LocalStorage per test."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def override_get_storage():
        return LocalStorage(base_dir=storage_dir)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_storage] = override_get_storage
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _signup_and_get_token(client: TestClient) -> str:
    email = "jane@example.com"
    password = "correct-horse-battery-staple"
    response = client.post("/auth/signup", json={"email": email, "password": password})
    assert response.status_code == 201
    return response.json()["access_token"]


def test_upload_tex_creates_master_and_version_one(
    client: TestClient, storage_dir: Path
) -> None:
    """Uploading a .tex file creates a MasterResume + ResumeVersion(1) and
    stores the raw bytes unmodified."""
    token = _signup_and_get_token(client)
    original_bytes = FIXTURE_PATH.read_bytes()

    response = client.post(
        "/resumes",
        headers={"Authorization": f"Bearer {token}"},
        data={"name": "My Resume"},
        files={"file": ("sample_resume.tex", original_bytes, "application/x-tex")},
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert "master_resume_id" in body
    assert body["version"] == 1

    stored_files = list(storage_dir.rglob("*.tex"))
    assert len(stored_files) == 1
    assert stored_files[0].read_bytes() == original_bytes
