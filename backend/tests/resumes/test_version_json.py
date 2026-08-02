"""Tests for GET /resumes/versions/{version_id}/json -- the endpoint the
tailoring UI (Task 24) uses to render section/bullet lock checkboxes."""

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


def _signup_and_get_token(client: TestClient, email: str = "jane@example.com") -> str:
    password = "correct-horse-battery-staple"
    response = client.post("/auth/signup", json={"email": email, "password": password})
    assert response.status_code == 201
    return response.json()["access_token"]


def _upload(client: TestClient, headers: dict) -> str:
    upload_response = client.post(
        "/resumes",
        headers=headers,
        data={"name": "My Resume"},
        files={
            "file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")
        },
    )
    assert upload_response.status_code == 201, upload_response.text
    return upload_response.json()["master_resume_id"]


def _get_v1_id(client: TestClient, headers: dict, master_resume_id: str) -> str:
    versions_response = client.get(f"/resumes/{master_resume_id}/versions", headers=headers)
    assert versions_response.status_code == 200, versions_response.text
    return versions_response.json()[0]["id"]


def test_get_version_json_returns_sections_and_blocks(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    master_resume_id = _upload(client, headers)
    version_id = _get_v1_id(client, headers, master_resume_id)

    response = client.get(f"/resumes/versions/{version_id}/json", headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["contact"]["name"] == "Jane Doe"
    section_names = [s["name"] for s in body["sections"]]
    assert section_names == ["Experience", "Projects", "Skills", "Education"]

    experience = body["sections"][0]
    # 1 heading block ("Software Engineer, Acme Corp ...") + 4 bullets.
    assert len(experience["blocks"]) == 5
    kinds = {block["kind"] for block in experience["blocks"]}
    assert "bullet" in kinds
    for block in experience["blocks"]:
        assert "id" in block
        assert "text" in block
        assert block["locked"] is False


def test_get_version_json_requires_ownership(client: TestClient) -> None:
    """A version belonging to another user must 404, not 403 or 200."""
    owner_token = _signup_and_get_token(client, email="owner@example.com")
    other_token = _signup_and_get_token(client, email="other@example.com")

    owner_headers = {"Authorization": f"Bearer {owner_token}"}
    master_resume_id = _upload(client, owner_headers)
    version_id = _get_v1_id(client, owner_headers, master_resume_id)

    other_headers = {"Authorization": f"Bearer {other_token}"}
    response = client.get(f"/resumes/versions/{version_id}/json", headers=other_headers)
    assert response.status_code == 404


def test_get_version_json_nonexistent_version_404s(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    response = client.get("/resumes/versions/does-not-exist/json", headers=headers)
    assert response.status_code == 404
