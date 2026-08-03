"""Tests for GET /resumes/{master_resume_id}/versions/{v1}/compare/{v2} --
section-by-section word diffs between two versions of the same resume,
reusing `app.diffing.diff_engine.build_word_diff` (Task 21) over each
section's full concatenated text."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import ResumeVersion
from app.db.session import Base, get_db
from app.main import app
from app.resumes.storage import LocalStorage, get_storage

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_resume.tex"


@pytest.fixture()
def storage_dir(tmp_path: Path) -> Path:
    return tmp_path / "resumes"


@pytest.fixture()
def session_factory(storage_dir: Path):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(engine)
    return TestingSessionLocal


@pytest.fixture()
def client(storage_dir: Path, session_factory) -> TestClient:
    def override_get_db():
        db = session_factory()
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


def test_compare_two_versions_returns_section_diffs(
    client: TestClient, storage_dir: Path, session_factory
) -> None:
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    v1_bytes = FIXTURE_PATH.read_bytes()

    upload_response = client.post(
        "/resumes",
        headers=headers,
        data={"name": "My Resume"},
        files={"file": ("sample_resume.tex", v1_bytes, "application/x-tex")},
    )
    assert upload_response.status_code == 201, upload_response.text
    master_resume_id = upload_response.json()["master_resume_id"]

    # v2 differs from v1 in exactly one Experience bullet (the rest of the
    # document is untouched), simulating a later tailoring run/edit.
    v2_bytes = v1_bytes.replace(
        b"Designed and shipped a distributed job-scheduling service handling 2M+ tasks/day.",
        b"Architected and launched a distributed job-scheduling platform handling 5M+ tasks/day.",
    )
    assert v2_bytes != v1_bytes

    db = session_factory()
    try:
        v1 = (
            db.query(ResumeVersion)
            .filter(ResumeVersion.master_resume_id == master_resume_id)
            .filter(ResumeVersion.version_number == 1)
            .one()
        )
        storage = LocalStorage(base_dir=storage_dir)
        v2_key = f"{master_resume_id}/v2.tex"
        storage.save(v2_key, v2_bytes)
        v2 = ResumeVersion(
            master_resume_id=master_resume_id,
            version_number=2,
            tex_storage_key=v2_key,
            json_snapshot={},
            parent_version_id=v1.id,
        )
        db.add(v2)
        db.commit()
        db.refresh(v2)
        v1_id = v1.id
        v2_id = v2.id
    finally:
        db.close()

    response = client.get(
        f"/resumes/{master_resume_id}/versions/{v1_id}/compare/{v2_id}",
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()

    sections = {s["name"]: s["word_diff"] for s in body["sections"]}
    assert set(sections) == {"Experience", "Projects", "Skills", "Education"}

    # The changed section has at least one insert and one delete token.
    experience_ops = {token["op"] for token in sections["Experience"]}
    assert "insert" in experience_ops
    assert "delete" in experience_ops

    # Untouched sections are all-`equal` (no inserts/deletes).
    for name in ("Projects", "Skills", "Education"):
        ops = {token["op"] for token in sections[name]}
        assert ops == {"equal"}


def test_compare_requires_ownership(client: TestClient) -> None:
    owner_token = _signup_and_get_token(client, email="owner@example.com")
    other_token = _signup_and_get_token(client, email="other@example.com")

    owner_headers = {"Authorization": f"Bearer {owner_token}"}
    upload_response = client.post(
        "/resumes",
        headers=owner_headers,
        data={"name": "Owner Resume"},
        files={
            "file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")
        },
    )
    assert upload_response.status_code == 201
    master_resume_id = upload_response.json()["master_resume_id"]

    versions_response = client.get(
        f"/resumes/{master_resume_id}/versions", headers=owner_headers
    )
    version_id = versions_response.json()[0]["id"]

    other_headers = {"Authorization": f"Bearer {other_token}"}
    response = client.get(
        f"/resumes/{master_resume_id}/versions/{version_id}/compare/{version_id}",
        headers=other_headers,
    )
    assert response.status_code == 404


def test_compare_nonexistent_version_404s(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    upload_response = client.post(
        "/resumes",
        headers=headers,
        data={"name": "My Resume"},
        files={
            "file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")
        },
    )
    master_resume_id = upload_response.json()["master_resume_id"]
    versions_response = client.get(
        f"/resumes/{master_resume_id}/versions", headers=headers
    )
    version_id = versions_response.json()[0]["id"]

    response = client.get(
        f"/resumes/{master_resume_id}/versions/{version_id}/compare/does-not-exist",
        headers=headers,
    )
    assert response.status_code == 404
