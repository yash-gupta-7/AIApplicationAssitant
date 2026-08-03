"""Tests for listing master resumes, listing version history, and
restoring a previous version as a new version."""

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


def test_list_versions_and_restore_creates_new_version(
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

    # Manually insert a v2 row directly via the ORM (simulating a later
    # flow, e.g. a tailoring run, that creates new versions).
    v2_bytes = b"% v2 content, different from v1\n" + v1_bytes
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

    # List master resumes for the user.
    list_response = client.get("/resumes", headers=headers)
    assert list_response.status_code == 200, list_response.text
    resumes = list_response.json()
    assert len(resumes) == 1
    assert resumes[0]["id"] == master_resume_id

    # List versions -- ordered.
    versions_response = client.get(
        f"/resumes/{master_resume_id}/versions", headers=headers
    )
    assert versions_response.status_code == 200, versions_response.text
    versions = versions_response.json()
    assert [v["version_number"] for v in versions] == [1, 2]

    # Restore v1 -> creates v3 with v1's content, parent pointing at v1.
    restore_response = client.post(
        f"/resumes/{master_resume_id}/versions/{v1_id}/restore", headers=headers
    )
    assert restore_response.status_code == 201, restore_response.text
    restored = restore_response.json()
    assert restored["version"] == 3

    # v1 and v2 untouched.
    db = session_factory()
    try:
        all_versions = (
            db.query(ResumeVersion)
            .filter(ResumeVersion.master_resume_id == master_resume_id)
            .order_by(ResumeVersion.version_number)
            .all()
        )
        assert len(all_versions) == 3
        v1_after, v2_after, v3_after = all_versions

        storage = LocalStorage(base_dir=storage_dir)
        assert storage.load(v1_after.tex_storage_key) == v1_bytes
        assert storage.load(v2_after.tex_storage_key) == v2_bytes
        assert storage.load(v3_after.tex_storage_key) == v1_bytes

        assert v3_after.version_number == 3
        assert v3_after.parent_version_id == v1_id
        assert v1_after.id == v1_id
        assert v2_after.id == v2_id
    finally:
        db.close()


def test_list_and_versions_require_ownership(
    client: TestClient, storage_dir: Path
) -> None:
    """Another user's master resume must not be listable or accessible --
    accessing it directly returns 404, not 403."""
    owner_token = _signup_and_get_token(client, email="owner@example.com")
    other_token = _signup_and_get_token(client, email="other@example.com")

    upload_response = client.post(
        "/resumes",
        headers={"Authorization": f"Bearer {owner_token}"},
        data={"name": "Owner Resume"},
        files={
            "file": (
                "sample_resume.tex",
                FIXTURE_PATH.read_bytes(),
                "application/x-tex",
            )
        },
    )
    assert upload_response.status_code == 201
    master_resume_id = upload_response.json()["master_resume_id"]

    other_headers = {"Authorization": f"Bearer {other_token}"}

    list_response = client.get("/resumes", headers=other_headers)
    assert list_response.status_code == 200
    assert list_response.json() == []

    versions_response = client.get(
        f"/resumes/{master_resume_id}/versions", headers=other_headers
    )
    assert versions_response.status_code == 404

    restore_response = client.post(
        f"/resumes/{master_resume_id}/versions/some-version-id/restore",
        headers=other_headers,
    )
    assert restore_response.status_code == 404
