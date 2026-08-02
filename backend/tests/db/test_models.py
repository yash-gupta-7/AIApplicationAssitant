"""Tests for the SQLAlchemy models and session/engine setup."""

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.models import MasterResume, ResumeVersion, User
from app.db.session import Base


def test_create_and_query_master_resume() -> None:
    """A User -> MasterResume -> ResumeVersion chain round-trips via an
    in-memory SQLite session."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        user = User(email="jane@example.com", hashed_password="hashed")
        session.add(user)
        session.flush()

        master_resume = MasterResume(user_id=user.id, name="Jane's Master Resume")
        session.add(master_resume)
        session.flush()

        version = ResumeVersion(
            master_resume_id=master_resume.id,
            version_number=1,
            tex_storage_key="s3://bucket/jane/v1.tex",
            json_snapshot={"sections": []},
            parent_version_id=None,
        )
        session.add(version)
        session.commit()

        fetched_resume = session.get(MasterResume, master_resume.id)
        assert fetched_resume is not None
        assert fetched_resume.name == "Jane's Master Resume"
        assert fetched_resume.user_id == user.id

        fetched_version = session.get(ResumeVersion, version.id)
        assert fetched_version is not None
        assert fetched_version.master_resume_id == master_resume.id
        assert fetched_version.version_number == 1
        assert fetched_version.tex_storage_key == "s3://bucket/jane/v1.tex"
        assert fetched_version.json_snapshot == {"sections": []}
        assert fetched_version.parent_version_id is None

        assert len(fetched_resume.versions) == 1
        assert fetched_resume.versions[0].id == version.id
