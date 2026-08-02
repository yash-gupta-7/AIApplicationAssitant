"""SQLAlchemy ORM models for the AI Resume Tailoring Agent.

Notes on invariants (see project spec):
  - A ``MasterResume`` is immutable; ``ResumeVersion`` rows are append-only.
    Code must never update ``tex_storage_key``/``json_snapshot`` on an
    existing version row -- always insert a new ``ResumeVersion``.
  - ``ResumeVersion.parent_version_id`` tracks lineage so a user can restore
    a previous version by creating a new version copied from an old one.
  - ``TailoringRun.intensity`` is one of conservative/balanced/aggressive.
  - ``TailoringRun.locked_sections`` stores the user-specified list of
    section/block identifiers that must not be modified during a run.
  - ``Report.kind`` is one of ats/quality/diff/linkedin.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Enum, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _uuid_str() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TailoringIntensity(str, enum.Enum):
    """Allowed values for ``TailoringRun.intensity``."""

    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"


class ReportKind(str, enum.Enum):
    """Allowed values for ``Report.kind``."""

    ATS = "ats"
    QUALITY = "quality"
    DIFF = "diff"
    LINKEDIN = "linkedin"


class TailoringRunStatus(str, enum.Enum):
    """Lifecycle status for a ``TailoringRun``."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


class JobDescriptionSourceType(str, enum.Enum):
    """How a ``JobDescription``'s raw text was obtained."""

    URL = "url"
    PASTE = "paste"
    FILE = "file"


class User(Base):
    """An application user/account."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    master_resumes: Mapped[list["MasterResume"]] = relationship(back_populates="user")
    job_descriptions: Mapped[list["JobDescription"]] = relationship(back_populates="user")


class MasterResume(Base):
    """A user's master resume. Immutable identity; content lives in versions."""

    __tablename__ = "master_resumes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped["User"] = relationship(back_populates="master_resumes")
    versions: Mapped[list["ResumeVersion"]] = relationship(
        back_populates="master_resume",
        foreign_keys="ResumeVersion.master_resume_id",
    )


class ResumeVersion(Base):
    """An append-only snapshot of a master resume's content.

    Rows in this table are never updated after creation -- restoring a
    previous version means inserting a new row with ``parent_version_id``
    pointing at the version being restored from.
    """

    __tablename__ = "resume_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    master_resume_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("master_resumes.id"), nullable=False, index=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    tex_storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    json_snapshot: Mapped[dict] = mapped_column(JSON, nullable=False)
    parent_version_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("resume_versions.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    master_resume: Mapped["MasterResume"] = relationship(
        back_populates="versions", foreign_keys=[master_resume_id]
    )
    parent_version: Mapped["ResumeVersion | None"] = relationship(
        remote_side=[id], foreign_keys=[parent_version_id]
    )


class JobDescription(Base):
    """A job description a user wants to tailor their resume against."""

    __tablename__ = "job_descriptions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    source_type: Mapped[JobDescriptionSourceType] = mapped_column(
        Enum(JobDescriptionSourceType, native_enum=False, length=32), nullable=False
    )
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    company: Mapped[str | None] = mapped_column(String(255), nullable=True)
    recruiter_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    hiring_manager_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped["User"] = relationship(back_populates="job_descriptions")


class TailoringRun(Base):
    """A single tailoring run: one resume version tailored against one JD."""

    __tablename__ = "tailoring_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    resume_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("resume_versions.id"), nullable=False, index=True
    )
    job_description_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("job_descriptions.id"), nullable=False, index=True
    )
    intensity: Mapped[TailoringIntensity] = mapped_column(
        Enum(TailoringIntensity, native_enum=False, length=32), nullable=False
    )
    locked_sections: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    status: Mapped[TailoringRunStatus] = mapped_column(
        Enum(TailoringRunStatus, native_enum=False, length=32),
        nullable=False,
        default=TailoringRunStatus.PENDING,
    )
    output_version_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("resume_versions.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    resume_version: Mapped["ResumeVersion"] = relationship(foreign_keys=[resume_version_id])
    job_description: Mapped["JobDescription"] = relationship()
    output_version: Mapped["ResumeVersion | None"] = relationship(foreign_keys=[output_version_id])
    reports: Mapped[list["Report"]] = relationship(back_populates="tailoring_run")


class Report(Base):
    """A generated report (ats/quality/diff/linkedin) for a tailoring run."""

    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    tailoring_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("tailoring_runs.id"), nullable=False, index=True
    )
    kind: Mapped[ReportKind] = mapped_column(Enum(ReportKind, native_enum=False, length=32), nullable=False)
    payload_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    tailoring_run: Mapped["TailoringRun"] = relationship(back_populates="reports")
