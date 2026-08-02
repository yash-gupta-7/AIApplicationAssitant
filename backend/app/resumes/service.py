"""Business logic for creating master resumes from an uploaded ``.tex``
file.

A master resume is immutable once created -- this module only ever
*creates* a ``MasterResume`` plus its first ``ResumeVersion`` (version 1).
There is deliberately no update/overwrite path here; later versions are
created by other flows (e.g. tailoring runs) that insert new
``ResumeVersion`` rows rather than mutating existing ones.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import MasterResume, ResumeVersion, User
from app.resumes.storage import ResumeStorage


class MasterResumeNotFoundError(Exception):
    """Raised when a master resume does not exist or does not belong to the
    requesting user. Routes should translate this into a 404 (never a 403,
    to avoid confirming a resource's existence to unauthorized users)."""


class ResumeVersionNotFoundError(Exception):
    """Raised when a resume version does not exist under the given master
    resume. Routes should translate this into a 404."""


def _get_owned_master_resume(db: Session, user: User, master_resume_id: str) -> MasterResume:
    """Return the ``MasterResume`` with ``master_resume_id`` iff it belongs
    to ``user``. Raises ``MasterResumeNotFoundError`` otherwise (including
    when it belongs to someone else) so callers can 404 uniformly."""
    master_resume = (
        db.query(MasterResume)
        .filter(MasterResume.id == master_resume_id, MasterResume.user_id == user.id)
        .first()
    )
    if master_resume is None:
        raise MasterResumeNotFoundError(master_resume_id)
    return master_resume


def create_master_resume(
    db: Session,
    storage: ResumeStorage,
    user: User,
    name: str,
    tex_bytes: bytes,
) -> ResumeVersion:
    """Create a new ``MasterResume`` for ``user`` and its first
    ``ResumeVersion`` (version_number=1), storing ``tex_bytes`` byte-for-byte
    unmodified under a per-user/per-resume storage key.

    Returns the created ``ResumeVersion`` (with ``master_resume`` populated).
    """
    master_resume = MasterResume(user_id=user.id, name=name)
    db.add(master_resume)
    db.flush()  # assigns master_resume.id without committing

    storage_key = f"{user.id}/{master_resume.id}/v1.tex"
    storage.save(storage_key, tex_bytes)

    version = ResumeVersion(
        master_resume_id=master_resume.id,
        version_number=1,
        tex_storage_key=storage_key,
        json_snapshot={},
        parent_version_id=None,
    )
    db.add(version)
    db.commit()
    db.refresh(version)

    return version


def list_master_resumes(db: Session, user: User) -> list[MasterResume]:
    """Return all ``MasterResume`` rows owned by ``user``."""
    return (
        db.query(MasterResume)
        .filter(MasterResume.user_id == user.id)
        .order_by(MasterResume.created_at)
        .all()
    )


def list_versions(db: Session, user: User, master_resume_id: str) -> list[ResumeVersion]:
    """Return all ``ResumeVersion`` rows for ``master_resume_id``, ordered by
    ``version_number``, iff the master resume belongs to ``user``.

    Raises ``MasterResumeNotFoundError`` if the master resume does not exist
    or belongs to a different user.
    """
    master_resume = _get_owned_master_resume(db, user, master_resume_id)
    return (
        db.query(ResumeVersion)
        .filter(ResumeVersion.master_resume_id == master_resume.id)
        .order_by(ResumeVersion.version_number)
        .all()
    )


def restore_version(
    db: Session,
    storage: ResumeStorage,
    user: User,
    master_resume_id: str,
    version_id: str,
) -> ResumeVersion:
    """Restore ``version_id`` by inserting a *new* ``ResumeVersion`` whose
    content is byte-for-byte identical to the source version's content --
    the ``MasterResume`` row and existing ``ResumeVersion`` rows are never
    mutated. The new version's ``parent_version_id`` points at the restored
    (source) version, and its ``version_number`` is one greater than the
    current latest version.

    Raises ``MasterResumeNotFoundError`` if the master resume does not exist
    or belongs to a different user, and ``ResumeVersionNotFoundError`` if
    ``version_id`` is not a version of that master resume.
    """
    master_resume = _get_owned_master_resume(db, user, master_resume_id)

    source_version = (
        db.query(ResumeVersion)
        .filter(
            ResumeVersion.id == version_id,
            ResumeVersion.master_resume_id == master_resume.id,
        )
        .first()
    )
    if source_version is None:
        raise ResumeVersionNotFoundError(version_id)

    latest_version_number = (
        db.query(ResumeVersion.version_number)
        .filter(ResumeVersion.master_resume_id == master_resume.id)
        .order_by(ResumeVersion.version_number.desc())
        .first()[0]
    )
    new_version_number = latest_version_number + 1

    tex_bytes = storage.load(source_version.tex_storage_key)
    storage_key = f"{user.id}/{master_resume.id}/v{new_version_number}.tex"
    storage.save(storage_key, tex_bytes)

    new_version = ResumeVersion(
        master_resume_id=master_resume.id,
        version_number=new_version_number,
        tex_storage_key=storage_key,
        json_snapshot={},
        parent_version_id=source_version.id,
    )
    db.add(new_version)
    db.commit()
    db.refresh(new_version)

    return new_version
