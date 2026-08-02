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
