"""Resume upload, listing, version history, and restore HTTP routes."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.auth.deps import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.latex.json_model import ResumeJSON
from app.resumes.service import (
    MasterResumeNotFoundError,
    ResumeVersionNotFoundError,
    VersionCompareResult,
    compare_versions,
    create_master_resume,
    get_owned_version_json,
    list_master_resumes,
    list_versions,
    restore_version,
)
from app.resumes.storage import ResumeStorage, get_storage

router = APIRouter(prefix="/resumes", tags=["resumes"])


class UploadResumeResponse(BaseModel):
    """Response body after successfully uploading a master resume."""

    master_resume_id: str
    version: int


class MasterResumeResponse(BaseModel):
    """Summary of a master resume for listing."""

    id: str
    name: str
    created_at: datetime


class ResumeVersionResponse(BaseModel):
    """Summary of a single resume version."""

    id: str
    version_number: int
    parent_version_id: str | None
    created_at: datetime


class RestoreVersionResponse(BaseModel):
    """Response body after restoring a previous version."""

    master_resume_id: str
    version: int


@router.post("", response_model=UploadResumeResponse, status_code=status.HTTP_201_CREATED)
def upload_resume(
    name: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    storage: ResumeStorage = Depends(get_storage),
    user: User = Depends(get_current_user),
) -> UploadResumeResponse:
    """Upload a ``.tex`` resume, creating a new ``MasterResume`` and its
    first ``ResumeVersion`` (version 1)."""
    tex_bytes = file.file.read()
    version = create_master_resume(db, storage, user, name, tex_bytes)
    return UploadResumeResponse(
        master_resume_id=version.master_resume_id, version=version.version_number
    )


@router.get("", response_model=list[MasterResumeResponse])
def get_master_resumes(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> list[MasterResumeResponse]:
    """List all master resumes belonging to the current user."""
    resumes = list_master_resumes(db, user)
    return [
        MasterResumeResponse(id=r.id, name=r.name, created_at=r.created_at) for r in resumes
    ]


@router.get("/{master_resume_id}/versions", response_model=list[ResumeVersionResponse])
def get_versions(
    master_resume_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> list[ResumeVersionResponse]:
    """List the version history (ordered) for a master resume owned by the
    current user. Returns 404 if the master resume does not exist or
    belongs to someone else."""
    try:
        versions = list_versions(db, user, master_resume_id)
    except MasterResumeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Master resume not found"
        ) from exc
    return [
        ResumeVersionResponse(
            id=v.id,
            version_number=v.version_number,
            parent_version_id=v.parent_version_id,
            created_at=v.created_at,
        )
        for v in versions
    ]


@router.get(
    "/versions/{version_id}/json",
    response_model=ResumeJSON,
)
def get_resume_version_json(
    version_id: str,
    db: Session = Depends(get_db),
    storage: ResumeStorage = Depends(get_storage),
    user: User = Depends(get_current_user),
) -> ResumeJSON:
    """Return the structured ``ResumeJSON`` (sections/blocks, each block's
    id/kind/text/locked flag) for a resume version owned by the current
    user -- the data the tailoring UI needs to render section/bullet lock
    checkboxes before starting a run.

    Keyed by a bare ``version_id`` (not nested under a master resume id)
    because the tailoring page only has a version id in scope -- it
    navigates straight to ``/tailor/[versionId]``. Returns 404 if the
    version does not exist or belongs to someone else (never 403, matching
    the convention established by ``get_versions``/``restore_resume_version``).
    """
    try:
        return get_owned_version_json(db, storage, user, version_id)
    except ResumeVersionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Resume version not found"
        ) from exc


@router.get(
    "/{master_resume_id}/versions/{version_id_1}/compare/{version_id_2}",
    response_model=VersionCompareResult,
)
def compare_resume_versions(
    master_resume_id: str,
    version_id_1: str,
    version_id_2: str,
    db: Session = Depends(get_db),
    storage: ResumeStorage = Depends(get_storage),
    user: User = Depends(get_current_user),
) -> VersionCompareResult:
    """Section-by-section word diff between two versions of the same
    master resume, reusing ``build_word_diff`` (Task 21) over each
    section's full concatenated text rather than per-block. Sections are
    matched by name; a section only present on one side is diffed against
    an empty string, so it appears as an all-insert or all-delete entry
    instead of being dropped. Returns 404 if the master resume does not
    exist, belongs to someone else, or either version id is not a version
    of that master resume."""
    try:
        return compare_versions(
            db, storage, user, master_resume_id, version_id_1, version_id_2
        )
    except (MasterResumeNotFoundError, ResumeVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Resume version not found"
        ) from exc


@router.post(
    "/{master_resume_id}/versions/{version_id}/restore",
    response_model=RestoreVersionResponse,
    status_code=status.HTTP_201_CREATED,
)
def restore_resume_version(
    master_resume_id: str,
    version_id: str,
    db: Session = Depends(get_db),
    storage: ResumeStorage = Depends(get_storage),
    user: User = Depends(get_current_user),
) -> RestoreVersionResponse:
    """Restore a previous version by creating a new version with identical
    content. The master resume and existing versions are never mutated.
    Returns 404 if the master resume or version does not exist, or the
    master resume belongs to someone else."""
    try:
        new_version = restore_version(db, storage, user, master_resume_id, version_id)
    except (MasterResumeNotFoundError, ResumeVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Resume version not found"
        ) from exc
    return RestoreVersionResponse(
        master_resume_id=new_version.master_resume_id, version=new_version.version_number
    )
