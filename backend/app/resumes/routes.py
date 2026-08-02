"""Resume upload HTTP routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.auth.deps import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.resumes.service import create_master_resume
from app.resumes.storage import ResumeStorage, get_storage

router = APIRouter(prefix="/resumes", tags=["resumes"])


class UploadResumeResponse(BaseModel):
    """Response body after successfully uploading a master resume."""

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
