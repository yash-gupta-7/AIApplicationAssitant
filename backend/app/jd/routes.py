"""Job description ingestion HTTP route (paste/pdf/docx/txt)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.auth.deps import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.jd.extractors import JDExtractionError
from app.jd.service import create_job_description

router = APIRouter(prefix="/job-descriptions", tags=["job-descriptions"])

_FILE_SOURCE_TYPES = {"pdf", "docx", "txt"}


class JobDescriptionResponse(BaseModel):
    """Response body after successfully ingesting a job description."""

    id: str
    source_type: str
    raw_text: str
    created_at: datetime


@router.post("", response_model=JobDescriptionResponse, status_code=status.HTTP_201_CREATED)
def ingest_job_description(
    source_type: Literal["paste", "pdf", "docx", "txt"] = Form(...),
    text: str | None = Form(None),
    file: UploadFile | None = File(None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> JobDescriptionResponse:
    """Ingest a job description from a pasted string or an uploaded
    pdf/docx/txt file, extract its plain text, and persist a new
    ``JobDescription`` row owned by the current user.

    - ``source_type="paste"`` requires the ``text`` form field.
    - ``source_type`` in {"pdf", "docx", "txt"} requires the ``file`` upload.
    """
    if source_type == "paste":
        if not text or not text.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="'text' is required when source_type is 'paste'",
            )
        content: str | bytes = text
    else:
        if file is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"'file' is required when source_type is {source_type!r}",
            )
        content = file.file.read()

    try:
        job_description = create_job_description(db, user, source_type, content)
    except JDExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Could not parse the uploaded file — it may be corrupted or "
                "not a valid PDF/DOCX/TXT file."
            ),
        ) from exc

    return JobDescriptionResponse(
        id=job_description.id,
        source_type=job_description.source_type.value,
        raw_text=job_description.raw_text,
        created_at=job_description.created_at,
    )
