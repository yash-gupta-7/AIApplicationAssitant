"""Business logic for ingesting a job description (paste/pdf/docx/txt) and
persisting its extracted text via the ``JobDescription`` model.

Extraction is delegated to ``app.jd.extractors.extract_text``; this module
is only responsible for mapping an ingestion source_type onto the model's
``JobDescriptionSourceType`` and creating the row. No fabrication or
paraphrasing of the extracted text happens here -- the ``raw_text`` column
always holds exactly what ``extract_text`` returned.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import JobDescription, JobDescriptionSourceType, User
from app.jd.extractors import JDSourceType, extract_text

# Ingestion source types that come from an uploaded file (as opposed to a
# pasted string). All map to JobDescriptionSourceType.FILE on the model,
# since the model does not distinguish file sub-formats.
_FILE_SOURCE_TYPES: frozenset[str] = frozenset({"pdf", "docx", "txt"})


def create_job_description(
    db: Session,
    user: User,
    source_type: JDSourceType,
    content: str | bytes,
) -> JobDescription:
    """Extract plain text from ``content`` per ``source_type`` and persist a
    new ``JobDescription`` row owned by ``user``.

    Returns the created (committed, refreshed) ``JobDescription``.
    """
    raw_text = extract_text(source_type, content)

    model_source_type = (
        JobDescriptionSourceType.PASTE
        if source_type == "paste"
        else JobDescriptionSourceType.FILE
    )

    job_description = JobDescription(
        user_id=user.id,
        source_type=model_source_type,
        raw_text=raw_text,
    )
    db.add(job_description)
    db.commit()
    db.refresh(job_description)

    return job_description
