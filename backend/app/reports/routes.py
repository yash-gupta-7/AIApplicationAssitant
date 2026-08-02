"""Download endpoints for a completed ``TailoringRun``'s output artifacts.

``GET /runs/{run_id}/download/{artifact}`` serves one of six artifacts a
tailoring run can produce: the tailored ``.tex`` source, the compiled PDF,
and three JSON reports (``ats_report``/``quality_report``/``diff_report``,
each a ``Report`` row written by ``app.pipeline.routes.tailor_resume``) plus
the plain-text LinkedIn outreach message. Ownership is checked the same way
``GET /runs/{run_id}`` already checks it (join through the run's resume
version's master resume), 404ing rather than 403ing for a run that exists
but belongs to someone else -- this project's established convention.

The ``.tex``/PDF artifacts are not ``Report`` rows: they live in
``ResumeStorage`` under keys derived from the run's *output* version (the
new version the run produced), not the input version being tailored. A run
that never completed (or whose compile failed, for the PDF specifically, or
was rejected at resume-level validation) simply has no such artifact yet,
which this route also reports as 404 rather than a 5xx.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.auth.deps import get_current_user
from app.db.models import (
    MasterResume,
    Report,
    ReportKind,
    ResumeVersion,
    TailoringRun,
    User,
)
from app.db.session import get_db
from app.resumes.storage import ResumeStorage, get_storage

router = APIRouter(tags=["reports"])

# Maps the six download artifacts to how each is served. JSON-report
# artifacts carry the `ReportKind` whose `Report` row holds their payload;
# `tex`/`pdf` have no `ReportKind` (they are storage-backed, not `Report`
# rows) and are handled specially below.
_REPORT_KIND_BY_ARTIFACT: dict[str, ReportKind] = {
    "ats_report": ReportKind.ATS,
    "quality_report": ReportKind.QUALITY,
    "diff_report": ReportKind.DIFF,
}

_MEDIA_TYPES: dict[str, str] = {
    "tex": "text/x-tex",
    "pdf": "application/pdf",
    "ats_report": "application/json",
    "quality_report": "application/json",
    "diff_report": "application/json",
    "linkedin_message": "text/plain",
}

_VALID_ARTIFACTS = frozenset(_MEDIA_TYPES)

_RUN_NOT_FOUND = HTTPException(
    status_code=status.HTTP_404_NOT_FOUND, detail="Tailoring run not found"
)
_ARTIFACT_NOT_FOUND = HTTPException(
    status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found for this run"
)


def _get_owned_run(db: Session, user: User, run_id: str) -> TailoringRun:
    """Same ownership join as ``app.pipeline.routes.get_run``: a run
    belonging to another user (or a nonexistent run) 404s."""
    run = (
        db.query(TailoringRun)
        .join(ResumeVersion, TailoringRun.resume_version_id == ResumeVersion.id)
        .join(MasterResume, ResumeVersion.master_resume_id == MasterResume.id)
        .filter(TailoringRun.id == run_id, MasterResume.user_id == user.id)
        .first()
    )
    if run is None:
        raise _RUN_NOT_FOUND
    return run


def _pdf_storage_key(user: User, output_version: ResumeVersion) -> str:
    """Reconstruct the PDF's storage key.

    ``ResumeVersion`` has no ``pdf_storage_key`` column -- Task 19's
    ``create_version_from_pipeline_result`` (``app/resumes/service.py``)
    only ever derives this key on the fly from the owning user, master
    resume, and version number, and never persists it, so this route
    recomputes the exact same deterministic formula rather than adding a
    migration for this task.
    """
    return f"{user.id}/{output_version.master_resume_id}/v{output_version.version_number}.pdf"


@router.get("/runs/{run_id}/download/{artifact}")
def download_artifact(
    run_id: str,
    artifact: str,
    db: Session = Depends(get_db),
    storage: ResumeStorage = Depends(get_storage),
    user: User = Depends(get_current_user),
) -> Response:
    """Stream one of a completed run's six output artifacts back with the
    appropriate media type. 404s if the run doesn't exist/isn't owned by
    the caller, if ``artifact`` isn't one of the six known kinds, or if the
    run exists but never produced that particular artifact."""
    if artifact not in _VALID_ARTIFACTS:
        raise _ARTIFACT_NOT_FOUND

    run = _get_owned_run(db, user, run_id)
    media_type = _MEDIA_TYPES[artifact]

    if artifact in ("tex", "pdf"):
        output_version = run.output_version
        if output_version is None:
            raise _ARTIFACT_NOT_FOUND
        try:
            if artifact == "tex":
                content = storage.load(output_version.tex_storage_key)
            else:
                content = storage.load(_pdf_storage_key(user, output_version))
        except (FileNotFoundError, OSError) as exc:
            raise _ARTIFACT_NOT_FOUND from exc
        return Response(content=content, media_type=media_type)

    if artifact == "linkedin_message":
        report = (
            db.query(Report)
            .filter(Report.tailoring_run_id == run.id, Report.kind == ReportKind.LINKEDIN)
            .first()
        )
        if report is None:
            raise _ARTIFACT_NOT_FOUND
        message = report.payload_json.get("message", "")
        return Response(content=message, media_type=media_type)

    # The three JSON reports (ats_report/quality_report/diff_report).
    report = (
        db.query(Report)
        .filter(
            Report.tailoring_run_id == run.id,
            Report.kind == _REPORT_KIND_BY_ARTIFACT[artifact],
        )
        .first()
    )
    if report is None:
        raise _ARTIFACT_NOT_FOUND
    return Response(content=json.dumps(report.payload_json).encode("utf-8"), media_type=media_type)
