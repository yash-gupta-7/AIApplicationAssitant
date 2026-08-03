"""Tailoring run HTTP routes: kick off a pipeline run and poll its result.

Synchronous for MVP: ``POST /resumes/{version_id}/tailor`` runs the whole
``app.pipeline.orchestrator.run_tailoring`` pipeline inline within the
request and returns only after it has completed (or failed) -- there is no
background queue/worker. ``GET /runs/{run_id}`` exists purely so a client
polling loop works unchanged if a queue is introduced later; today, by the
time it is first called, the run it asks about has already finished.

Known limitation: concurrency
-----------------------------
Because ``tailor_resume`` runs the entire pipeline inline, one tailoring
request occupies its worker for the whole run -- several LLM round-trips per
block plus two ``pdflatex`` passes, i.e. tens of seconds to minutes. Since
the endpoint is a plain ``def`` (not ``async def``), FastAPI runs it in the
threadpool rather than blocking the event loop outright, but the practical
ceiling is still low: a handful of concurrent tailoring runs will exhaust
the threadpool and starve every other request, and the client has no way to
survive a disconnect or a deploy mid-run. A background job queue (Celery/RQ/
arq + a worker process), with ``POST /tailor`` enqueueing and returning
immediately and ``GET /runs/{run_id}`` reporting real progress, is the
natural follow-up. It is explicitly out of scope for the MVP (see the
spec's "Out of Scope" list), which is why the polling-shaped API above
already exists: adopting a queue should not change the HTTP contract.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.auth.deps import get_current_user
from app.config import settings
from app.db.models import (
    JobDescription,
    JobDescriptionSourceType,
    MasterResume,
    Report,
    ReportKind,
    ResumeVersion,
    TailoringIntensity,
    TailoringRun,
    TailoringRunStatus,
    User,
)
from app.db.session import get_db
from app.embeddings.client import EmbeddingClient, EmbeddingClientError, OpenAIEmbeddingClient
from app.jd.extractors import JDExtractionError, extract_text
from app.llm.client import LLMClient, get_llm_client
from app.pipeline.orchestrator import PipelineDeps, run_tailoring
from app.resumes.service import (
    ResumeVersionNotFoundError,
    create_version_from_pipeline_result,
    get_owned_resume_version,
)
from app.resumes.storage import ResumeStorage, get_storage

router = APIRouter(tags=["pipeline"])


class TailorResumeResponse(BaseModel):
    """Response body after kicking off a tailoring run."""

    run_id: str


class TailoringRunResponse(BaseModel):
    """Response body for polling a tailoring run's status/result."""

    status: str
    new_version_id: str | None = None
    change_report: list[dict] | None = None
    rejected_edits: list[str] | None = None


def get_llm_client_dependency() -> LLMClient:
    """Construct the real, provider-backed ``LLMClient`` for production use.

    A separate, importable function (rather than an inline lambda) so tests
    can target it directly via ``app.dependency_overrides``.
    """
    return get_llm_client(settings)


def get_embedding_client_dependency() -> EmbeddingClient:
    """Construct the real, provider-backed ``EmbeddingClient`` for production
    use. See ``get_llm_client_dependency`` for why this is its own function.

    ``OpenAIEmbeddingClient`` is the only ``EmbeddingClient`` implementation
    that exists today -- there is no embeddings-provider factory analogous to
    ``get_llm_client`` (Task 12) elsewhere in the codebase. Under
    ``LLM_PROVIDER=anthropic`` this endpoint therefore has no working
    embedding provider at all: ``OpenAIEmbeddingClient.__init__`` raises
    ``EmbeddingClientError``. Since this raise happens during FastAPI
    dependency resolution, it fires before auth/ownership checks run, so
    every call to this endpoint under an Anthropic configuration fails here.
    Turning that into a clear 503 (below) is a stopgap, not a fix -- building
    a real multi-provider embeddings factory is out of scope for this task
    and left for whichever future task adds Anthropic-side embeddings
    support (or a non-embedding-based ranking path).
    """
    try:
        return OpenAIEmbeddingClient()
    except EmbeddingClientError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embeddings are not configured for the current LLM provider.",
        ) from exc


def save_report(db: Session, tailoring_run_id: str, kind: ReportKind, payload: dict) -> Report:
    """Insert one ``Report`` row for ``tailoring_run_id``.

    Shared by this task's ``diff`` report and, once Tasks 20-22 land, the
    ``ats``/``quality``/``linkedin`` reports they generate -- callers only
    need to supply the ``kind`` and a JSON-serializable ``payload``.
    """
    report = Report(tailoring_run_id=tailoring_run_id, kind=kind, payload_json=payload)
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def _extract_jd_text(jd_text: str | None, jd_file: UploadFile | None) -> str:
    """Resolve the job description's plain text from whichever of
    ``jd_text``/``jd_file`` was supplied, reusing Task 11's extraction
    logic (``app.jd.extractors.extract_text``) rather than duplicating it.
    """
    if jd_text is not None and jd_text.strip():
        return extract_text("paste", jd_text)

    if jd_file is not None:
        filename = (jd_file.filename or "").lower()
        if filename.endswith(".pdf"):
            source_type = "pdf"
        elif filename.endswith(".docx"):
            source_type = "docx"
        else:
            source_type = "txt"
        content = jd_file.file.read()
        try:
            return extract_text(source_type, content)
        except JDExtractionError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "Could not parse the uploaded job description file -- it "
                    "may be corrupted or not a valid PDF/DOCX/TXT file."
                ),
            ) from exc

    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail="Either 'jd_text' or 'jd_file' is required.",
    )


@router.post(
    "/resumes/{version_id}/tailor",
    response_model=TailorResumeResponse,
    status_code=status.HTTP_201_CREATED,
)
def tailor_resume(
    version_id: str,
    intensity: str = Form(...),
    locked_block_ids: str = Form(""),
    jd_text: str | None = Form(None),
    company: str | None = Form(None),
    recruiter_name: str | None = Form(None),
    hiring_manager_name: str | None = Form(None),
    jd_file: UploadFile | None = File(None),
    db: Session = Depends(get_db),
    storage: ResumeStorage = Depends(get_storage),
    llm: LLMClient = Depends(get_llm_client_dependency),
    embed: EmbeddingClient = Depends(get_embedding_client_dependency),
    user: User = Depends(get_current_user),
) -> TailorResumeResponse:
    """Run the tailoring pipeline against ``version_id`` synchronously, and
    persist a ``TailoringRun``, a new ``ResumeVersion`` (on success), and a
    ``diff`` ``Report``.

    ``locked_block_ids`` is a comma-separated string of block ids (empty
    string means none locked). Returns 404 if ``version_id`` does not exist
    or does not belong to the current user (never 403, matching Task 5's
    established convention).
    """
    try:
        source_version = get_owned_resume_version(db, user, version_id)
    except ResumeVersionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Resume version not found"
        ) from exc

    try:
        resolved_intensity = TailoringIntensity(intensity)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid intensity: {intensity!r}",
        ) from exc

    raw_jd_text = _extract_jd_text(jd_text, jd_file)
    jd_source_type = (
        JobDescriptionSourceType.PASTE
        if jd_text is not None and jd_text.strip()
        else JobDescriptionSourceType.FILE
    )

    job_description = JobDescription(
        user_id=user.id,
        source_type=jd_source_type,
        raw_text=raw_jd_text,
        company=company,
        recruiter_name=recruiter_name,
        hiring_manager_name=hiring_manager_name,
    )
    db.add(job_description)
    db.commit()
    db.refresh(job_description)

    locked_ids = {block_id.strip() for block_id in locked_block_ids.split(",") if block_id.strip()}

    run = TailoringRun(
        resume_version_id=source_version.id,
        job_description_id=job_description.id,
        intensity=resolved_intensity,
        locked_sections=sorted(locked_ids),
        status=TailoringRunStatus.RUNNING,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    try:
        with tempfile.TemporaryDirectory() as workdir:
            deps = PipelineDeps(llm=llm, embed=embed, storage=storage, workdir=Path(workdir))

            result = run_tailoring(
                source_version,
                raw_jd_text,
                resolved_intensity.value,
                locked_ids,
                deps,
                company=company,
                recruiter_name=recruiter_name,
                hiring_manager_name=hiring_manager_name,
            )

            # A resume-level validation failure means every edit was
            # discarded and `patched_tex` is byte-identical to the source
            # version, so persisting a new ResumeVersion would add a
            # meaningless duplicate to the user's history -- and reporting
            # COMPLETE would show a green "done" for a run that produced
            # nothing, burying the actual reason in `rejected_edits`. The
            # diff report is still written so `GET /runs/{run_id}` can show
            # why it failed.
            new_version = (
                None
                if result.resume_validation_failed
                else create_version_from_pipeline_result(
                    db, storage, user, source_version, result
                )
            )

            save_report(
                db,
                run.id,
                ReportKind.DIFF,
                {
                    "change_report": [
                        entry.model_dump(mode="json") for entry in result.change_report
                    ],
                    "rejected_edits": result.rejected_edits,
                },
            )

            # ATS/quality are pure heuristics over the tailored resume and
            # are produced regardless of compile success; LinkedIn is only
            # produced when compilation succeeded (see `run_tailoring`'s
            # docstring). Each is persisted only if the pipeline actually
            # produced it, so a run whose compile failed/was skipped simply
            # has no `linkedin` Report row (the download route 404s on that,
            # same as a nonexistent run/artifact) but still gets its
            # ats/quality reports.
            if result.ats_report is not None:
                save_report(
                    db, run.id, ReportKind.ATS, result.ats_report.model_dump(mode="json")
                )
            if result.quality_report is not None:
                save_report(
                    db,
                    run.id,
                    ReportKind.QUALITY,
                    result.quality_report.model_dump(mode="json"),
                )
            if result.linkedin_message is not None:
                save_report(
                    db, run.id, ReportKind.LINKEDIN, {"message": result.linkedin_message}
                )

            if new_version is None:
                run.status = TailoringRunStatus.FAILED
            else:
                run.status = TailoringRunStatus.COMPLETE
                run.output_version_id = new_version.id
            db.commit()
    except Exception:
        # Covers failures both in the pipeline itself (``run_tailoring``) and
        # in the subsequent persistence step (``create_version_from_pipeline_result``,
        # the status/report writes) -- either way the run must not be left
        # stuck in RUNNING forever for a client polling ``GET /runs/{run_id}``.
        run.status = TailoringRunStatus.FAILED
        db.commit()
        raise

    return TailorResumeResponse(run_id=run.id)


@router.get("/runs/{run_id}", response_model=TailoringRunResponse)
def get_run(
    run_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> TailoringRunResponse:
    """Poll a ``TailoringRun``'s status and (once complete) its result.

    Ownership is checked by joining through the run's resume version's
    master resume; a run belonging to another user 404s, matching Task 5's
    convention.
    """
    run = (
        db.query(TailoringRun)
        .join(ResumeVersion, TailoringRun.resume_version_id == ResumeVersion.id)
        .join(MasterResume, ResumeVersion.master_resume_id == MasterResume.id)
        .filter(TailoringRun.id == run_id, MasterResume.user_id == user.id)
        .first()
    )
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tailoring run not found")

    diff_report = (
        db.query(Report)
        .filter(Report.tailoring_run_id == run.id, Report.kind == ReportKind.DIFF)
        .first()
    )
    payload = diff_report.payload_json if diff_report is not None else {}

    return TailoringRunResponse(
        status=run.status.value,
        new_version_id=run.output_version_id,
        change_report=payload.get("change_report"),
        rejected_edits=payload.get("rejected_edits"),
    )
