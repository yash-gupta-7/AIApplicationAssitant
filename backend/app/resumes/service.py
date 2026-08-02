"""Business logic for creating master resumes from an uploaded ``.tex``
file.

A master resume is immutable once created -- this module only ever
*creates* a ``MasterResume`` plus its first ``ResumeVersion`` (version 1).
There is deliberately no update/overwrite path here; later versions are
created by other flows (e.g. tailoring runs) that insert new
``ResumeVersion`` rows rather than mutating existing ones.
"""

from __future__ import annotations

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.models import MasterResume, ResumeVersion, User
from app.diffing.diff_engine import DiffToken, build_word_diff
from app.latex.json_model import ResumeJSON
from app.pipeline.orchestrator import TailoringResult, load_resume_json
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


def get_owned_resume_version(db: Session, user: User, version_id: str) -> ResumeVersion:
    """Return the ``ResumeVersion`` with ``version_id`` iff it belongs (via
    its master resume) to ``user``. Raises ``ResumeVersionNotFoundError``
    otherwise (including when it belongs to someone else) so callers can
    404 uniformly, matching ``_get_owned_master_resume``'s convention.

    Unlike ``list_versions``/``restore_version``, the caller here (the
    tailoring route) only has a bare version id -- not a master resume id
    from the URL -- so ownership is checked by joining through
    ``MasterResume`` instead.
    """
    version = (
        db.query(ResumeVersion)
        .join(MasterResume, ResumeVersion.master_resume_id == MasterResume.id)
        .filter(ResumeVersion.id == version_id, MasterResume.user_id == user.id)
        .first()
    )
    if version is None:
        raise ResumeVersionNotFoundError(version_id)
    return version


def get_owned_version_json(
    db: Session,
    storage: ResumeStorage,
    user: User,
    version_id: str,
) -> ResumeJSON:
    """Return the ``ResumeJSON`` for ``version_id`` iff it belongs (via its
    master resume) to ``user``, reusing
    ``app.pipeline.orchestrator.load_resume_json`` (which prefers the
    populated ``json_snapshot`` and falls back to re-parsing the stored
    ``.tex``, preserving any ``locked`` flags already set) rather than
    duplicating that logic.

    Ownership is checked the same way ``get_owned_resume_version`` (used by
    the tailoring route) checks it -- by a bare version id joined through
    ``MasterResume`` -- rather than requiring a master resume id from the
    URL, since the tailoring UI only has a version id in scope (it navigates
    straight to ``/tailor/[versionId]``, not through a master-resume-scoped
    route). Raises ``ResumeVersionNotFoundError`` if the version does not
    exist or belongs to someone else, so callers can 404 uniformly.
    """
    version = get_owned_resume_version(db, user, version_id)
    return load_resume_json(version, storage)


class SectionDiff(BaseModel):
    """One section's word-level diff between two resume versions."""

    name: str
    word_diff: list[DiffToken]


class VersionCompareResult(BaseModel):
    """The full section-by-section diff between two resume versions."""

    sections: list[SectionDiff]


def _section_text_by_name(resume: ResumeJSON) -> dict[str, str]:
    """Map each section's name to its "full section text": every
    ``TextBlock.text`` in that section, joined in order with a single
    space. Diffing needs one string per section (not per block), so this
    is the reusable seam between ``ResumeJSON`` and ``build_word_diff``.

    If two sections in the same document share a name (rare, but the JSON
    model does not forbid it), their texts are concatenated together under
    that one name -- matching how ``compare_versions`` below identifies
    sections purely by name.
    """
    texts: dict[str, list[str]] = {}
    for section in resume.sections:
        texts.setdefault(section.name, []).append(
            " ".join(block.text for block in section.blocks)
        )
    return {name: " ".join(parts) for name, parts in texts.items()}


def compare_versions(
    db: Session,
    storage: ResumeStorage,
    user: User,
    master_resume_id: str,
    version_id_1: str,
    version_id_2: str,
) -> VersionCompareResult:
    """Diff two versions of the same master resume, section by section.

    Sections are matched by ``name`` across the two versions. A section
    present in one version but not the other is diffed against an empty
    string on the missing side, so it shows up as an all-insert (only in
    version 2) or all-delete (only in version 1) diff rather than being
    silently dropped from the response -- the caller can always account
    for every section name that appears in either version.

    Section order follows version 1's section order, with any section
    names that only exist in version 2 appended after (in version 2's
    order), so the response is deterministic regardless of how the two
    versions diverge.

    Raises ``MasterResumeNotFoundError`` if the master resume does not
    exist or belongs to a different user, and ``ResumeVersionNotFoundError``
    if either version id is not a version of that master resume.
    """
    master_resume = _get_owned_master_resume(db, user, master_resume_id)

    versions = {
        v.id: v
        for v in db.query(ResumeVersion)
        .filter(
            ResumeVersion.master_resume_id == master_resume.id,
            ResumeVersion.id.in_([version_id_1, version_id_2]),
        )
        .all()
    }
    if version_id_1 not in versions:
        raise ResumeVersionNotFoundError(version_id_1)
    if version_id_2 not in versions:
        raise ResumeVersionNotFoundError(version_id_2)

    resume_1 = load_resume_json(versions[version_id_1], storage)
    resume_2 = load_resume_json(versions[version_id_2], storage)

    texts_1 = _section_text_by_name(resume_1)
    texts_2 = _section_text_by_name(resume_2)

    ordered_names = list(texts_1.keys())
    ordered_names += [name for name in texts_2.keys() if name not in texts_1]

    sections = [
        SectionDiff(
            name=name,
            word_diff=build_word_diff(texts_1.get(name, ""), texts_2.get(name, "")),
        )
        for name in ordered_names
    ]
    return VersionCompareResult(sections=sections)


def create_version_from_pipeline_result(
    db: Session,
    storage: ResumeStorage,
    user: User,
    source_version: ResumeVersion,
    result: TailoringResult,
) -> ResumeVersion:
    """Persist a tailoring run's output as a new, append-only
    ``ResumeVersion`` under ``source_version``'s master resume.

    Stores the patched ``.tex`` (and the compiled PDF, when compilation
    succeeded) in ``storage``, and -- unlike ``create_master_resume``/
    ``restore_version``, which still write a placeholder ``{}`` -- actually
    populates ``json_snapshot`` from ``result.new_resume_json``, so a later
    tailoring run against this version can use the fast ``json_snapshot``
    path in ``app.pipeline.orchestrator.load_resume_json`` instead of
    falling back to re-parsing the ``.tex``.
    """
    master_resume_id = source_version.master_resume_id

    latest_version_number = (
        db.query(ResumeVersion.version_number)
        .filter(ResumeVersion.master_resume_id == master_resume_id)
        .order_by(ResumeVersion.version_number.desc())
        .first()[0]
    )
    new_version_number = latest_version_number + 1

    tex_storage_key = f"{user.id}/{master_resume_id}/v{new_version_number}.tex"
    storage.save(tex_storage_key, result.patched_tex.encode("utf-8"))

    if result.pdf_bytes is not None:
        pdf_storage_key = f"{user.id}/{master_resume_id}/v{new_version_number}.pdf"
        storage.save(pdf_storage_key, result.pdf_bytes)

    new_version = ResumeVersion(
        master_resume_id=master_resume_id,
        version_number=new_version_number,
        tex_storage_key=tex_storage_key,
        json_snapshot=result.new_resume_json.model_dump(mode="json"),
        parent_version_id=source_version.id,
    )
    db.add(new_version)
    db.commit()
    db.refresh(new_version)

    return new_version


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
