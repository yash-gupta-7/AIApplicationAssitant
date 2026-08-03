"""End-to-end tailoring pipeline: one ``ResumeVersion`` + one job
description in, a tailored ``.tex``/PDF plus a change report out.

This module owns no logic of its own beyond sequencing; every step is a
call into the module that already implements it (``app.jd.analyzer``,
``app.ranking.section_ranker``, ``app.llm.block_editor``,
``app.validation.validator``, ``app.latex.reassembler``,
``app.latex.compiler``, ``app.diffing.diff_engine``). What it does own is
the *failure policy* between those steps:

* A block whose edit fails validation -- or whose LLM call never produced
  parseable JSON (``BlockEditError``) -- is dropped, not retried further
  and never partially applied: its original text stands, and the reason is
  recorded in ``TailoringResult.rejected_edits``. One bad block never
  costs the run its other edits.
* A resume that fails *whole-document* validation is a different class of
  failure: the damage (a removed section, mutated contact details, a
  gutted word count) is a property of the combination of edits, not of any
  single one. There is no sound way to attribute it to one block, so the
  entire run's edits are discarded and the original resume is returned
  with a single top-level ``rejected_edits`` entry.

Section/block eligibility
-------------------------
Only ``summary``/``bullet``/``project_description`` blocks are ever sent to
the LLM. ``heading`` blocks are the company/title/date lines
(``\\textbf{Software Engineer}, Acme Corp \\hfill 2022--Present``) and
bullet-less section bodies (Skills, Education) -- factual identifiers where
a rephrase carries fabrication risk with no tailoring upside, so they are
skipped structurally rather than being sent out and rejected afterwards.
Education/Certifications are skipped wholesale for the same reason
``app.validation.validator`` re-checks them: they are never eligible.

A block whose raw ``.text`` contains a LaTeX *command* (``\\textbf{...}``,
``\\href{...}{...}``, ``\\emph{...}`` -- as opposed to a mere escape
sequence like ``\\%``) is also ineligible. This is a deliberate, documented
trade-off, not an oversight: ``app.llm.block_editor`` only unescapes escape
sequences before prompting, so command markup would reach the LLM as
literal text while the prompt instructs it to return no LaTeX at all. The
LLM then either strips the markup (formatting silently lost) or returns it
and ``escape_latex_strict`` mangles it on the way back in -- and neither
outcome records a validation violation. Skipping the block fails safe: a
bullet with bold keywords or a link keeps its original wording *and* its
formatting, at the cost of not being tailored. Preserving markup across an
edit (rather than avoiding the block) is the real fix and is deliberately
out of scope here.

Known limitations
-----------------
* The command-syntax exclusion above is conservative: it costs tailoring on
  bullets that use inline formatting, which on some resumes is most of them.
* ``app.validation.validator``'s fabrication check treats LaTeX/math
  fragments in an LLM response (e.g. ``\\log``) as unsupported new content,
  so such an edit is rejected rather than silently accepted -- fail-safe,
  but a false positive.
* Tailoring runs synchronously inside the HTTP request (see
  ``app.pipeline.routes``); a background queue is the natural follow-up.

Ranking
-------
``rank_sections`` decides the *order* sections are processed in (most
JD-relevant first, which matters once a run is budget/time limited), never
*whether* a block is processed. Every eligible, unlocked block is edited on
every run regardless of its section's score.

When ``PipelineDeps.embed`` is ``None`` (the configured LLM provider has no
embeddings support), ranking is skipped entirely and sections are processed
in their natural document order -- this only affects processing order, not
correctness, since ranking was never load-bearing for eligibility.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from app.ats.report import ATSReport, generate_ats_report
from app.db.models import ResumeVersion
from app.diffing.diff_engine import ChangeReport, build_change_report
from app.embeddings.client import EmbeddingClient
from app.latex.compiler import compile_tex
from app.latex.json_model import ResumeJSON, to_resume_json
from app.latex.parser import parse_tex
from app.latex.reassembler import reassemble
from app.linkedin.message import generate_linkedin_message
from app.llm.block_editor import BlockEditError, BlockEditResult, edit_block
from app.llm.client import LLMClient
from app.jd.analyzer import analyze_jd
from app.quality.analyzer import QualityReport, analyze_quality
from app.ranking.section_ranker import rank_sections
from app.resumes.storage import ResumeStorage
from app.validation.validator import build_resume_vocabulary, validate_edit, validate_resume

__all__ = [
    "PipelineDeps",
    "TailoringResult",
    "run_tailoring",
    "load_resume_json",
    "contains_latex_command",
]

# Block kinds the LLM is allowed to rewrite. See the module docstring.
EDITABLE_KINDS = frozenset({"summary", "bullet", "project_description"})

# Sections that are never eligible for editing, matched case-insensitively.
# Mirrors ``app.validation.validator._UNEDITABLE_SECTIONS``; enforced here so
# these blocks are never sent to an LLM at all, and re-checked there as a
# safety net.
UNEDITABLE_SECTIONS = frozenset({"education", "certifications", "certification"})

# A backslash followed by letters -- i.e. a LaTeX *command* (``\textbf``,
# ``\href``, ``\emph``). Single-character escapes (``\%``, ``\&``, ``\_``,
# ``\{`` ...) deliberately do not match: those round-trip cleanly through
# ``unescape_latex``/``escape_latex_strict`` and are safe to edit.
_LATEX_COMMAND_RE = re.compile(r"\\[a-zA-Z]+")

# ...except these three, which are ``escape_latex_strict``'s command-form
# spellings of the plain characters ``\``, ``~`` and ``^``. They are escapes
# wearing a command's clothes, so they must not make a block ineligible.
_ESCAPE_COMMAND_FORMS = (
    "\\textbackslash{}",
    "\\textasciitilde{}",
    "\\textasciicircum{}",
)


def contains_latex_command(text: str) -> bool:
    """True if ``text`` contains LaTeX command markup (not just escapes).

    See the module docstring: blocks carrying command markup are excluded
    from editing, because the block editor's prompt round-trip cannot
    preserve it.
    """
    stripped = text
    for form in _ESCAPE_COMMAND_FORMS:
        stripped = stripped.replace(form, "")
    return _LATEX_COMMAND_RE.search(stripped) is not None


@dataclass
class PipelineDeps:
    """Everything ``run_tailoring`` needs from the outside world.

    Passed as one object so tests can swap in fakes for all of it, and so
    adding a dependency later doesn't churn the ``run_tailoring`` signature.
    ``storage`` is only consulted when the version's ``json_snapshot`` is
    empty (see :func:`load_resume_json`). ``embed`` is ``None`` when the
    configured LLM provider has no embeddings support (e.g. Anthropic,
    Groq) -- section ranking is skipped in that case; see the "Ranking"
    section of this module's docstring.
    """

    llm: LLMClient
    embed: EmbeddingClient | None
    storage: ResumeStorage
    workdir: Path


class TailoringResult(BaseModel):
    """The outcome of one tailoring run.

    ``pdf_bytes`` is ``None`` when compilation failed or was skipped;
    ``compile_log`` says which, and carries ``pdflatex``'s output so a
    failure is diagnosable without re-running the pipeline.

    ``resume_validation_failed`` distinguishes the whole-document validation
    failure (every edit discarded, ``patched_tex`` identical to the input)
    from an ordinary run that simply accepted zero edits -- both have an
    empty ``change_report``, but only the former is a *failure* the caller
    should surface as such instead of persisting a byte-identical new
    version and reporting success. See ``app.pipeline.routes``.
    """

    new_resume_json: ResumeJSON
    patched_tex: str
    pdf_bytes: bytes | None
    change_report: ChangeReport
    rejected_edits: list[str]
    compile_log: str = ""
    ats_report: ATSReport | None = None
    quality_report: QualityReport | None = None
    linkedin_message: str | None = None
    resume_validation_failed: bool = False


def load_resume_json(version: ResumeVersion, storage: ResumeStorage) -> ResumeJSON:
    """Bridge a stored ``ResumeVersion`` to the in-memory ``ResumeJSON``.

    A version carries two representations of its content: ``json_snapshot``
    (the structured model, as written by whichever flow created the version)
    and ``tex_storage_key`` (the raw ``.tex`` bytes, always present and
    always byte-for-byte what the user uploaded). The snapshot is preferred
    when populated, because it preserves any per-block state the model
    carries that re-parsing cannot reconstruct -- notably ``locked``.

    Today's upload/restore paths (``app.resumes.service``) still write
    ``json_snapshot={}``, so the fallback is the live path: read the
    ``.tex`` from storage and run it through the Task 6/7 parser +
    converter. That yields a ``ResumeJSON`` whose ``raw_tex`` is the
    original source and whose blocks carry spans into it -- exactly what
    ``reassemble`` needs.
    """
    snapshot = version.json_snapshot or {}
    if snapshot:
        return ResumeJSON.model_validate(snapshot)
    raw_tex = storage.load(version.tex_storage_key).decode("utf-8")
    return to_resume_json(parse_tex(raw_tex), raw_tex)


def _ordered_sections(resume: ResumeJSON, ranked_names: list[str]):
    """``resume.sections``, most JD-relevant first (unranked sections last)."""
    priority = {name: i for i, name in enumerate(ranked_names)}
    fallback = len(priority)
    return sorted(resume.sections, key=lambda s: priority.get(s.name, fallback))


def _is_eligible(section_name: str, block, locked_block_ids: set[str]) -> bool:
    if section_name.strip().lower() in UNEDITABLE_SECTIONS:
        return False
    if block.kind not in EDITABLE_KINDS:
        return False
    if contains_latex_command(block.text):
        return False
    return not (block.locked or block.id in locked_block_ids)


def _restore_locked_flags(original: ResumeJSON, reparsed: ResumeJSON) -> None:
    """Re-apply each block's ``locked`` flag from ``original`` onto ``reparsed``, in place.

    ``reparsed`` comes from re-running the parser over ``patched_tex`` (see
    the bottom of :func:`run_tailoring`), which reconstructs every
    ``TextBlock`` from scratch and always defaults ``locked`` to ``False`` --
    it has no way to know what the pre-edit model had recorded, since
    ``locked`` is state that lives only in the JSON model, never in the
    ``.tex`` source itself. Left uncorrected, every user's lock setting on a
    resume would silently reset after one tailoring run.

    This relies on block ids being stable across the reparse: a run only
    changes block *text*, never section/bullet layout, and
    ``app.latex.json_model.to_resume_json`` derives each id purely from a
    block's section name and its position within that section
    (``section_block_id``), so the same structure reparsed yields the same
    ids.
    """
    locked_ids = {
        block.id for section in original.sections for block in section.blocks if block.locked
    }
    if not locked_ids:
        return
    for section in reparsed.sections:
        for block in section.blocks:
            if block.id in locked_ids:
                block.locked = True


def _apply_edits(resume: ResumeJSON, edits: dict[str, str]) -> ResumeJSON:
    """A copy of ``resume`` with each named block's ``text`` replaced.

    Spans are left pointing at ``raw_tex`` as-is: this candidate exists to
    be handed to ``validate_resume``, which compares text and structure
    only. The authoritative patched document comes from ``reassemble``,
    which splices into the *original* model's spans.
    """
    candidate = resume.model_copy(deep=True)
    for section in candidate.sections:
        for block in section.blocks:
            if block.id in edits:
                block.text = edits[block.id]
    return candidate


def apply_selected_edits(
    original: ResumeJSON,
    change_report: list[dict],
    accepted_block_ids: set[str],
    workdir: Path,
) -> TailoringResult:
    """Rebuild a tailored resume keeping only a user-approved subset of a
    completed run's already-validated edits; every other edited block
    reverts to its original text.

    ``change_report`` is a completed run's already-persisted diff-report
    payload (``{block_id, original, updated, reason, word_diff}`` dicts,
    per ``app.diffing.diff_engine.ChangeReportEntry``) -- every entry in it
    already passed ``validate_edit``/``validate_resume`` when the run first
    ran, so there is no re-validation here. This only decides which of
    those already-approved edits to actually keep; a user rejecting an
    edit is choosing to keep the original wording, never introducing new,
    unvalidated content.
    """
    staged = {
        entry["block_id"]: entry["updated"]
        for entry in change_report
        if entry["block_id"] in accepted_block_ids
    }
    patched_tex = reassemble(original, staged)
    compiled = compile_tex(patched_tex, workdir)
    new_resume_json = to_resume_json(parse_tex(patched_tex), patched_tex)
    _restore_locked_flags(original, new_resume_json)

    kept = [entry for entry in change_report if entry["block_id"] in accepted_block_ids]

    return TailoringResult(
        new_resume_json=new_resume_json,
        patched_tex=patched_tex,
        pdf_bytes=compiled.pdf_bytes,
        change_report=kept,
        rejected_edits=[],
        compile_log=compiled.log,
    )


def run_tailoring(
    resume_version: ResumeVersion,
    jd_text: str,
    intensity: str,
    locked_block_ids: set[str],
    deps: PipelineDeps,
    company: str | None = None,
    recruiter_name: str | None = None,
    hiring_manager_name: str | None = None,
) -> TailoringResult:
    """Tailor ``resume_version``'s resume against ``jd_text``.

    Sequence: load the resume -> analyze the JD -> rank sections (ordering
    only) -> per eligible block, LLM edit + per-edit validation -> whole
    resume validation -> reassemble -> compile -> change report. See the
    module docstring for the failure policy at each stage.

    ``company``/``recruiter_name``/``hiring_manager_name`` are optional and
    only used to personalize the bonus LinkedIn outreach message (Task 21);
    they have no effect on the tailored resume itself. ``recruiter_name`` is
    preferred when both a recruiter and a hiring manager name are given,
    since ``generate_linkedin_message`` only accepts a single name to
    address the message to.

    ``ats_report``/``quality_report`` are pure heuristics over
    ``new_resume_json``/``jd`` -- they need no compiled PDF at all, so they
    are generated unconditionally once the pipeline reaches this point,
    regardless of ``compiled.success``. ``linkedin_message`` is gated on
    ``compiled.success`` instead: it costs a real LLM call, and only makes
    sense to spend on a run that actually produced a usable resume. The
    LinkedIn message is also a best-effort bonus feature (see
    ``app.linkedin.message`` module docstring): if
    ``generate_linkedin_message`` raises for any reason -- our own
    ``LinkedInMessageError`` after exhausting its retry/fallback logic, or
    an arbitrary provider-SDK exception (rate limit, timeout, transient
    network error) surfacing straight out of ``deps.llm.complete`` -- that
    failure is swallowed here and ``linkedin_message`` is left ``None``
    rather than failing the whole tailoring run over a non-critical
    feature.
    """
    original = load_resume_json(resume_version, deps.storage)
    jd = analyze_jd(jd_text, deps.llm)
    ranked = rank_sections(original, jd, deps.embed) if deps.embed is not None else []

    staged: dict[str, str] = {}
    accepted: list[BlockEditResult] = []
    rejected_edits: list[str] = []

    # Computed once per run, not per block: a word is licensed if it
    # traces back to ANY block in the original resume, not just the one
    # being edited (see `build_resume_vocabulary`'s docstring for why --
    # found via live testing that models naturally reuse a resume's own
    # established vocabulary across bullets when tailoring).
    resume_vocabulary = build_resume_vocabulary(original)

    for section in _ordered_sections(original, [r.section_name for r in ranked]):
        for block in section.blocks:
            if not _is_eligible(section.name, block, locked_block_ids):
                continue
            try:
                result = edit_block(block, jd, intensity, deps.llm)
            except BlockEditError as exc:
                rejected_edits.append(f"{block.id}: LLM edit failed: {exc}")
                continue

            verdict = validate_edit(block, result, resume_vocabulary)
            if not verdict.passed:
                rejected_edits.append(f"{block.id}: {'; '.join(verdict.violations)}")
                continue
            if result.updated_text == block.text:
                # The LLM chose not to change anything; nothing to stage and
                # nothing to report.
                continue

            staged[block.id] = result.updated_text
            accepted.append(result)

    candidate = _apply_edits(original, staged)
    resume_verdict = validate_resume(original, candidate)
    if not resume_verdict.passed:
        # Not attributable to any one block -- discard the whole run's edits.
        return TailoringResult(
            new_resume_json=original,
            patched_tex=original.raw_tex,
            pdf_bytes=None,
            change_report=[],
            rejected_edits=[
                "resume-level validation failed: " + "; ".join(resume_verdict.violations)
            ],
            compile_log="skipped: resume-level validation failed, no edits applied",
            resume_validation_failed=True,
        )

    patched_tex = reassemble(original, staged)
    compiled = compile_tex(patched_tex, deps.workdir)

    # Re-derived from the patched source rather than returned as the
    # plain-text `candidate`, so the returned model keeps the invariant
    # every other consumer relies on: `block.text` is a raw slice of
    # `raw_tex` at `block.latex_span`. That reparse has no way to recover
    # `locked`, so it is restored from `original` by block id afterward.
    new_resume_json = to_resume_json(parse_tex(patched_tex), patched_tex)
    _restore_locked_flags(original, new_resume_json)

    ats_report = generate_ats_report(new_resume_json, jd)
    quality_report = analyze_quality(new_resume_json)
    linkedin_message: str | None = None
    if compiled.success:
        try:
            linkedin_message = generate_linkedin_message(
                new_resume_json,
                jd,
                company,
                recruiter_name or hiring_manager_name,
                deps.llm,
            )
        except Exception:
            # Best-effort bonus feature -- see the docstring above. A run
            # that produced a perfectly good tailored resume should not be
            # turned into a failure just because the recruiter outreach
            # message couldn't be generated. Deliberately broad: besides
            # our own `LinkedInMessageError`, `deps.llm.complete` can raise
            # arbitrary provider-SDK exceptions (rate limits, timeouts,
            # transient network errors) that have no business crashing an
            # otherwise-successful tailoring run over a non-critical extra.
            linkedin_message = None

    return TailoringResult(
        new_resume_json=new_resume_json,
        patched_tex=patched_tex,
        pdf_bytes=compiled.pdf_bytes,
        change_report=build_change_report(accepted),
        rejected_edits=rejected_edits,
        compile_log=compiled.log,
        ats_report=ats_report,
        quality_report=quality_report,
        linkedin_message=linkedin_message,
    )
