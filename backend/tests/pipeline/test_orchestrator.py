"""End-to-end tests for the tailoring pipeline orchestrator.

Everything except LaTeX compilation is exercised against fakes: a
``FakeLLMClient`` that returns canned per-block responses keyed on the text
it is asked to rewrite, and a ``FakeEmbeddingClient`` that returns
deterministic vectors. No real LLM/embedding API is called.

Compilation is the one step that shells out to a real binary
(``pdflatex``). The pipeline always *calls* ``compile_tex``; only the
assertion that a real PDF came back is marked ``requires_latex``, so the
full orchestration logic (analyze -> rank -> edit -> validate -> reassemble)
is verified in environments with no TeX distribution installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.db.models import ResumeVersion
from app.latex.json_model import ResumeJSON, TextBlock, to_resume_json
from app.latex.parser import parse_tex
from app.pipeline.orchestrator import PipelineDeps, run_tailoring

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_resume.tex"

JD_TEXT = (
    "Senior Backend Engineer. You will own distributed services, reduce "
    "latency, and drive migrations of data pipelines."
)

JD_JSON = json.dumps(
    {
        "skills": ["Python", "distributed systems"],
        "technologies": ["Python", "FastAPI", "PostgreSQL"],
        "responsibilities": ["own distributed services", "drive migrations"],
        "seniority": "Senior",
        "ats_keywords": ["distributed", "latency", "migration"],
    }
)

# Canned rewrites keyed by a distinctive substring of the block being
# edited. Every rewrite below only reuses words already present in the
# original block (plus ordinary resume verbs), so `validate_edit` accepts
# them -- except where a test deliberately fabricates.
SAFE_EDITS: dict[str, tuple[str, str]] = {
    "job-scheduling": (
        "Built and shipped a distributed job-scheduling service handling 2M+ tasks/day.",
        "Surfaced the distributed-systems keyword from the JD.",
    ),
    "p95 latency": (
        "Improved API p95 latency by 40% through query optimization and caching.",
        "Led with the latency impact the JD asks for.",
    ),
    "billing": (
        "Drove migration of the billing and reporting pipeline to event-driven ingestion.",
        "Emphasized the migration ownership the JD calls out.",
    ),
    "nightly batch": (
        "Reduced nightly batch runtime using an index on user_id.",
        "Tightened the phrasing around the runtime win.",
    ),
    "tailors LaTeX": (
        "Delivered an AI-driven pipeline that tailors LaTeX resumes to job descriptions.",
        "Framed the project as delivery ownership.",
    ),
    "byte-for-byte": (
        "Maintained byte-for-byte fidelity via a span-tracking parser and reassembler.",
        "Highlighted the fidelity guarantee.",
    ),
}

# `nightly batch` is present in `SAFE_EDITS` but is never actually sent to
# the LLM: its source text is
# `Cut nightly batch runtime from $O(n^2)$ to $O(n \\log n)$ ...`, which
# contains LaTeX command markup (`\\log`), and the orchestrator marks any
# such block ineligible (see `contains_latex_command` and the orchestrator
# module docstring). Assertions about how many edits a run produced count
# `EDITABLE_SAFE_EDITS`, not `SAFE_EDITS`.
INELIGIBLE_EDIT_KEYS = frozenset({"nightly batch"})

EDITABLE_SAFE_EDITS = {
    key: value for key, value in SAFE_EDITS.items() if key not in INELIGIBLE_EDIT_KEYS
}

FABRICATED_EDIT = (
    "Improved API p95 latency by 40% using Kubernetes and Terraform.",
    "Aligned with the JD's infrastructure stack.",
)

# Rewrites built entirely out of `app.validation.validator._STOPWORDS` (so
# each individual edit passes `validate_edit`'s fabrication check on its
# own) but drastically shorter than the original block -- enough that
# applying all of them at once trips `validate_resume`'s whole-document
# word-count floor (`MIN_WORD_COUNT_RATIO`), even though no single edit is
# rejectable by itself. Used to exercise the resume-level-discard branch.
DESTRUCTIVE_EDITS: dict[str, tuple[str, str]] = {
    "job-scheduling": ("Built and shipped.", "Shortened for the test."),
    "p95 latency": ("Reduced and improved.", "Shortened for the test."),
    "billing": ("Led and drove.", "Shortened for the test."),
    "nightly batch": ("Cut and reduced.", "Shortened for the test."),
    "tailors LaTeX": ("Built and shipped.", "Shortened for the test."),
    "byte-for-byte": ("Maintained and used.", "Shortened for the test."),
}


class FakeLLMClient:
    """Test double for ``LLMClient``.

    Returns the JD analysis JSON for the analyzer's system prompt, and a
    canned block-edit JSON response for every other call, chosen by
    matching a key from ``edits`` against the block text in the user
    prompt. Records which blocks it was asked about.

    ``unparseable`` names keys (matched the same way as ``edits``) whose
    every call returns a non-JSON string instead of a canned response --
    used to force ``app.llm.block_editor.edit_block`` to exhaust its
    retries and raise ``BlockEditError`` for that one block.

    ``raise_on_linkedin`` makes the LinkedIn-message system prompt raise a
    generic (non-``LinkedInMessageError``) exception instead of returning a
    response -- used to reproduce a real production incident: a raw
    provider-SDK exception (e.g. ``openai.RateLimitError``) from
    ``generate_linkedin_message``'s own ``llm.complete`` call must not
    crash an otherwise-successful tailoring run.
    """

    def __init__(
        self,
        edits: dict[str, tuple[str, str]],
        unparseable: frozenset[str] = frozenset(),
        raise_on_linkedin: bool = False,
    ) -> None:
        self._edits = edits
        self._unparseable = unparseable
        self._raise_on_linkedin = raise_on_linkedin
        self.edited_texts: list[str] = []

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        if "job description analyzer" in system:
            return JD_JSON
        if "LinkedIn outreach message" in system:
            if self._raise_on_linkedin:
                raise RuntimeError("simulated provider-SDK failure (e.g. rate limit)")
            return (
                "Hi, I came across this role and was impressed by the team's work. "
                "With my background in backend systems and API performance, I think "
                "there could be a strong fit here. I would welcome the chance to "
                "learn more about the position and share how my experience aligns "
                "with what you're building. Thank you for your time, and I look "
                "forward to hearing from you. Best regards."
            )
        self.edited_texts.append(user)
        for key in self._unparseable:
            if key in user:
                return "not valid json"
        for key, (updated_text, reason) in self._edits.items():
            if key in user:
                return json.dumps({"updated_text": updated_text, "reason": reason})
        raise AssertionError(f"FakeLLMClient has no canned edit for prompt:\n{user}")


class FakeEmbeddingClient:
    """Deterministic ``EmbeddingClient``: a crude bag-of-characters vector.

    Real relevance is irrelevant here -- the orchestrator must process every
    eligible block regardless of rank -- but the vectors must be stable and
    non-zero so `rank_sections` produces a meaningful ordering.
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [
            [float(text.lower().count(c)) for c in "abcdefghijklmnopqrstuvwxyz"]
            for text in texts
        ]


class FakeStorage:
    """In-memory ``ResumeStorage``."""

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self.blobs = dict(blobs)

    def save(self, key: str, content: bytes) -> str:
        self.blobs[key] = content
        return key

    def load(self, key: str) -> bytes:
        return self.blobs[key]


class ExplodingStorage:
    """A ``ResumeStorage`` double that fails the test if ever touched.

    Used to prove ``load_resume_json`` took the ``json_snapshot`` bridge
    path rather than falling back to reading ``.tex`` from storage.
    """

    def save(self, key: str, content: bytes) -> str:
        raise AssertionError("storage.save should not be called by run_tailoring")

    def load(self, key: str) -> bytes:
        raise AssertionError(
            "storage.load should not be called when json_snapshot is populated"
        )


@pytest.fixture(scope="module")
def fixture_tex() -> str:
    return FIXTURE_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def original(fixture_tex: str) -> ResumeJSON:
    return to_resume_json(parse_tex(fixture_tex), fixture_tex)


@pytest.fixture()
def resume_version(fixture_tex: str) -> ResumeVersion:
    return ResumeVersion(
        id="version-1",
        master_resume_id="master-1",
        version_number=1,
        tex_storage_key="user/master-1/v1.tex",
        json_snapshot={},
    )


@pytest.fixture()
def storage(fixture_tex: str) -> FakeStorage:
    return FakeStorage({"user/master-1/v1.tex": fixture_tex.encode("utf-8")})


def deps_for(llm: FakeLLMClient, storage: FakeStorage, workdir: Path) -> PipelineDeps:
    return PipelineDeps(
        llm=llm, embed=FakeEmbeddingClient(), storage=storage, workdir=workdir
    )


def blocks_by_id(resume: ResumeJSON) -> dict[str, TextBlock]:
    return {b.id: b for section in resume.sections for b in section.blocks}


def block_id_containing(resume: ResumeJSON, needle: str) -> str:
    for section in resume.sections:
        for block in section.blocks:
            if needle in block.text:
                return block.id
    raise AssertionError(f"no block in the fixture contains {needle!r}")


def section_named(resume: ResumeJSON, name: str):
    for section in resume.sections:
        if section.name == name:
            return section
    raise AssertionError(f"no section named {name!r}")


def test_run_tailoring_end_to_end_with_fakes(resume_version, storage, original, tmp_path):
    llm = FakeLLMClient(SAFE_EDITS)

    result = run_tailoring(
        resume_version=resume_version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=deps_for(llm, storage, tmp_path),
    )

    assert result.rejected_edits == []
    # Every safe edit was accepted: one change-report entry each.
    assert len(result.change_report) == len(EDITABLE_SAFE_EDITS)
    assert {entry.block_id for entry in result.change_report} == {
        block_id_containing(original, key) for key in EDITABLE_SAFE_EDITS
    }
    for entry in result.change_report:
        assert entry.reason
        assert entry.original != entry.updated
        assert any(token.op != "equal" for token in entry.word_diff)

    # The tailored model differs from the original only in the edited blocks.
    edited_ids = {entry.block_id for entry in result.change_report}
    new_blocks = blocks_by_id(result.new_resume_json)
    old_blocks = blocks_by_id(original)
    assert set(new_blocks) == set(old_blocks)
    for block_id, block in old_blocks.items():
        if block_id in edited_ids:
            assert new_blocks[block_id].text != block.text
        else:
            assert new_blocks[block_id].text == block.text

    # Untouchable content survives byte-identically.
    assert result.new_resume_json.contact == original.contact
    for name in ("Education", "Skills"):
        assert [b.text for b in section_named(result.new_resume_json, name).blocks] == [
            b.text for b in section_named(original, name).blocks
        ]
    assert "\\contact{Jane Doe}{jane.doe@example.com}" in result.patched_tex
    assert "B.S. in Computer Science, State University" in result.patched_tex
    # A rewrite's plain-text `%` is re-escaped for LaTeX on the way back in.
    assert "Improved API p95 latency by 40\\%" in result.patched_tex


def test_run_tailoring_skips_ranking_gracefully_when_embed_is_none(
    resume_version, storage, original, tmp_path
):
    """``embed=None`` (no embeddings-capable provider configured, e.g. a
    Groq/Anthropic-only setup) must not fail the run -- ranking only
    decides processing order, never eligibility, so the run should proceed
    with every eligible block still edited, just in natural document order.
    """
    llm = FakeLLMClient(SAFE_EDITS)

    result = run_tailoring(
        resume_version=resume_version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=PipelineDeps(llm=llm, embed=None, storage=storage, workdir=tmp_path),
    )

    assert result.rejected_edits == []
    assert len(result.change_report) == len(EDITABLE_SAFE_EDITS)


def test_run_tailoring_survives_a_raw_exception_from_linkedin_message_generation(
    resume_version, storage, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """Regression test for a real production incident: Groq's SDK raised
    ``openai.RateLimitError`` (429) from inside
    ``generate_linkedin_message``'s own ``llm.complete`` call, and because
    the orchestrator only caught ``LinkedInMessageError``, that raw
    provider-SDK exception propagated all the way out of ``run_tailoring``
    and turned an otherwise fully-successful, already-compiled tailoring
    run into an unhandled 500. The LinkedIn message is a non-critical bonus
    feature and must never take the rest of a good run down with it.

    Forces ``compiled.success`` via monkeypatch (not a real ``pdflatex``)
    so the LinkedIn-generation branch, which is gated on compile success,
    is actually reached in this sandbox.
    """
    from app.latex.compiler import CompileResult
    from app.pipeline import orchestrator

    monkeypatch.setattr(
        orchestrator,
        "compile_tex",
        lambda tex, workdir: CompileResult(success=True, pdf_bytes=b"%PDF-fake", log=""),
    )

    llm = FakeLLMClient(SAFE_EDITS, raise_on_linkedin=True)

    result = run_tailoring(
        resume_version=resume_version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=deps_for(llm, storage, tmp_path),
    )

    # The run itself still succeeds end-to-end...
    assert result.rejected_edits == []
    assert len(result.change_report) == len(EDITABLE_SAFE_EDITS)
    assert result.pdf_bytes == b"%PDF-fake"
    # ...and the LinkedIn message degrades to None rather than crashing it.
    assert result.linkedin_message is None


@pytest.mark.requires_latex
def test_run_tailoring_end_to_end_produces_a_pdf(resume_version, storage, tmp_path):
    llm = FakeLLMClient(SAFE_EDITS)

    result = run_tailoring(
        resume_version=resume_version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=deps_for(llm, storage, tmp_path),
    )

    assert result.pdf_bytes is not None, result.compile_log
    assert result.pdf_bytes[:4] == b"%PDF"


def test_run_tailoring_rejects_and_reports_fabricated_edit(
    resume_version, storage, original, tmp_path
):
    edits = dict(SAFE_EDITS, **{"p95 latency": FABRICATED_EDIT})
    llm = FakeLLMClient(edits)
    fabricated_id = block_id_containing(original, "p95 latency")

    result = run_tailoring(
        resume_version=resume_version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=deps_for(llm, storage, tmp_path),
    )

    assert any(fabricated_id in entry for entry in result.rejected_edits)
    assert any("Kubernetes" in entry for entry in result.rejected_edits)

    # The rejected block keeps its original text everywhere.
    new_blocks = blocks_by_id(result.new_resume_json)
    old_blocks = blocks_by_id(original)
    assert new_blocks[fabricated_id].text == old_blocks[fabricated_id].text
    assert "Kubernetes" not in result.patched_tex
    assert "Terraform" not in result.patched_tex

    # ...and the other edits still went through.
    report_ids = {entry.block_id for entry in result.change_report}
    assert fabricated_id not in report_ids
    assert len(report_ids) == len(EDITABLE_SAFE_EDITS) - 1
    for block_id in report_ids:
        assert new_blocks[block_id].text != old_blocks[block_id].text


def test_run_tailoring_skips_locked_blocks(resume_version, storage, original, tmp_path):
    llm = FakeLLMClient(SAFE_EDITS)
    locked_id = block_id_containing(original, "billing")

    result = run_tailoring(
        resume_version=resume_version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids={locked_id},
        deps=deps_for(llm, storage, tmp_path),
    )

    assert result.rejected_edits == []
    assert locked_id not in {entry.block_id for entry in result.change_report}
    assert len(result.change_report) == len(EDITABLE_SAFE_EDITS) - 1

    new_blocks = blocks_by_id(result.new_resume_json)
    assert new_blocks[locked_id].text == blocks_by_id(original)[locked_id].text
    assert "Led migration of the billing" in result.patched_tex
    # A locked block is never sent to the LLM at all.
    assert not any("billing" in prompt for prompt in llm.edited_texts)


def test_run_tailoring_discards_whole_run_on_resume_level_validation_failure(
    resume_version, storage, original, tmp_path
):
    """The most destructive path: every individual edit passes
    ``validate_edit`` (each rewrite reuses only stopwords, so nothing is
    fabricated), but applying all of them collapses the resume's total word
    count below ``MIN_WORD_COUNT_RATIO``. That failure isn't attributable to
    any single block, so the whole run's staged edits must be discarded and
    the original resume returned untouched.
    """
    llm = FakeLLMClient(DESTRUCTIVE_EDITS)

    result = run_tailoring(
        resume_version=resume_version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=deps_for(llm, storage, tmp_path),
    )

    assert result.change_report == []
    assert result.patched_tex == original.raw_tex
    assert result.new_resume_json == original
    assert result.pdf_bytes is None
    assert "skipped" in result.compile_log

    # Every block -- not just some -- reverted to its pre-run text.
    new_blocks = blocks_by_id(result.new_resume_json)
    old_blocks = blocks_by_id(original)
    assert new_blocks == old_blocks

    assert len(result.rejected_edits) == 1
    assert "resume-level validation failed" in result.rejected_edits[0]
    assert "word count" in result.rejected_edits[0]


def test_run_tailoring_reports_block_edit_error_without_derailing_other_blocks(
    resume_version, storage, original, tmp_path
):
    """One block's LLM call exhausts its retries (``BlockEditError``) while
    every other eligible block still succeeds normally."""
    failing_id = block_id_containing(original, "billing")
    llm = FakeLLMClient(SAFE_EDITS, unparseable=frozenset({"billing"}))

    result = run_tailoring(
        resume_version=resume_version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=deps_for(llm, storage, tmp_path),
    )

    assert any(
        entry.startswith(f"{failing_id}: LLM edit failed") for entry in result.rejected_edits
    )
    assert len(result.rejected_edits) == 1

    # The failing block keeps its original text; the others still landed.
    new_blocks = blocks_by_id(result.new_resume_json)
    old_blocks = blocks_by_id(original)
    assert new_blocks[failing_id].text == old_blocks[failing_id].text

    report_ids = {entry.block_id for entry in result.change_report}
    assert failing_id not in report_ids
    assert len(report_ids) == len(EDITABLE_SAFE_EDITS) - 1
    for block_id in report_ids:
        assert new_blocks[block_id].text != old_blocks[block_id].text


def test_run_tailoring_uses_json_snapshot_when_present(resume_version, original, tmp_path):
    """When ``json_snapshot`` is populated, ``load_resume_json`` must use it
    directly rather than falling back to re-parsing ``.tex`` from storage.
    ``ExplodingStorage`` fails the test the moment ``load``/``save`` is
    called, so a passing run proves the snapshot branch was taken.
    """
    llm = FakeLLMClient(SAFE_EDITS)
    version = ResumeVersion(
        id="version-1",
        master_resume_id="master-1",
        version_number=1,
        tex_storage_key="user/master-1/v1.tex",
        json_snapshot=original.model_dump(mode="json"),
    )

    result = run_tailoring(
        resume_version=version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=deps_for(llm, ExplodingStorage(), tmp_path),
    )

    assert result.rejected_edits == []
    assert len(result.change_report) == len(EDITABLE_SAFE_EDITS)


def test_run_tailoring_snapshot_locked_flag_is_enforced_and_survives_the_run(
    resume_version, original, tmp_path
):
    """A block locked purely via ``json_snapshot`` (never via
    ``locked_block_ids``) must (a) never be sent to the LLM, and (b) come
    back out of ``run_tailoring`` still marked ``locked=True`` in
    ``new_resume_json`` -- covering both the snapshot-locked-enforcement
    branch and the Important-1 fix (``locked`` surviving the
    re-parse-from-``patched_tex`` step at the end of ``run_tailoring``).
    """
    llm = FakeLLMClient(SAFE_EDITS)
    locked_id = block_id_containing(original, "billing")

    snapshot_model = original.model_copy(deep=True)
    for section in snapshot_model.sections:
        for block in section.blocks:
            if block.id == locked_id:
                block.locked = True

    version = ResumeVersion(
        id="version-1",
        master_resume_id="master-1",
        version_number=1,
        tex_storage_key="user/master-1/v1.tex",
        json_snapshot=snapshot_model.model_dump(mode="json"),
    )

    result = run_tailoring(
        resume_version=version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),  # deliberately empty: the snapshot alone locks it
        deps=deps_for(llm, ExplodingStorage(), tmp_path),
    )

    assert result.rejected_edits == []
    assert locked_id not in {entry.block_id for entry in result.change_report}
    assert len(result.change_report) == len(EDITABLE_SAFE_EDITS) - 1
    # Never sent to the LLM at all.
    assert not any("billing" in prompt for prompt in llm.edited_texts)

    new_blocks = blocks_by_id(result.new_resume_json)
    assert new_blocks[locked_id].text == blocks_by_id(original)[locked_id].text
    # The `locked` flag itself survives the reparse-from-patched_tex step.
    assert new_blocks[locked_id].locked is True


MARKUP_TEX = r"""\documentclass[11pt,letterpaper]{article}
\begin{document}

\section*{Experience}
\textbf{Platform Engineer}, Globex \hfill 2021--Present
\begin{itemize}
  \item Owned the deployment pipeline and reduced release lead time for the platform team.
  \item Ran \textbf{Kubernetes} clusters and tuned autoscaling for the platform team.
\end{itemize}

\end{document}
"""

MARKUP_EDITS: dict[str, tuple[str, str]] = {
    "deployment pipeline": (
        "Reduced release lead time for the platform team and owned the deployment pipeline.",
        "Led with the delivery-speed impact the JD asks for.",
    ),
}


def test_block_containing_latex_command_is_ineligible_and_never_sent_to_the_llm(tmp_path):
    """A bullet whose source text carries LaTeX command markup (here
    ``\\textbf{Kubernetes}``) is structurally ineligible: the LLM is never
    asked about it, no edit is staged for it, and no violation is recorded
    -- while the plain bullet next to it is tailored normally.

    Guards the I2 fix: the block editor's plain-text round-trip cannot
    preserve command markup, so such blocks are skipped rather than
    silently stripped of their formatting. See the orchestrator module
    docstring.
    """
    llm = FakeLLMClient(MARKUP_EDITS)
    version = ResumeVersion(
        id="version-markup",
        master_resume_id="master-1",
        version_number=1,
        tex_storage_key="user/master-1/v1.tex",
        json_snapshot={},
    )
    storage = FakeStorage({"user/master-1/v1.tex": MARKUP_TEX.encode("utf-8")})

    original_model = to_resume_json(parse_tex(MARKUP_TEX), MARKUP_TEX)
    markup_id = block_id_containing(original_model, "Kubernetes")
    plain_id = block_id_containing(original_model, "deployment pipeline")

    result = run_tailoring(
        resume_version=version,
        jd_text=JD_TEXT,
        intensity="balanced",
        locked_block_ids=set(),
        deps=deps_for(llm, storage, tmp_path),
    )

    # The markup block was never sent to the LLM: zero block-edit calls
    # mention it. (`edited_texts` records one entry per block-edit call;
    # the JD-analysis call is excluded from it.)
    assert len([p for p in llm.edited_texts if "Kubernetes" in p]) == 0
    # ...and it was skipped structurally, not rejected after the fact.
    assert result.rejected_edits == []
    assert markup_id not in {entry.block_id for entry in result.change_report}
    # Its text is untouched, markup and all.
    assert "\\textbf{Kubernetes}" in result.patched_tex

    # The plain bullet beside it was tailored normally.
    assert [entry.block_id for entry in result.change_report] == [plain_id]
