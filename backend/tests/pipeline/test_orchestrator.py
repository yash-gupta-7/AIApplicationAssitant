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

FABRICATED_EDIT = (
    "Improved API p95 latency by 40% using Kubernetes and Terraform.",
    "Aligned with the JD's infrastructure stack.",
)


class FakeLLMClient:
    """Test double for ``LLMClient``.

    Returns the JD analysis JSON for the analyzer's system prompt, and a
    canned block-edit JSON response for every other call, chosen by
    matching a key from ``edits`` against the block text in the user
    prompt. Records which blocks it was asked about.
    """

    def __init__(self, edits: dict[str, tuple[str, str]]) -> None:
        self._edits = edits
        self.edited_texts: list[str] = []

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        if "job description analyzer" in system:
            return JD_JSON
        self.edited_texts.append(user)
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
    assert len(result.change_report) == len(SAFE_EDITS)
    assert {entry.block_id for entry in result.change_report} == {
        block_id_containing(original, key) for key in SAFE_EDITS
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
    assert len(report_ids) == len(SAFE_EDITS) - 1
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
    assert len(result.change_report) == len(SAFE_EDITS) - 1

    new_blocks = blocks_by_id(result.new_resume_json)
    assert new_blocks[locked_id].text == blocks_by_id(original)[locked_id].text
    assert "Led migration of the billing" in result.patched_tex
    # A locked block is never sent to the LLM at all.
    assert not any("billing" in prompt for prompt in llm.edited_texts)
