"""Tests for converting a parsed LaTeX tree into the structured ResumeJSON
model.

The two properties that matter most: (1) every block gets a stable,
predictable id of the form ``"<Section>[<n>].blocks[<m>]"`` so later tasks
(reassembler, block editor, block-level UI) can address a block without
re-walking the tree, and (2) a block's ``latex_span`` is a direct slice of
``raw_tex`` -- never a reconstruction -- so it round-trips exactly.
"""

from pathlib import Path

import pytest

from app.latex.json_model import to_resume_json
from app.latex.parser import parse_tex

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_resume.tex"


@pytest.fixture(scope="module")
def fixture_tex() -> str:
    return FIXTURE_PATH.read_text(encoding="utf-8")


def test_to_resume_json_produces_stable_block_ids(fixture_tex: str) -> None:
    tree = parse_tex(fixture_tex)
    resume = to_resume_json(tree, fixture_tex)

    section_names = [s.name for s in resume.sections]
    assert "Experience" in section_names
    experience = next(s for s in resume.sections if s.name == "Experience")

    # The heading line ("Software Engineer, Acme Corp ... 2022--Present")
    # precedes the bullets, so the first *bullet* block is index 1, not 0 --
    # but it is still the first block whose kind is "bullet".
    bullets = [b for b in experience.blocks if b.kind == "bullet"]
    assert len(bullets) == 4

    first_bullet = bullets[0]
    assert first_bullet.kind == "bullet"
    assert first_bullet.id == "Experience[0].blocks[1]"
    assert first_bullet.text == (
        "Designed and shipped a distributed job-scheduling service handling "
        "2M+ tasks/day."
    )

    start, end = first_bullet.latex_span
    assert fixture_tex[start:end] == first_bullet.text

    # A \resumeItem{...}-style bullet round-trips through its span too.
    resume_item_bullet = next(
        b for b in bullets if b.text.startswith("Led migration")
    )
    start, end = resume_item_bullet.latex_span
    assert fixture_tex[start:end] == resume_item_bullet.text
    assert resume_item_bullet.text == (
        "Led migration of the billing \\& reporting pipeline to "
        "event-driven ingestion."
    )

    # Block ids within a section are stable and contiguous.
    assert [b.id for b in experience.blocks] == [
        f"Experience[0].blocks[{i}]" for i in range(len(experience.blocks))
    ]

    # raw_tex must be the complete, unmodified original source.
    assert resume.raw_tex == fixture_tex


def test_contact_info_extracted_unchanged(fixture_tex: str) -> None:
    tree = parse_tex(fixture_tex)
    resume = to_resume_json(tree, fixture_tex)

    assert resume.contact == {
        "name": "Jane Doe",
        "email": "jane.doe@example.com",
        "phone": "555-123-4567",
        "links": "linkedin.com/in/janedoe",
    }
