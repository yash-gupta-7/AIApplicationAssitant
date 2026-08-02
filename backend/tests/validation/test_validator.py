"""Tests for the validation guardrails: the last line of defense against
the project's #1 forbidden behavior (fabrication) and against structural
damage to the resume (dropped sections/blocks, shrunken content, mutated
contact info, edited Education/Certifications).
"""

from __future__ import annotations

from app.latex.json_model import ResumeJSON, ResumeSection, TextBlock
from app.llm.block_editor import BlockEditResult
from app.validation.validator import validate_edit, validate_resume


def make_block(
    text: str,
    *,
    block_id: str = "Experience[0].blocks[0]",
    kind: str = "bullet",
    locked: bool = False,
) -> TextBlock:
    return TextBlock(
        id=block_id,
        kind=kind,
        text=text,
        latex_span=(0, len(text)),
        locked=locked,
    )


def make_result(original: TextBlock, updated_text: str) -> BlockEditResult:
    return BlockEditResult(
        original_text=original.text,
        updated_text=updated_text,
        reason="Aligned wording with the job description.",
        locked=original.locked,
    )


def make_resume(sections: list[ResumeSection], contact: dict[str, str] | None = None) -> ResumeJSON:
    return ResumeJSON(
        contact=contact if contact is not None else {"name": "Jane Doe", "email": "jane@example.com"},
        sections=sections,
        raw_tex="",
    )


# --- validate_edit -------------------------------------------------------


def test_validate_edit_rejects_new_technology_not_in_original() -> None:
    original = make_block("Built backend services in Python.")
    result = make_result(original, "Built backend services in Python and Kubernetes.")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("Kubernetes" in v for v in validation.violations)


def test_validate_edit_rejects_new_metric() -> None:
    original = make_block("Improved the checkout experience for enterprise customers.")
    result = make_result(original, "Improved checkout and increased revenue by 40%.")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("40" in v for v in validation.violations)


def test_validate_edit_accepts_truthful_rewording() -> None:
    original = make_block("Managed a team of 5 engineers")
    result = make_result(original, "Led a 5-engineer team")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations
    assert validation.violations == []


# --- validate_resume -----------------------------------------------------


def _experience() -> ResumeSection:
    return ResumeSection(
        name="Experience",
        blocks=[
            make_block(
                "Designed and shipped a distributed job-scheduling service handling many tasks.",
                block_id="Experience[0].blocks[0]",
            ),
            make_block(
                "Reduced API p95 latency by 40\\% through query optimization and caching.",
                block_id="Experience[0].blocks[1]",
            ),
        ],
    )


def _projects() -> ResumeSection:
    return ResumeSection(
        name="Projects",
        blocks=[
            make_block(
                "Built an AI-driven pipeline that tailors LaTeX resumes to job descriptions.",
                block_id="Projects[0].blocks[0]",
            )
        ],
    )


def test_validate_resume_rejects_removed_section() -> None:
    original = make_resume([_experience(), _projects()])
    updated = make_resume([_experience()])

    validation = validate_resume(original, updated)

    assert validation.passed is False
    assert any("Projects" in v for v in validation.violations)


def test_validate_resume_rejects_length_drop_over_threshold() -> None:
    words = ["word"] * 100
    original = make_resume(
        [ResumeSection(name="Experience", blocks=[make_block(" ".join(words))])]
    )
    updated = make_resume(
        [ResumeSection(name="Experience", blocks=[make_block(" ".join(words[:70]))])]
    )

    validation = validate_resume(original, updated)

    assert validation.passed is False
    assert any("word count" in v.lower() for v in validation.violations)
