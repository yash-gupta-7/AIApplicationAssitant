"""Tests for the word-level diff engine and change-report generator.

``build_word_diff`` word-tokenizes two strings (splitting on whitespace,
keeping punctuation attached to its word) and runs them through
``difflib.SequenceMatcher`` to produce a list of ``DiffToken``s tagging each
word as ``equal``, ``insert``, or ``delete``.

``build_change_report`` maps a list of accepted ``BlockEditResult``s into a
``ChangeReport``: one entry per edit pairing the block id, original/updated
text, the LLM's stated reason, and the word diff between them.
"""

from __future__ import annotations

from app.diffing.diff_engine import build_change_report, build_word_diff
from app.llm.block_editor import BlockEditResult


def test_build_word_diff_marks_insertions_and_deletions() -> None:
    tokens = build_word_diff("Managed a team", "Led a growing team")

    deletes = [t for t in tokens if t.op == "delete"]
    inserts = [t for t in tokens if t.op == "insert"]
    equals = [t for t in tokens if t.op == "equal"]

    assert any(t.text == "Managed" for t in deletes)
    assert any(t.text == "Led" for t in inserts)
    assert any(t.text == "growing" for t in inserts)
    assert any(t.text == "a" for t in equals)
    assert any(t.text == "team" for t in equals)

    # Reassembling the "equal" + "insert" tokens (in order) reproduces the
    # updated text; reassembling "equal" + "delete" reproduces the original.
    reconstructed_updated = " ".join(t.text for t in tokens if t.op in ("equal", "insert"))
    reconstructed_original = " ".join(t.text for t in tokens if t.op in ("equal", "delete"))
    assert reconstructed_updated == "Led a growing team"
    assert reconstructed_original == "Managed a team"


def test_build_word_diff_keeps_punctuation_attached_to_word() -> None:
    tokens = build_word_diff("Built the platform.", "Built the platform, fast.")

    # "platform." (with trailing period) should never be split into
    # "platform" + "." as separate tokens.
    texts = [t.text for t in tokens]
    assert "platform." in texts or "platform," in texts
    assert "." not in texts


def test_build_change_report_includes_reason_for_every_edit() -> None:
    edits = [
        BlockEditResult(
            original_text="Managed a team",
            updated_text="Led a growing team",
            reason="Emphasized leadership verb to match JD seniority.",
            locked=False,
            block_id="exp-0",
        ),
        BlockEditResult(
            original_text="Owned CI/CD pipeline",
            updated_text="Owned CI/CD pipeline",
            reason="Locked by user",
            locked=True,
            block_id="exp-1",
        ),
    ]

    report = build_change_report(edits)

    assert len(report) == 2

    first, second = report
    assert first.block_id == "exp-0"
    assert first.original == "Managed a team"
    assert first.updated == "Led a growing team"
    assert first.reason == "Emphasized leadership verb to match JD seniority."
    assert len(first.word_diff) > 0
    assert any(t.op != "equal" for t in first.word_diff)

    # Locked/unchanged block: word_diff is still populated (non-empty), but
    # every token is "equal" since nothing changed.
    assert second.block_id == "exp-1"
    assert len(second.word_diff) > 0
    assert all(t.op == "equal" for t in second.word_diff)


def test_change_report_diff_ignores_latex_escaping_noise() -> None:
    """``original_text`` is LaTeX-shaped and ``updated_text`` is plain, so
    the diff must unescape the original first -- otherwise ``40\\%`` vs
    ``40%`` shows up as a spurious delete+insert pair even though nothing
    about that word changed.
    """
    edits = [
        BlockEditResult(
            block_id="Experience[0].blocks[0]",
            original_text="Cut costs by 40\\% for R\\&D and user\\_id lookups.",
            updated_text="Cut costs by 40% for R&D and user_id lookups.",
            reason="No wording change; escaping differs only.",
        )
    ]

    report = build_change_report(edits)

    assert all(token.op == "equal" for token in report[0].word_diff)
