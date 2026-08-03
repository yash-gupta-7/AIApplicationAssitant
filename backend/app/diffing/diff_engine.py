"""Word-level diff engine and change-report generator.

Given an ``original``/``updated`` pair of plain-text strings,
``build_word_diff`` produces a word-by-word diff (as a list of
``DiffToken``s tagging each word ``equal``, ``insert``, or ``delete``) using
stdlib ``difflib.SequenceMatcher`` -- no new dependency is needed.

``build_change_report`` maps a list of accepted ``BlockEditResult``s (from
``app.llm.block_editor``) into a ``ChangeReport``: one entry per edit,
pairing the block's id, its original/updated text, the LLM's stated reason
for the change, and the word diff between the two texts.

Tokenization
------------
Text is split on whitespace only (``str.split()``), so punctuation stays
attached to its word (e.g. ``"team."`` is one token, not ``"team"`` + ``"."``).
This matches the brief's requirement and keeps diff output readable (a
trailing comma or period doesn't get flagged as its own spurious
insert/delete).

Locked / unchanged blocks
-------------------------
When ``original == updated`` (e.g. a locked block echoed back unchanged),
``build_word_diff`` still returns a non-empty list: one ``equal`` token per
word. This keeps ``word_diff`` uniformly present and renderable regardless
of whether the block actually changed, rather than special-casing it to an
empty list.
"""

from __future__ import annotations

import difflib
from typing import Literal

from pydantic import BaseModel

from app.latex.reassembler import unescape_latex
from app.llm.block_editor import BlockEditResult

__all__ = ["DiffToken", "ChangeReportEntry", "ChangeReport", "build_word_diff", "build_change_report"]


class DiffToken(BaseModel):
    """One word of a word-level diff, tagged with how it changed."""

    text: str
    op: Literal["equal", "insert", "delete"]


class ChangeReportEntry(BaseModel):
    """One accepted edit, paired with its word diff and the LLM's reason."""

    block_id: str
    original: str
    updated: str
    reason: str
    word_diff: list[DiffToken]


ChangeReport = list[ChangeReportEntry]


def _tokenize(text: str) -> list[str]:
    """Split ``text`` into words on whitespace, keeping punctuation attached
    to its word (e.g. ``"team."`` stays one token).
    """
    return text.split()


def build_word_diff(original: str, updated: str) -> list[DiffToken]:
    """Return a word-level diff between ``original`` and ``updated``.

    Uses ``difflib.SequenceMatcher`` over word-tokenized strings. Each
    opcode is mapped to ``DiffToken``s: ``'equal'`` opcodes become ``equal``
    tokens, ``'insert'`` becomes ``insert`` tokens, ``'delete'`` becomes
    ``delete`` tokens, and ``'replace'`` (a same-position swap of words)
    becomes a ``delete`` for the old words immediately followed by an
    ``insert`` for the new ones, since ``DiffToken.op`` has no ``"replace"``
    variant of its own.
    """
    original_words = _tokenize(original)
    updated_words = _tokenize(updated)

    matcher = difflib.SequenceMatcher(None, original_words, updated_words)
    tokens: list[DiffToken] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            tokens.extend(DiffToken(text=word, op="equal") for word in original_words[i1:i2])
        elif tag == "delete":
            tokens.extend(DiffToken(text=word, op="delete") for word in original_words[i1:i2])
        elif tag == "insert":
            tokens.extend(DiffToken(text=word, op="insert") for word in updated_words[j1:j2])
        elif tag == "replace":
            tokens.extend(DiffToken(text=word, op="delete") for word in original_words[i1:i2])
            tokens.extend(DiffToken(text=word, op="insert") for word in updated_words[j1:j2])

    return tokens


def build_change_report(edits: list[BlockEditResult]) -> ChangeReport:
    """Map each accepted ``BlockEditResult`` to a ``ChangeReportEntry``.

    Each entry carries the edit's block id, original/updated text, the
    LLM's stated ``reason``, and the word diff between ``original_text``
    and ``updated_text`` (via ``build_word_diff``) -- populated even for
    unchanged/locked edits (as all-``equal`` tokens), never omitted.

    ``original_text`` is LaTeX-shaped (``40\\%``) while ``updated_text`` is
    plain (``40%``) -- see ``app.llm.block_editor``'s escaping contract. Left
    as-is, every escaped character in an otherwise-untouched sentence would
    diff as a spurious delete+insert pair. So the original is run through
    ``unescape_latex`` first, making the comparison plain-vs-plain.
    """
    return [
        ChangeReportEntry(
            block_id=edit.block_id,
            original=edit.original_text,
            updated=edit.updated_text,
            reason=edit.reason,
            word_diff=build_word_diff(unescape_latex(edit.original_text), edit.updated_text),
        )
        for edit in edits
    ]
