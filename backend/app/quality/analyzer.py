"""Rule-based resume quality analysis.

Pure heuristic analysis over an already-parsed :class:`~app.latex.json_model.ResumeJSON`
(Task 7) -- no LLM calls, no network access. This module only *detects and
reports* existing wording issues (weak verbs, passive voice, overlong
sentences, repetitive phrasing across bullets); it never rewrites text and
never suggests specific replacement wording, since any such rewrite could
fabricate facts the resume doesn't actually contain. Suggestions are
phrasing/style guidance only (e.g. "use a strong past-tense action verb"),
never a proposed sentence.

The LLM-based rewriting step that *acts on* these findings is a later task
(14/15); this module's job stops at "here is what's weak and why."

``TextBlock.text`` is a raw LaTeX-shaped slice of the source document (per
the Task 7/8 convention), so it may contain escapes like ``\\%`` or ``\\&``.
Those escapes are stripped only for the purposes of tokenization/regex
matching in this module -- the block's stored text is never modified, and
nothing here writes back to the resume.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from app.latex.json_model import ResumeJSON, TextBlock

__all__ = [
    "QualityFinding",
    "QualityReport",
    "analyze_quality",
]

IssueType = Literal[
    "weak_verb", "passive_voice", "grammar", "repetition", "long_sentence", "clarity"
]


class QualityFinding(BaseModel):
    block_id: str
    issue_type: IssueType
    detail: str
    suggestion: str


class QualityReport(BaseModel):
    overall_score: int
    findings: list[QualityFinding]


# A small curated list of weak/vague phrases commonly found in resume
# bullets. Kept intentionally simple (plain regex, not NLP) per the
# project's "pluggable LLM, simple heuristics for v1" scope -- heavier
# analysis (spaCy, LLM-based) can be layered on in a later task.
WEAK_PHRASES: tuple[str, ...] = (
    "responsible for",
    "helped",
    "worked on",
    "assisted with",
    "duties included",
    "in charge of",
    "tasked with",
)

_WEAK_PHRASE_RE = re.compile(
    r"\b(" + "|".join(re.escape(p) for p in WEAK_PHRASES) + r")\b",
    re.IGNORECASE,
)

# Simple passive-voice heuristic: a "be" verb followed (within a few words)
# by a past-participle-shaped word (ends in -ed, or a small set of common
# irregular participles), optionally trailing off into "by <agent>". This
# will not catch every passive construction and may false-positive on rare
# adjectival "-ed" phrases -- that tradeoff is acceptable for a v1 rule-based
# pass; nothing here fabricates content, it only flags wording to review.
_BE_VERBS = r"(?:is|are|was|were|be|been|being)"
_IRREGULAR_PARTICIPLES = (
    "done|made|built|led|sent|given|shown|known|seen|taken|written|held|"
    "kept|brought|chosen|driven|spoken|grown|thrown"
)
_PASSIVE_RE = re.compile(
    rf"\b{_BE_VERBS}\b\s+(?:\w+\s+){{0,2}}(?:\w+ed|{_IRREGULAR_PARTICIPLES})\b",
    re.IGNORECASE,
)

_LONG_SENTENCE_WORD_THRESHOLD = 35

# Deductions applied per finding when computing overall_score (0-100).
_SCORE_DEDUCTIONS: dict[IssueType, int] = {
    "weak_verb": 5,
    "passive_voice": 5,
    "grammar": 5,
    "repetition": 3,
    "long_sentence": 5,
    "clarity": 3,
}

_SUGGESTIONS: dict[IssueType, str] = {
    "weak_verb": "Replace with a strong past-tense action verb (e.g. 'led', 'built', 'designed').",
    "passive_voice": "Rewrite in active voice so the subject performs the action.",
    "long_sentence": "Split into shorter, focused sentences or bullets.",
    "repetition": "Vary the opening verb so consecutive bullets don't repeat wording.",
    "grammar": "Review the sentence for grammatical clarity.",
    "clarity": "Simplify the phrasing for clarity.",
}


def _unescape_for_analysis(text: str) -> str:
    """Strip LaTeX backslash-escapes for tokenization purposes only.

    ``text`` is never modified in place or returned to callers as a
    replacement -- this module only reads it to compute findings. Turns
    e.g. ``"50\\%"`` into ``"50%"`` and ``"R\\&D"`` into ``"R&D"`` so that a
    stray backslash before a punctuation character doesn't get treated as
    its own token or break word-boundary regexes.
    """
    return re.sub(r"\\([%&#_{}$])", r"\1", text)


def _split_sentences(text: str) -> list[str]:
    """Naive sentence split on ". " (plus end-of-string), per the brief."""
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if p]


def _find_weak_verbs(block: TextBlock, clean_text: str) -> list[QualityFinding]:
    findings = []
    for match in _WEAK_PHRASE_RE.finditer(clean_text):
        phrase = match.group(1)
        findings.append(
            QualityFinding(
                block_id=block.id,
                issue_type="weak_verb",
                detail=f"Weak/vague phrase: '{phrase}'",
                suggestion=_SUGGESTIONS["weak_verb"],
            )
        )
    return findings


def _find_passive_voice(block: TextBlock, clean_text: str) -> list[QualityFinding]:
    findings = []
    for match in _PASSIVE_RE.finditer(clean_text):
        findings.append(
            QualityFinding(
                block_id=block.id,
                issue_type="passive_voice",
                detail=f"Passive voice construction: '{match.group(0)}'",
                suggestion=_SUGGESTIONS["passive_voice"],
            )
        )
    return findings


def _find_long_sentences(block: TextBlock, clean_text: str) -> list[QualityFinding]:
    findings = []
    for sentence in _split_sentences(clean_text):
        word_count = len(sentence.split())
        if word_count > _LONG_SENTENCE_WORD_THRESHOLD:
            findings.append(
                QualityFinding(
                    block_id=block.id,
                    issue_type="long_sentence",
                    detail=f"Sentence has {word_count} words (over {_LONG_SENTENCE_WORD_THRESHOLD}).",
                    suggestion=_SUGGESTIONS["long_sentence"],
                )
            )
    return findings


def _find_repetition(
    blocks_with_text: list[tuple[TextBlock, str]],
) -> list[QualityFinding]:
    """Flag blocks that share the same opening two-word bigram.

    A bigram used by two or more blocks (e.g. every bullet starting with
    "Managed ...") is flagged on every block that uses it, not just the
    second occurrence, so a reviewer can see the whole repeated cluster.
    """
    bigram_blocks: dict[str, list[TextBlock]] = {}
    for block, text in blocks_with_text:
        words = text.split()
        if len(words) < 2:
            continue
        bigram = " ".join(words[:2]).lower()
        bigram_blocks.setdefault(bigram, []).append(block)

    findings = []
    for bigram, blocks in bigram_blocks.items():
        if len(blocks) < 2:
            continue
        for block in blocks:
            findings.append(
                QualityFinding(
                    block_id=block.id,
                    issue_type="repetition",
                    detail=(
                        f"Bullet opens with '{bigram}', repeated across "
                        f"{len(blocks)} bullets."
                    ),
                    suggestion=_SUGGESTIONS["repetition"],
                )
            )
    return findings


def analyze_quality(resume: ResumeJSON) -> QualityReport:
    """Run all rule-based heuristics over every block and aggregate a report.

    Never modifies ``resume`` and never fabricates content -- every finding
    points at wording actually present in the block's text.
    """
    all_blocks: list[TextBlock] = [
        block for section in resume.sections for block in section.blocks
    ]

    blocks_with_clean_text = [
        (block, _unescape_for_analysis(block.text)) for block in all_blocks
    ]

    findings: list[QualityFinding] = []
    for block, clean_text in blocks_with_clean_text:
        findings.extend(_find_weak_verbs(block, clean_text))
        findings.extend(_find_passive_voice(block, clean_text))
        findings.extend(_find_long_sentences(block, clean_text))

    findings.extend(_find_repetition(blocks_with_clean_text))

    score = 100
    for finding in findings:
        score -= _SCORE_DEDUCTIONS.get(finding.issue_type, 3)
    score = max(0, score)

    return QualityReport(overall_score=score, findings=findings)
