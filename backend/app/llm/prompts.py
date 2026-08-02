"""Prompt templates for block-level LLM rewriting (Task 15).

The prompt built here is the counterpart to ``app.jd.analyzer``'s
JD-extraction prompt: instead of extracting fields from a JD, it asks the
LLM to rephrase a single resume ``TextBlock`` so that it better matches a
``JDAnalysis`` -- without inventing facts. The fabrication-prevention rule
is a hard, project-wide invariant and is never weakened; only the *degree*
of rephrasing varies with ``intensity``.

Callers (``app.llm.block_editor``) are responsible for passing *plain*
text -- i.e. ``app.latex.reassembler.unescape_latex(block.text)``, not
``block.text`` itself -- as the block's "current text" in the user prompt.
This module has no LaTeX awareness and does not perform that conversion
itself; it only formats whatever text string it is given.
"""

from __future__ import annotations

from app.jd.analyzer import JDAnalysis
from app.latex.json_model import TextBlock

__all__ = ["build_block_prompt"]

_BASE_SYSTEM_PROMPT = (
    "You are editing exactly one resume text block. Do not invent facts, "
    "companies, dates, metrics, or skills not present in the original "
    "text. Only rephrase, reorder within the block, or emphasize existing "
    "content to better match the job description. Return plain prose "
    'only in "updated_text" -- no LaTeX commands, macros, math mode, or '
    "markup of any kind. Return strict JSON: "
    '{"updated_text": str, "reason": str}.'
)

_INTENSITY_GUIDANCE: dict[str, str] = {
    "conservative": (
        "Make minimal wording changes only: prefer to keep the original "
        "phrasing, adjusting just enough to surface existing keywords "
        "already implied by the text. If the block already matches the "
        "job description well, change as little as possible."
    ),
    "balanced": (
        "Rephrase and reorder existing content moderately to better "
        "highlight the aspects of this block most relevant to the job "
        "description, while keeping the block recognizably similar to "
        "the original."
    ),
    "aggressive": (
        "Apply maximal truthful reframing: reorder, re-emphasize, and "
        "rewrite the phrasing substantially to align this block as "
        "closely as possible with the job description -- but every fact, "
        "metric, and skill mentioned must still be present in the "
        "original text. Do not add anything new."
    ),
}


def build_block_prompt(block: TextBlock, jd: JDAnalysis, intensity: str) -> tuple[str, str]:
    """Build the ``(system, user)`` prompt pair for rewriting ``block``.

    ``block.text`` here is expected to already be plain text (the caller
    has run it through ``unescape_latex``), not LaTeX-shaped. The system
    prompt's no-fabrication instruction is always present verbatim;
    ``intensity`` only adds guidance on how much rephrasing to do.
    """
    resolved_intensity = intensity if intensity in _INTENSITY_GUIDANCE else "balanced"
    guidance = _INTENSITY_GUIDANCE[resolved_intensity]
    system = f"{_BASE_SYSTEM_PROMPT}\n\nIntensity ({resolved_intensity}): {guidance}"

    user = (
        f"Current text of this resume block (kind: {block.kind}):\n"
        f"{block.text}\n\n"
        "Job description analysis:\n"
        f"- Skills: {', '.join(jd.skills)}\n"
        f"- Technologies: {', '.join(jd.technologies)}\n"
        f"- Responsibilities: {', '.join(jd.responsibilities)}\n"
        f"- Seniority: {jd.seniority}\n"
        f"- ATS keywords: {', '.join(jd.ats_keywords)}\n\n"
        "Rewrite this block to better match the job description above, "
        "following the rules in the system prompt."
    )
    return system, user
