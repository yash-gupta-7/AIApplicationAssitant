"""Block-level LLM rewriting: given one ``TextBlock`` and the
``JDAnalysis``, ask the LLM to rephrase (never fabricate) that block's text
to better match the job description, respecting locked blocks and a
tailoring-intensity setting.

Escaping contract
------------------
``TextBlock.text`` is LaTeX-shaped (a raw slice of the original ``.tex``
source -- see ``app.latex.json_model``), but ``app.latex.reassembler.
reassemble``'s ``new_text`` contract requires *plain* text for any value
that is not byte-identical to ``block.text``. To satisfy both sides of
that contract, this module:

1. Converts ``block.text`` to plain text with
   ``app.latex.reassembler.unescape_latex`` *before* it ever reaches the
   LLM prompt (via ``build_block_prompt``), so the LLM only ever sees and
   edits plain prose, never raw LaTeX escapes like ``\\%`` or ``\\textbf{}``.
2. Trusts the LLM's ``updated_text`` response to also be plain text (it
   was only ever shown plain text to edit) and stores it as-is in
   ``BlockEditResult.updated_text`` -- which is exactly what a later call
   to ``reassemble`` expects as ``new_text``.
3. Keeps ``BlockEditResult.original_text`` as ``block.text`` verbatim
   (still LaTeX-shaped), since that field records provenance, not a value
   destined for ``reassemble``.

Locked blocks short-circuit entirely: no prompt is built and the LLM is
never called, so a user's "don't touch this" is enforced before any
LLM-side fabrication risk exists at all.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from app.jd.analyzer import JDAnalysis
from app.latex.json_model import TextBlock
from app.latex.reassembler import unescape_latex
from app.llm.client import LLMClient, strip_markdown_json_fence
from app.llm.prompts import build_block_prompt

__all__ = ["BlockEditResult", "BlockEditError", "edit_block"]

_LOCKED_REASON = "Locked by user"
_MAX_ATTEMPTS = 2


class BlockEditResult(BaseModel):
    """Outcome of running one ``TextBlock`` through the LLM rewriter.

    ``original_text`` is ``block.text`` verbatim (LaTeX-shaped, unmodified).
    ``updated_text`` is plain text -- suitable as ``new_text`` in a future
    ``app.latex.reassembler.reassemble`` call.

    ``block_id`` echoes the source ``TextBlock.id`` so downstream consumers
    (e.g. ``app.diffing.diff_engine.build_change_report``) can attribute an
    edit back to its block without needing the original ``TextBlock`` list
    threaded through separately. Defaults to ``""`` for backward
    compatibility with call sites/tests that construct a ``BlockEditResult``
    directly without a block in hand.
    """

    original_text: str
    updated_text: str
    reason: str
    locked: bool = False
    block_id: str = ""


class BlockEditError(Exception):
    """Raised when the LLM fails to return a parseable block-edit response
    (strict JSON with ``updated_text``/``reason`` keys) after all retry
    attempts have been exhausted.
    """


def edit_block(block: TextBlock, jd: JDAnalysis, intensity: str, llm: LLMClient) -> BlockEditResult:
    """Rewrite ``block``'s text to better match ``jd`` using ``llm``.

    Locked blocks are never sent to the LLM: the original text is echoed
    back unchanged with ``reason == "Locked by user"``. Otherwise,
    ``block.text`` is unescaped to plain text, a system/user prompt pair is
    built via ``build_block_prompt``, and the LLM's strict-JSON response
    (``{"updated_text": str, "reason": str}``) is parsed into a
    ``BlockEditResult``.
    """
    if block.locked:
        return BlockEditResult(
            original_text=block.text,
            updated_text=block.text,
            reason=_LOCKED_REASON,
            locked=True,
            block_id=block.id,
        )

    plain_block = block.model_copy(update={"text": unescape_latex(block.text)})
    system, user = build_block_prompt(plain_block, jd, intensity)

    last_error: Exception | None = None
    for _attempt in range(_MAX_ATTEMPTS):
        response = llm.complete(system, user, max_tokens=1024)
        try:
            data = json.loads(strip_markdown_json_fence(response))
            updated_text = data["updated_text"]
            reason = data["reason"]
        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            last_error = exc
            continue

        # Collapse any embedded newlines / runs of whitespace into single
        # spaces. A newline in ``updated_text`` survives ``reassemble`` into
        # the patched ``.tex`` harmlessly, but the orchestrator's post-edit
        # reparse uses ``app.latex.json_model._plain_item_span``, which ends a
        # plain ``\item`` block at the first newline -- so the block's text in
        # the persisted ``json_snapshot`` would be silently truncated and the
        # next run's validation/compare logic would work off that truncation.
        # Whitespace collapsing is lossless for the prose these blocks hold.
        updated_text = " ".join(str(updated_text).split())

        return BlockEditResult(
            original_text=block.text,
            updated_text=updated_text,
            reason=reason,
            locked=False,
            block_id=block.id,
        )

    raise BlockEditError(
        "LLM did not return a valid block-edit JSON response after "
        f"{_MAX_ATTEMPTS} attempts"
    ) from last_error
