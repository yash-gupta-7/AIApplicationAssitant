"""Tests for the block-level LLM rewriting step: given one ``TextBlock`` and
the ``JDAnalysis``, ask the LLM to rephrase (never fabricate) that block's
text to better match the job description, respecting locked blocks.

These tests use a ``FakeLLMClient`` test double that satisfies the
``LLMClient`` protocol and returns canned responses -- no real LLM API is
called here.
"""

from __future__ import annotations

from app.jd.analyzer import JDAnalysis
from app.latex.json_model import TextBlock
from app.llm.block_editor import BlockEditError, BlockEditResult, edit_block
from app.llm.prompts import _BASE_SYSTEM_PROMPT

import pytest

JD = JDAnalysis(
    skills=["Python", "Kubernetes"],
    technologies=["Python", "Kubernetes", "Docker"],
    responsibilities=["lead platform team"],
    seniority="Senior",
    ats_keywords=["Python", "Kubernetes"],
)

CANNED_RESPONSE = (
    '{"updated_text": "Reduced API p95 latency by 40% using Python and '
    'Kubernetes.", "reason": "Emphasized Python and Kubernetes to match JD keywords."}'
)


class FakeLLMClient:
    """Test double for ``LLMClient``. Returns canned responses in order,
    one per call, and tracks how many times ``complete`` was invoked.
    """

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.call_count = 0
        self.captured_system: str | None = None
        self.captured_user: str | None = None

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        self.call_count += 1
        self.captured_system = system
        self.captured_user = user
        if not self._responses:
            raise AssertionError("FakeLLMClient called more times than responses provided")
        return self._responses.pop(0)


def _bullet_block(*, locked: bool = False) -> TextBlock:
    return TextBlock(
        id="Experience[0].blocks[0]",
        kind="bullet",
        text="Reduced API p95 latency by 40\\% using Python.",
        latex_span=(0, 10),
        locked=locked,
    )


def test_edit_block_returns_original_updated_reason() -> None:
    block = _bullet_block()
    llm = FakeLLMClient([CANNED_RESPONSE])

    result = edit_block(block, JD, "balanced", llm)

    assert isinstance(result, BlockEditResult)
    assert result.original_text == block.text
    assert result.updated_text == (
        "Reduced API p95 latency by 40% using Python and Kubernetes."
    )
    assert result.reason == "Emphasized Python and Kubernetes to match JD keywords."
    assert llm.call_count == 1


def test_locked_block_is_never_sent_to_llm() -> None:
    block = _bullet_block(locked=True)
    llm = FakeLLMClient([])

    result = edit_block(block, JD, "balanced", llm)

    assert llm.call_count == 0
    assert result.original_text == block.text
    assert result.updated_text == block.text
    assert result.reason == "Locked by user"


def test_llm_prompt_receives_plain_text_not_latex_escapes() -> None:
    """block.text is LaTeX-escaped (`40\\%`); the prompt the LLM sees must
    contain the plain form (`40%`) and must not contain the LaTeX escape,
    since unescape_latex is what stands between raw LaTeX and the LLM.
    """
    block = _bullet_block()
    llm = FakeLLMClient([CANNED_RESPONSE])

    edit_block(block, JD, "balanced", llm)

    assert llm.captured_user is not None
    assert "40\\%" not in llm.captured_user
    assert "40%" in llm.captured_user


def test_system_prompt_contains_base_no_fabrication_sentence_for_all_intensities() -> None:
    block = _bullet_block()
    for intensity in ("conservative", "balanced", "aggressive"):
        llm = FakeLLMClient([CANNED_RESPONSE])
        edit_block(block, JD, intensity, llm)
        assert llm.captured_system is not None
        assert _BASE_SYSTEM_PROMPT in llm.captured_system


def test_edit_block_retries_once_on_malformed_response_then_succeeds() -> None:
    block = _bullet_block()
    llm = FakeLLMClient(["not json at all", CANNED_RESPONSE])

    result = edit_block(block, JD, "balanced", llm)

    assert llm.call_count == 2
    assert result.updated_text == (
        "Reduced API p95 latency by 40% using Python and Kubernetes."
    )


def test_edit_block_raises_block_edit_error_after_exhausting_retries() -> None:
    block = _bullet_block()
    llm = FakeLLMClient(["not json at all", "still not json"])

    with pytest.raises(BlockEditError):
        edit_block(block, JD, "balanced", llm)

    assert llm.call_count == 2


def test_updated_text_newlines_are_collapsed_to_single_spaces() -> None:
    """An LLM that wraps its answer across lines must not leave newlines in
    ``updated_text``.

    ``app.latex.json_model._plain_item_span`` ends a plain ``\\item`` block
    at the first newline, so a newline that survived into the patched
    ``.tex`` would silently truncate that block's text in the reparsed model
    the orchestrator persists as ``json_snapshot``.
    """
    block = _bullet_block()
    llm = FakeLLMClient(
        [
            '{"updated_text": "Reduced API p95 latency by 40%\\n  using Python\\nand '
            'Kubernetes.", "reason": "Wrapped across lines."}'
        ]
    )

    result = edit_block(block, JD, "balanced", llm)

    assert "\n" not in result.updated_text
    assert result.updated_text == (
        "Reduced API p95 latency by 40% using Python and Kubernetes."
    )


def test_edit_block_strips_markdown_code_fence_from_response() -> None:
    """Regression test for the same real production incident as
    ``test_analyze_jd_strips_markdown_code_fence_from_response``: Claude
    (via OpenRouter) wraps JSON responses in a markdown code fence even
    when told not to, which broke this call site's strict ``json.loads``
    too.
    """
    block = _bullet_block()
    fenced_response = f"```json\n{CANNED_RESPONSE}\n```"
    llm = FakeLLMClient([fenced_response])

    result = edit_block(block, JD, "balanced", llm)

    assert result.updated_text == (
        "Reduced API p95 latency by 40% using Python and Kubernetes."
    )
    assert llm.call_count == 1
