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
from app.llm.block_editor import BlockEditResult, edit_block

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

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        self.call_count += 1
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
