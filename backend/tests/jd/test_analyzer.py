"""Tests for the JD analyzer: extracting structured fields (skills,
technologies, responsibilities, seniority, ATS keywords) from raw job
description text via an LLM.

These tests use a ``FakeLLMClient`` test double that satisfies the
``LLMClient`` protocol and returns canned responses -- no real LLM API is
called here. The real provider implementation lands in a later task.
"""

from __future__ import annotations

import pytest

from app.jd.analyzer import JDAnalysis, JDAnalyzerError, analyze_jd

JD_TEXT = (
    "We are hiring a Senior Backend Engineer with strong Python and "
    "Kubernetes experience to lead our platform team."
)

VALID_RESPONSE = """{
    "skills": ["leadership", "problem solving"],
    "technologies": ["Python", "Kubernetes"],
    "responsibilities": ["lead our platform team"],
    "seniority": "Senior",
    "ats_keywords": ["Python", "Kubernetes", "Senior Backend Engineer"]
}"""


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


def test_analyze_jd_extracts_structured_fields() -> None:
    llm = FakeLLMClient([VALID_RESPONSE])

    result = analyze_jd(JD_TEXT, llm)

    assert isinstance(result, JDAnalysis)
    assert result.skills == ["leadership", "problem solving"]
    assert result.technologies == ["Python", "Kubernetes"]
    assert result.responsibilities == ["lead our platform team"]
    assert result.seniority == "Senior"
    assert result.ats_keywords == ["Python", "Kubernetes", "Senior Backend Engineer"]
    assert llm.call_count == 1


def test_analyze_jd_retries_once_on_malformed_json() -> None:
    llm = FakeLLMClient(["not valid json at all", VALID_RESPONSE])

    result = analyze_jd(JD_TEXT, llm)

    assert isinstance(result, JDAnalysis)
    assert result.seniority == "Senior"
    assert llm.call_count == 2


def test_analyze_jd_raises_clear_error_after_second_failure() -> None:
    llm = FakeLLMClient(["garbage one", "garbage two"])

    with pytest.raises(JDAnalyzerError):
        analyze_jd(JD_TEXT, llm)

    assert llm.call_count == 2


def test_analyze_jd_strips_markdown_code_fence_from_response() -> None:
    """Regression test for a real production incident: Claude (via
    OpenRouter) wrapped its JSON response in a markdown code fence
    (```json ... ```) despite the system prompt explicitly saying "respond
    with ONLY a JSON object and no other text", which broke strict JSON
    parsing and crashed every tailoring run on the very first pipeline
    step.
    """
    fenced_response = f"```json\n{VALID_RESPONSE}\n```"
    llm = FakeLLMClient([fenced_response])

    result = analyze_jd(JD_TEXT, llm)

    assert isinstance(result, JDAnalysis)
    assert result.seniority == "Senior"
    assert llm.call_count == 1
