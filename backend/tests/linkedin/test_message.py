"""Tests for the LinkedIn recruiter outreach message generator: given a
``ResumeJSON``, ``JDAnalysis``, and optional company/recruiter name, ask the
LLM to draft a short, professional outreach message that never directly
asks for a referral.

These tests use a ``FakeLLMClient`` test double that satisfies the
``LLMClient`` protocol and returns canned responses -- no real LLM API is
called here.
"""

from __future__ import annotations

import pytest

from app.jd.analyzer import JDAnalysis
from app.latex.json_model import ResumeJSON
from app.linkedin.message import LinkedInMessageError, generate_linkedin_message

# A canned message built to be unambiguously within the 60-120 word bound
# (90 words), with no referral-request phrasing.
_VALID_MESSAGE = (
    "Hi, I hope you're doing well. I came across the Senior Platform "
    "Engineer opening at Acme Corp and wanted to reach out directly. Over "
    "the past several years I have built and scaled distributed systems "
    "using Python and Kubernetes, reducing latency and improving "
    "reliability for high traffic services. Your team's focus on platform "
    "modernization lines up closely with the kind of work I most enjoy and "
    "want to keep doing. I would love the chance to learn more about the "
    "role and the team's current priorities. Thank you for your time, and "
    "I look forward to hearing from you soon. Best regards, a candidate "
    "excited about this opportunity."
)

# Sanity-check the fixture itself so a future edit can't silently drift it
# out of bounds and make the "length" test meaningless.
assert 60 <= len(_VALID_MESSAGE.split()) <= 120

_TOO_SHORT_MESSAGE = (
    "Hi, I saw your Senior Platform Engineer role and wanted to connect "
    "about it directly today."
)
assert len(_TOO_SHORT_MESSAGE.split()) < 60

# A canned message built to be unambiguously over the 120-word bound, made
# of clearly delimited sentences so a sentence-boundary truncation is easy
# to verify. Repeats a real, non-fabricated-sounding sentence many times to
# push well past 120 words while keeping every sentence well-formed.
_TOO_LONG_MESSAGE = " ".join(
    [
        "Hi, I hope you're doing well and had a great week so far."
    ]
    * 20
)
assert len(_TOO_LONG_MESSAGE.split()) > 120

# A message where only SOME sentences contain a blocked referral phrase;
# the rest is valid, substantive content that should survive stripping.
_PARTIALLY_BLOCKED_MESSAGE = (
    "Hi, I hope you're doing well. I came across the Senior Platform "
    "Engineer opening at Acme Corp and wanted to reach out directly. Over "
    "the past several years I have built and scaled distributed systems "
    "using Python and Kubernetes, reducing latency and improving "
    "reliability for high traffic services. Can you refer me for this "
    "role please, it would mean a lot. Your team's focus on platform "
    "modernization lines up closely with the kind of work I most enjoy and "
    "want to keep doing. I would love the chance to learn more about the "
    "role and the team's current priorities. Thank you for your time, and "
    "I look forward to hearing from you soon."
)
assert "refer me" in _PARTIALLY_BLOCKED_MESSAGE.lower()

# A message where EVERY sentence contains a blocked referral phrase, so
# stripping leaves nothing usable.
_FULLY_BLOCKED_MESSAGE = (
    "Can you refer me for this role please. I would really appreciate it "
    "if you could put in a good word for me with the hiring team. Please "
    "submit my resume for this position at your earliest convenience."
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


def _resume() -> ResumeJSON:
    return ResumeJSON(contact={"name": "Jane Doe"}, sections=[], raw_tex="")


def _jd() -> JDAnalysis:
    return JDAnalysis(
        skills=["Python", "Kubernetes"],
        technologies=["Python", "Kubernetes", "Docker"],
        responsibilities=["lead platform team"],
        seniority="Senior",
        ats_keywords=["Python", "Kubernetes"],
    )


def test_message_length_within_bounds() -> None:
    llm = FakeLLMClient([_VALID_MESSAGE])

    message = generate_linkedin_message(_resume(), _jd(), "Acme Corp", "Alex Recruiter", llm)

    word_count = len(message.split())
    assert 60 <= word_count <= 120


def test_message_never_directly_requests_referral() -> None:
    llm = FakeLLMClient([_VALID_MESSAGE])

    message = generate_linkedin_message(_resume(), _jd(), "Acme Corp", "Alex Recruiter", llm)

    lowered = message.lower()
    blocked_phrases = (
        "refer me",
        "can you refer",
        "put in a good word",
        "submit my resume for",
    )
    for phrase in blocked_phrases:
        assert phrase not in lowered


def test_generator_retries_if_length_out_of_bounds() -> None:
    llm = FakeLLMClient([_TOO_SHORT_MESSAGE, _VALID_MESSAGE])

    message = generate_linkedin_message(_resume(), _jd(), "Acme Corp", "Alex Recruiter", llm)

    assert message == _VALID_MESSAGE
    assert llm.call_count == 2


def test_still_too_long_after_retry_truncates_at_sentence_boundary() -> None:
    llm = FakeLLMClient([_TOO_LONG_MESSAGE, _TOO_LONG_MESSAGE])

    message = generate_linkedin_message(_resume(), _jd(), "Acme Corp", "Alex Recruiter", llm)

    assert llm.call_count == 2
    word_count = len(message.split())
    assert 60 <= word_count <= 120
    # Must end at a sentence boundary, not mid-word/mid-sentence.
    assert message.endswith((".", "!", "?"))
    # The final character of the truncated text must not be a fragment of
    # a word that got cut off (i.e. the boundary character immediately
    # follows a complete original sentence).
    assert not message.endswith("..")


def test_still_has_blocked_phrase_after_retry_strips_only_offending_sentences() -> None:
    llm = FakeLLMClient([_PARTIALLY_BLOCKED_MESSAGE, _PARTIALLY_BLOCKED_MESSAGE])

    message = generate_linkedin_message(_resume(), _jd(), "Acme Corp", "Alex Recruiter", llm)

    assert llm.call_count == 2
    lowered = message.lower()
    for phrase in (
        "refer me",
        "can you refer",
        "put in a good word",
        "submit my resume for",
    ):
        assert phrase not in lowered
    # Valid, substantive content should survive the strip.
    assert "distributed systems" in message
    assert "platform modernization" in message


def test_fully_blocked_message_after_retry_raises_instead_of_empty_string() -> None:
    llm = FakeLLMClient([_FULLY_BLOCKED_MESSAGE, _FULLY_BLOCKED_MESSAGE])

    with pytest.raises(LinkedInMessageError):
        generate_linkedin_message(_resume(), _jd(), "Acme Corp", "Alex Recruiter", llm)

    assert llm.call_count == 2


def test_build_user_prompt_does_not_leak_literal_none_for_missing_company_or_recruiter() -> None:
    llm = FakeLLMClient([_VALID_MESSAGE])

    generate_linkedin_message(_resume(), _jd(), None, None, llm)

    prompt = llm.captured_user
    assert prompt is not None
    # The Python string "None" must never appear as a stand-in for a
    # missing company/recruiter name -- only the human-readable
    # placeholder text should show up.
    assert "None" not in prompt
    assert "(not provided -- do not mention a company name)" in prompt
    assert "(not provided -- do not address anyone by name)" in prompt
