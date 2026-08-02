"""Tests for the LinkedIn recruiter outreach message generator: given a
``ResumeJSON``, ``JDAnalysis``, and optional company/recruiter name, ask the
LLM to draft a short, professional outreach message that never directly
asks for a referral.

These tests use a ``FakeLLMClient`` test double that satisfies the
``LLMClient`` protocol and returns canned responses -- no real LLM API is
called here.
"""

from __future__ import annotations

from app.jd.analyzer import JDAnalysis
from app.latex.json_model import ResumeJSON
from app.linkedin.message import generate_linkedin_message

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
