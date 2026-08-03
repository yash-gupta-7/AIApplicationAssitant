"""LinkedIn recruiter outreach message generator: given a ``ResumeJSON``,
a ``JDAnalysis``, and an optional company/recruiter name, ask the LLM to
draft a short, professional/friendly/confident outreach message a
candidate could send a recruiter or hiring manager on LinkedIn.

The prompt explicitly forbids asking for a referral (this is an
introduction, not a referral request) and instructs a 60-120 word length.
The response is validated on both axes -- word count and a referral-phrase
blocklist -- and regenerated exactly once if either check fails.

Unlike ``app.jd.analyzer``/``app.llm.block_editor`` (which raise a typed
error once retries are exhausted), this generator never raises on a
still-failing response after the retry: a LinkedIn message is a
best-effort convenience feature, not something whose absence should break
the pipeline. Instead it applies a conservative, non-fabricating fallback:

- Too long: truncate at the last full sentence boundary at or under 120
  words. This can only ever remove content, never fabricate it.
- Too short: returned as-is. Mechanically padding a message to hit a word
  count would mean inventing sentences with no factual grounding, which
  violates this project's "never fabricate" principle everywhere else
  (see ``app.llm.block_editor`` module docstring). A short message is a
  lesser risk than a fabricated one.
- Blocklisted referral phrase still present: this is safety-critical (the
  one thing the prompt explicitly forbids), so the sentence(s) containing
  the offending phrase are stripped out entirely rather than shipped --
  see ``_strip_blocked_sentences``. A message with a sentence removed is
  preferable to one that asks for a referral.

If applying those fallbacks leaves fewer than ``_MIN_OUTPUT_WORDS`` words
(the degenerate case: every sentence in the response contained a blocked
phrase, so stripping leaves an empty or near-empty string), there is
nothing left to ship -- returning that silently would look like a
successful empty/garbage message with no signal to the caller. In that
case ``generate_linkedin_message`` raises ``LinkedInMessageError`` instead,
following the same "raise a typed error once retries are exhausted"
pattern used by ``app.jd.analyzer``/``app.llm.block_editor``.
"""

from __future__ import annotations

from app.jd.analyzer import JDAnalysis
from app.latex.json_model import ResumeJSON
from app.llm.client import LLMClient

__all__ = ["generate_linkedin_message", "LinkedInMessageError"]

_MAX_ATTEMPTS = 2
_MIN_WORDS = 60
_MAX_WORDS = 120

# Floor applied only to the retry-exhausted fallback path, after stripping
# blocked-phrase sentences and truncating for length. This is deliberately
# much lower than ``_MIN_WORDS``: a short-but-real message is an accepted
# fallback (see module docstring), but a result at or below this floor
# means the fallbacks left effectively nothing -- that's a failure to
# surface, not a message to ship.
_MIN_OUTPUT_WORDS = 10


class LinkedInMessageError(Exception):
    """Raised when, after the retry is exhausted, applying the length/
    referral-phrase fallbacks leaves fewer than ``_MIN_OUTPUT_WORDS`` words
    (e.g. every sentence in both LLM responses contained a blocked referral
    phrase, so ``_strip_blocked_sentences`` strips the message down to
    nothing). Shipping an empty or near-empty string silently would look
    like a successful generation with no signal that it effectively
    failed; raising here lets the caller retry the pipeline or surface an
    error instead.
    """

_BLOCKED_PHRASES: tuple[str, ...] = (
    "refer me",
    "can you refer",
    "put in a good word",
    "submit my resume for",
)

_SYSTEM_PROMPT = (
    "You are drafting a short LinkedIn outreach message that a job "
    "candidate will send directly to a recruiter or hiring manager.\n\n"
    "Rules:\n"
    "- Write between 60 and 120 words. This is a hard requirement.\n"
    "- Tone: professional, friendly, and confident -- never desperate or "
    "generic.\n"
    "- Personalize the message using the company name and/or the "
    "recruiter's/hiring manager's name ONLY if they are given to you "
    "below. If a company or recruiter name is not given, write a message "
    "that reads naturally without one -- do not invent a company or "
    "person's name.\n"
    "- Reference specific skills or experience from the candidate's "
    "resume that connect to the job description, without fabricating "
    "anything not present in the resume.\n"
    "- Do NOT directly ask the recruiter to refer the candidate, pass "
    "along their resume, or \"put in a good word.\" This message is an "
    "introduction and expression of interest, not a referral request.\n"
    "- Respond with ONLY the message text and no other commentary, "
    "preamble, or quotation marks."
)


def _resume_summary(resume: ResumeJSON) -> str:
    lines: list[str] = []
    for section in resume.sections:
        for block in section.blocks:
            if block.kind in ("bullet", "summary"):
                lines.append(f"- {block.text}")
    return "\n".join(lines) if lines else "(no resume content available)"


def _build_user_prompt(
    resume: ResumeJSON,
    jd: JDAnalysis,
    company: str | None,
    recruiter_name: str | None,
) -> str:
    parts = [
        f"Job title/seniority: {jd.seniority}",
        f"Key skills from the job description: {', '.join(jd.skills) or '(none listed)'}",
        f"Key responsibilities: {', '.join(jd.responsibilities) or '(none listed)'}",
        "",
        "Candidate's relevant resume content:",
        _resume_summary(resume),
        "",
        f"Company name: {company if company else '(not provided -- do not mention a company name)'}",
        (
            "Recruiter/hiring manager name: "
            f"{recruiter_name if recruiter_name else '(not provided -- do not address anyone by name)'}"
        ),
    ]
    return "\n".join(parts)


def _word_count(text: str) -> int:
    return len(text.split())


def _contains_blocked_phrase(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in _BLOCKED_PHRASES)


def _is_valid(text: str) -> bool:
    return _MIN_WORDS <= _word_count(text) <= _MAX_WORDS and not _contains_blocked_phrase(text)


def _truncate_to_word_limit(text: str) -> str:
    """Best-effort fallback for a too-long message: cut at the last
    sentence boundary ('.', '!', or '?') that ends at or before word 120,
    so the result never trails off mid-sentence. If no sentence boundary
    exists within the limit (e.g. one giant run-on sentence), falls back
    to a hard word-count cut, since a mid-sentence truncation is still
    less risky than shipping an over-length message.
    """
    words = text.split()
    if len(words) <= _MAX_WORDS:
        return text

    truncated = " ".join(words[:_MAX_WORDS])
    last_boundary = max(truncated.rfind("."), truncated.rfind("!"), truncated.rfind("?"))
    if last_boundary != -1 and _word_count(truncated[: last_boundary + 1]) >= _MIN_WORDS:
        return truncated[: last_boundary + 1]
    return truncated


def _strip_blocked_sentences(text: str) -> str:
    """Best-effort fallback for a message that still contains a blocked
    referral phrase after the retry: drop whole sentences containing a
    blocked phrase rather than ship a message that asks for a referral.
    Splits naively on '.', '!', '?' -- adequate for the short, simple
    sentences this message type produces.
    """
    import re

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [s for s in sentences if not _contains_blocked_phrase(s)]
    return " ".join(kept).strip()


def generate_linkedin_message(
    resume: ResumeJSON,
    jd: JDAnalysis,
    company: str | None,
    recruiter_name: str | None,
    llm: LLMClient,
) -> str:
    """Generate a 60-120 word LinkedIn outreach message for ``resume``
    tailored to ``jd``, optionally personalized with ``company`` and
    ``recruiter_name`` (both optional -- pass ``None`` if unknown).

    Calls ``llm.complete(...)`` with a prompt instructing a 60-120 word,
    professional/friendly/confident message that never asks for a
    referral. If the response fails length or referral-blocklist
    validation, regenerates exactly once. If the retry also fails
    validation, falls back rather than raising (see module docstring for
    the exact fallback behavior per failure mode) -- unless the fallbacks
    leave fewer than ``_MIN_OUTPUT_WORDS`` words, in which case
    ``LinkedInMessageError`` is raised (see that class's docstring).
    """
    user_prompt = _build_user_prompt(resume, jd, company, recruiter_name)

    last_response = ""
    for _attempt in range(_MAX_ATTEMPTS):
        response = llm.complete(_SYSTEM_PROMPT, user_prompt, max_tokens=512).strip()
        if _is_valid(response):
            return response
        last_response = response

    # Retry exhausted and still invalid: apply best-effort fallbacks.
    # Referral-phrase safety takes priority over length -- strip offending
    # sentences first, then re-check/trim length on what remains.
    message = last_response
    if _contains_blocked_phrase(message):
        message = _strip_blocked_sentences(message)
    if _word_count(message) > _MAX_WORDS:
        message = _truncate_to_word_limit(message)

    if _word_count(message) < _MIN_OUTPUT_WORDS:
        raise LinkedInMessageError(
            "LLM did not return a usable LinkedIn message after "
            f"{_MAX_ATTEMPTS} attempts: after stripping blocked referral "
            "phrases and/or truncating for length, fewer than "
            f"{_MIN_OUTPUT_WORDS} words remained."
        )
    return message
