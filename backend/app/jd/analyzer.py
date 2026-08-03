"""JD analyzer: extracts structured fields (skills, technologies,
responsibilities, seniority, ATS keywords) from raw job description text
via an LLM.

Extraction must be faithful to the source JD (see ``app.jd.extractors``):
the prompt below explicitly instructs the LLM to extract only what is
stated or clearly implied in the job description text itself, never to
invent "typical" requirements for the role. This module does not call a
real LLM provider -- it depends only on the ``LLMClient`` protocol
(``app.llm.client.LLMClient``); a concrete provider implementation lands
in a later task.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from app.llm.client import LLMClient, strip_markdown_json_fence

_MAX_ATTEMPTS = 2

_SYSTEM_PROMPT = (
    "You are a job description analyzer. Given the full text of a job "
    "posting, extract structured information from it as strict JSON.\n\n"
    "Rules:\n"
    "- Only extract skills, technologies, responsibilities, and keywords "
    "that are stated or clearly implied by the job description text you "
    "are given.\n"
    "- Do NOT invent, assume, or add \"typical\" requirements, skills, or "
    "responsibilities for this kind of role that are not present in the "
    "provided text.\n"
    "- If the job description does not mention a seniority level "
    "explicitly, infer it only from clear signals in the text (e.g. a "
    "title like \"Senior\", years of experience required); do not guess.\n"
    "- Respond with ONLY a single JSON object and no other text, matching "
    "exactly this shape:\n"
    "{\n"
    '  "skills": string[],\n'
    '  "technologies": string[],\n'
    '  "responsibilities": string[],\n'
    '  "seniority": string,\n'
    '  "ats_keywords": string[]\n'
    "}"
)


class JDAnalysis(BaseModel):
    """Structured fields extracted from a job description by the LLM."""

    skills: list[str]
    technologies: list[str]
    responsibilities: list[str]
    seniority: str
    ats_keywords: list[str]


class JDAnalyzerError(Exception):
    """Raised when the LLM fails to return a parseable ``JDAnalysis`` after
    all retry attempts have been exhausted.
    """


def analyze_jd(text: str, llm: LLMClient) -> JDAnalysis:
    """Extract structured fields from job description ``text`` using ``llm``.

    Calls ``llm.complete(...)`` with a prompt instructing it to return
    strict JSON matching ``JDAnalysis``'s fields, extracting only what is
    present in ``text`` (never fabricating typical requirements for the
    role). If the response is malformed (invalid JSON or fails validation
    against ``JDAnalysis``), retries exactly once before raising
    ``JDAnalyzerError``.
    """
    user_prompt = f"Job description:\n\n{text}"

    last_error: Exception | None = None
    for _attempt in range(_MAX_ATTEMPTS):
        response = llm.complete(_SYSTEM_PROMPT, user_prompt, max_tokens=1024)
        try:
            return JDAnalysis.model_validate_json(strip_markdown_json_fence(response))
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            continue

    raise JDAnalyzerError(
        "LLM did not return a valid JD analysis JSON after "
        f"{_MAX_ATTEMPTS} attempts"
    ) from last_error
