"""ATS (Applicant Tracking System) compatibility report.

Pure heuristic analysis over an already-parsed :class:`~app.latex.json_model.ResumeJSON`
(Task 7) and an already-extracted :class:`~app.jd.analyzer.JDAnalysis` (Task
19) -- no LLM calls, no network access. It only reports keyword coverage
against the job description and blends that with the Task 10 rule-based
quality score; it never rewrites resume text and never invents content.

Every suggestion is drawn from a small fixed template set that only ever
proposes *wording/keyword-placement* changes for content the candidate may
already have -- never an instruction to add/invent experience the resume
doesn't contain. This mirrors the same non-fabrication guarantee the Task 10
quality analyzer and Task 19 JD analyzer make.
"""

from __future__ import annotations

from pydantic import BaseModel

from app.jd.analyzer import JDAnalysis
from app.latex.json_model import ResumeJSON
from app.quality.analyzer import analyze_quality

__all__ = ["ATSReport", "generate_ats_report"]

# Blend weights for the final `score`: mostly keyword coverage, with a
# smaller contribution from overall resume wording quality (Task 10's
# `QualityReport.overall_score`, which is already on the same 0-100 scale).
_KEYWORD_WEIGHT = 0.7
_QUALITY_WEIGHT = 0.3

# The one and only suggestion template. Every suggestion string produced by
# this module is this template filled in with a missing keyword -- never
# free-form/LLM-generated text -- so it can never phrase itself as "add
# experience with X" or otherwise ask the user to fabricate a qualification.
_SUGGESTION_TEMPLATE = (
    "Consider naturally incorporating '{kw}' if you have relevant experience with it"
)
_WEAKNESS_TEMPLATE = (
    "Resume does not currently mention '{kw}', which the job description highlights"
)
_STRENGTH_TEMPLATE = "Resume already includes the keyword '{kw}'"


class ATSReport(BaseModel):
    score: int
    keyword_coverage: dict[str, bool]
    missing_keywords: list[str]
    strengths: list[str]
    weaknesses: list[str]
    suggestions: list[str]


def _all_block_text(resume: ResumeJSON) -> str:
    """Concatenate every block's text across every section, lowercased.

    ``TextBlock.text`` is a raw LaTeX-shaped slice (per the Task 7/8
    convention) and may contain escapes like ``\\%``/``\\&``. Most ATS
    keywords (e.g. "Kubernetes", "Python", "CI/CD") contain no such
    punctuation, so a plain lowercase substring match is sufficient here;
    this module never modifies or writes back to ``resume``.
    """
    return " ".join(
        block.text for section in resume.sections for block in section.blocks
    ).lower()


def generate_ats_report(resume: ResumeJSON, jd: JDAnalysis) -> ATSReport:
    """Score ``resume`` against ``jd.ats_keywords`` and report coverage.

    Keyword matching is case-insensitive substring matching across all
    concatenated block text. The final ``score`` blends keyword coverage
    (70%) with Task 10's rule-based ``QualityReport.overall_score`` (30%),
    both already on a 0-100 scale. Suggestions/weaknesses are templated
    strictly off missing keywords using the module's single safe template,
    never free-form text, so they can never ask the user to invent
    experience.
    """
    haystack = _all_block_text(resume)
    keywords = jd.ats_keywords

    keyword_coverage: dict[str, bool] = {}
    covered: list[str] = []
    missing: list[str] = []
    for kw in keywords:
        present = kw.lower() in haystack
        keyword_coverage[kw] = present
        (covered if present else missing).append(kw)

    total_keywords = len(keywords)
    keyword_score = (100.0 * len(covered) / total_keywords) if total_keywords else 100.0

    quality_report = analyze_quality(resume)
    blended = _KEYWORD_WEIGHT * keyword_score + _QUALITY_WEIGHT * quality_report.overall_score
    score = round(blended)

    strengths = [_STRENGTH_TEMPLATE.format(kw=kw) for kw in covered]
    weaknesses = [_WEAKNESS_TEMPLATE.format(kw=kw) for kw in missing]
    suggestions = [_SUGGESTION_TEMPLATE.format(kw=kw) for kw in missing]

    return ATSReport(
        score=score,
        keyword_coverage=keyword_coverage,
        missing_keywords=missing,
        strengths=strengths,
        weaknesses=weaknesses,
        suggestions=suggestions,
    )
