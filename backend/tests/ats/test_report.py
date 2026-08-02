"""Tests for the ATS compatibility report generator.

The generator is pure heuristic analysis over an already-parsed
``ResumeJSON`` (Task 7) and an already-extracted ``JDAnalysis`` (Task 19) --
no LLM calls. Its keyword-coverage math composes with the Task 10 quality
analyzer's ``overall_score`` (also pure heuristic, 0-100 scale). Suggestions
must never instruct the user to fabricate/invent experience -- only
wording/keyword-placement suggestions drawn from a small fixed template set.
"""

from app.ats.report import generate_ats_report
from app.jd.analyzer import JDAnalysis
from app.latex.json_model import ResumeJSON, ResumeSection, TextBlock


def _resume(blocks: list[TextBlock], section_name: str = "Experience") -> ResumeJSON:
    return ResumeJSON(
        contact={},
        sections=[ResumeSection(name=section_name, blocks=blocks)],
        raw_tex="",
    )


def _block(block_id: str, text: str, kind: str = "bullet") -> TextBlock:
    return TextBlock(id=block_id, kind=kind, text=text, latex_span=(0, len(text)))


def _jd(ats_keywords: list[str]) -> JDAnalysis:
    return JDAnalysis(
        skills=[],
        technologies=[],
        responsibilities=[],
        seniority="mid",
        ats_keywords=ats_keywords,
    )


def test_generate_ats_report_flags_missing_keywords() -> None:
    block = _block("Experience[0].blocks[0]", "Built services using Python extensively")
    resume = _resume([block])
    jd = _jd(["Kubernetes", "Python", "CI/CD"])

    report = generate_ats_report(resume, jd)

    assert report.missing_keywords == ["Kubernetes", "CI/CD"]
    assert report.keyword_coverage == {
        "Kubernetes": False,
        "Python": True,
        "CI/CD": False,
    }


def test_suggestions_never_ask_to_invent_experience() -> None:
    block = _block("Experience[0].blocks[0]", "Built services using Python extensively")
    resume = _resume([block])
    jd = _jd(["Kubernetes", "Python", "CI/CD"])

    report = generate_ats_report(resume, jd)

    allowed_templates = [
        "Consider naturally incorporating '{kw}' if you have relevant experience with it",
    ]
    forbidden_phrases = [
        "add experience with",
        "add experience in",
        "gain experience",
        "invent",
        "fabricate",
        "make up",
        "pretend",
        "claim you have",
        "acquire experience",
    ]

    assert report.suggestions, "expected at least one suggestion for missing keywords"
    for suggestion in report.suggestions:
        assert any(
            suggestion == template.format(kw=kw)
            for template in allowed_templates
            for kw in report.missing_keywords
        ), f"suggestion not drawn from the fixed safe template set: {suggestion!r}"
        lowered = suggestion.lower()
        for phrase in forbidden_phrases:
            assert phrase not in lowered, f"unsafe phrase {phrase!r} found in suggestion: {suggestion!r}"
