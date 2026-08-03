"""Tests for the rule-based resume quality analyzer.

The analyzer is pure heuristic analysis over already-parsed ``ResumeJSON``
(Task 7) -- no LLM calls. It only *flags* existing wording issues (weak
verbs, passive voice, overlong sentences, repetitive phrasing); it never
proposes a specific rewrite or invents content, so `suggestion` strings are
phrasing-only guidance, not fabricated replacement text.
"""

from app.latex.json_model import ResumeJSON, ResumeSection, TextBlock
from app.quality.analyzer import analyze_quality


def _resume(blocks: list[TextBlock], section_name: str = "Experience") -> ResumeJSON:
    return ResumeJSON(
        contact={},
        sections=[ResumeSection(name=section_name, blocks=blocks)],
        raw_tex="",
    )


def _block(block_id: str, text: str, kind: str = "bullet") -> TextBlock:
    return TextBlock(id=block_id, kind=kind, text=text, latex_span=(0, len(text)))


def test_detects_weak_action_verb() -> None:
    block = _block("Experience[0].blocks[0]", "Responsible for managing a team")
    resume = _resume([block])

    report = analyze_quality(resume)

    weak_verb_findings = [f for f in report.findings if f.issue_type == "weak_verb"]
    assert len(weak_verb_findings) == 1
    finding = weak_verb_findings[0]
    assert finding.block_id == "Experience[0].blocks[0]"
    assert "responsible for" in finding.detail.lower()


def test_detects_passive_voice() -> None:
    block = _block("Experience[0].blocks[0]", "The project was completed by me")
    resume = _resume([block])

    report = analyze_quality(resume)

    passive_findings = [f for f in report.findings if f.issue_type == "passive_voice"]
    assert len(passive_findings) == 1
    assert passive_findings[0].block_id == "Experience[0].blocks[0]"


def test_detects_long_sentence() -> None:
    long_text = (
        "Collaborated with cross-functional stakeholders across engineering "
        "product and design teams to plan build test and ship a brand new "
        "customer facing analytics dashboard that tracked usage patterns "
        "over time for every major account segment we supported globally"
    )
    assert len(long_text.split()) > 35
    block = _block("Experience[0].blocks[0]", long_text)
    resume = _resume([block])

    report = analyze_quality(resume)

    long_sentence_findings = [
        f for f in report.findings if f.issue_type == "long_sentence"
    ]
    assert len(long_sentence_findings) == 1
    assert long_sentence_findings[0].block_id == "Experience[0].blocks[0]"


def test_detects_repetitive_wording() -> None:
    block_a = _block("Experience[0].blocks[0]", "Managed a team of five engineers.")
    block_b = _block(
        "Experience[0].blocks[1]", "Managed a portfolio of client accounts."
    )
    resume = _resume([block_a, block_b])

    report = analyze_quality(resume)

    repetition_findings = [f for f in report.findings if f.issue_type == "repetition"]
    assert len(repetition_findings) == 2
    flagged_ids = {f.block_id for f in repetition_findings}
    assert flagged_ids == {"Experience[0].blocks[0]", "Experience[0].blocks[1]"}


def test_overall_score_is_bounded_and_clean_resume_scores_high() -> None:
    block = _block(
        "Experience[0].blocks[0]",
        "Designed and shipped a distributed job-scheduling service handling "
        "2M+ tasks/day.",
    )
    resume = _resume([block])

    report = analyze_quality(resume)

    assert 0 <= report.overall_score <= 100
    assert report.overall_score == 100
    assert report.findings == []


def test_findings_never_contain_fabricated_rewrite_text() -> None:
    """Suggestions must be style guidance, not invented replacement content."""
    block = _block("Experience[0].blocks[0]", "Responsible for managing a team")
    resume = _resume([block])

    report = analyze_quality(resume)

    for finding in report.findings:
        # The suggestion should never quote a full alternative sentence --
        # heuristic proxy: it must not exceed a short phrasing tip in length.
        assert len(finding.suggestion) < 200
