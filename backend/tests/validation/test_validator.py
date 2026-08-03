"""Tests for the validation guardrails: the last line of defense against
the project's #1 forbidden behavior (fabrication) and against structural
damage to the resume (dropped sections/blocks, shrunken content, mutated
contact info, edited Education/Certifications).
"""

from __future__ import annotations

from app.latex.json_model import ResumeJSON, ResumeSection, TextBlock
from app.llm.block_editor import BlockEditResult
from app.validation.validator import build_resume_vocabulary, validate_edit, validate_resume


def make_block(
    text: str,
    *,
    block_id: str = "Experience[0].blocks[0]",
    kind: str = "bullet",
    locked: bool = False,
) -> TextBlock:
    return TextBlock(
        id=block_id,
        kind=kind,
        text=text,
        latex_span=(0, len(text)),
        locked=locked,
    )


def make_result(original: TextBlock, updated_text: str) -> BlockEditResult:
    return BlockEditResult(
        original_text=original.text,
        updated_text=updated_text,
        reason="Aligned wording with the job description.",
        locked=original.locked,
    )


def make_resume(sections: list[ResumeSection], contact: dict[str, str] | None = None) -> ResumeJSON:
    return ResumeJSON(
        contact=contact if contact is not None else {"name": "Jane Doe", "email": "jane@example.com"},
        sections=sections,
        raw_tex="",
    )


# --- validate_edit -------------------------------------------------------


def test_validate_edit_rejects_new_technology_not_in_original() -> None:
    original = make_block("Built backend services in Python.")
    result = make_result(original, "Built backend services in Python and Kubernetes.")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("Kubernetes" in v for v in validation.violations)


def test_validate_edit_rejects_new_metric() -> None:
    original = make_block("Improved the checkout experience for enterprise customers.")
    result = make_result(original, "Improved checkout and increased revenue by 40%.")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("40" in v for v in validation.violations)


def test_validate_edit_accepts_truthful_rewording() -> None:
    original = make_block("Managed a team of 5 engineers")
    result = make_result(original, "Led a 5-engineer team")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations
    assert validation.violations == []


# --- Fix Round 1: LaTeX-normalizer false negative ------------------------


def test_validate_edit_rejects_fabrication_hidden_by_stray_backslash() -> None:
    """A LaTeX-command stripper applied to the *updated* (plain) side would
    consume the backslash and the whole following word, deleting the
    fabricated token before the claim-checker ever saw it."""
    original = make_block("Built services in Python.")
    result = make_result(original, "Built services in Python and \\Kubernetes.")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("Kubernetes" in v for v in validation.violations)


# --- Fix Round 1: capitalization-gated detection -------------------------


def test_validate_edit_rejects_lowercase_technology_fabrication() -> None:
    original = make_block("Built a recommendation service using postgres.")
    result = make_result(original, "Built a recommendation service using supabase and pinecone.")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("supabase" in v for v in validation.violations)
    assert any("pinecone" in v for v in validation.violations)


def test_validate_edit_rejects_lowercase_platform_fabrication() -> None:
    original = make_block("Shipped features for the mobile app.")
    result = make_result(original, "Shipped features across ios and android apps.")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("ios" in v for v in validation.violations)
    assert any("android" in v for v in validation.violations)


# --- Fix Round 1: spelled-out / word-form magnitudes ---------------------


def test_validate_edit_rejects_spelled_out_magnitude_fabrication() -> None:
    original = make_block("Improved checkout conversion for enterprise customers.")
    result = make_result(original, "Improved checkout, increasing conversion by forty percent.")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("forty" in v for v in validation.violations)


# --- Fix Round 1: number reused with a new, unlicensed claim -------------


def test_validate_edit_rejects_number_reused_for_new_claim() -> None:
    original = make_block("Reduced p95 latency by 40% via caching.")
    result = make_result(
        original,
        "Reduced p95 latency by 40% and cut infrastructure cost by 40%.",
    )

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("40" in v and "new claim" in v for v in validation.violations)


# --- Fix Round 1: -es over-stripping («sales» vs «sale») -----------------


def test_validate_edit_accepts_singular_to_plural_reword_without_over_stripping() -> None:
    original = make_block("Analyzed sale data.")
    result = make_result(original, "Analyzed Sales data.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


# --- Fix Round 1: locked-block comparison must be raw, not normalized ----


def test_validate_edit_rejects_locked_block_latex_stripped_to_plain() -> None:
    original = make_block("\\textbf{X}", locked=True)
    result = make_result(original, "X")

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("Locked block" in v for v in validation.violations)


# --- Fix Round 1: mismatched BlockEditResult.original_text ---------------


def test_validate_edit_rejects_mismatched_original_text() -> None:
    original = make_block("Built backend services in Python.")
    mismatched = BlockEditResult(
        original_text="A completely different block's text.",
        updated_text="Built backend services in Python.",
        reason="Aligned wording with the job description.",
        locked=False,
    )

    validation = validate_edit(original, mismatched)

    assert validation.passed is False
    assert any("different block" in v for v in validation.violations)


# --- Fix Round 2: decimal / thousands-separator fragmentation -----------


def test_validate_edit_accepts_unchanged_decimal_number() -> None:
    original = make_block("Cut latency by 2.5 seconds.")
    result = make_result(original, "Cut latency by 2.5 seconds.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


def test_validate_edit_accepts_unchanged_thousands_separator_number() -> None:
    original = make_block("Supported 1,200 clients.")
    result = make_result(original, "Supported 1,200 clients.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


def test_validate_edit_accepts_unchanged_multiple_decimal_numbers() -> None:
    original = make_block("Improved NPS from 4.5 to 4.9.")
    result = make_result(original, "Improved NPS from 4.5 to 4.9.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


def test_validate_edit_still_rejects_number_reused_for_new_claim_after_decimal_fix() -> None:
    """Re-confirm Round 1 finding 4 (number-reuse-with-new-claim) still
    correctly rejects after masking numbers for the clause split."""
    original = make_block("Reduced p95 latency by 40% via caching.")
    result = make_result(
        original,
        "Reduced p95 latency by 40% and cut infrastructure cost by 40%.",
    )

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("40" in v and "new claim" in v for v in validation.violations)


# --- Fix Round 3: trailing-period number must not merge clauses ---------


def test_validate_edit_rejects_number_reused_across_sentence_boundary() -> None:
    """The Round 2 masking fix greedily consumed the trailing "." of a
    bare number like "12.", so its clause context merged across the
    sentence boundary into the next sentence. That let a fabricated
    reuse of "12" -- attached to a brand-new claim it was never
    originally attached to -- slip through undetected."""
    original = make_block("Grew the latency team to 12. Managed the revenue pipeline.")
    result = make_result(
        original,
        "Grew the latency team to 12. Managed the revenue pipeline of 12.",
    )

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("12" in v and "new claim" in v for v in validation.violations)


# --- Fix Round 2: unchanged text echoing original LaTeX markup ----------


def test_validate_edit_accepts_unchanged_text_with_latex_markup() -> None:
    original = make_block("Built \\textbf{Python} services.")
    result = make_result(original, "Built \\textbf{Python} services.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


# --- Fix Round 2: symmetric hyphen/apostrophe rewording ------------------


def test_validate_edit_accepts_rehyphenated_original_phrase() -> None:
    original = make_block("Built dashboards enabling real time analytics.")
    result = make_result(original, "Built dashboards enabling real-time analytics.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


def test_validate_edit_accepts_rehyphenated_cross_functional_phrase() -> None:
    original = make_block("Led a cross functional initiative.")
    result = make_result(original, "Led a cross-functional initiative.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


def test_validate_edit_accepts_possessive_rewording_of_original_phrase() -> None:
    original = make_block("Increased company revenue significantly.")
    result = make_result(original, "Increased company's revenue significantly.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


# --- validate_resume -----------------------------------------------------


def _experience() -> ResumeSection:
    return ResumeSection(
        name="Experience",
        blocks=[
            make_block(
                "Designed and shipped a distributed job-scheduling service handling many tasks.",
                block_id="Experience[0].blocks[0]",
            ),
            make_block(
                "Reduced API p95 latency by 40\\% through query optimization and caching.",
                block_id="Experience[0].blocks[1]",
            ),
        ],
    )


def _projects() -> ResumeSection:
    return ResumeSection(
        name="Projects",
        blocks=[
            make_block(
                "Built an AI-driven pipeline that tailors LaTeX resumes to job descriptions.",
                block_id="Projects[0].blocks[0]",
            )
        ],
    )


def test_validate_resume_rejects_removed_section() -> None:
    original = make_resume([_experience(), _projects()])
    updated = make_resume([_experience()])

    validation = validate_resume(original, updated)

    assert validation.passed is False
    assert any("Projects" in v for v in validation.violations)


def test_validate_resume_rejects_length_drop_over_threshold() -> None:
    words = ["word"] * 100
    original = make_resume(
        [ResumeSection(name="Experience", blocks=[make_block(" ".join(words))])]
    )
    updated = make_resume(
        [ResumeSection(name="Experience", blocks=[make_block(" ".join(words[:70]))])]
    )

    validation = validate_resume(original, updated)

    assert validation.passed is False
    assert any("word count" in v.lower() for v in validation.violations)


def test_validate_edit_accepts_generic_connector_and_filler_wording() -> None:
    """Regression test for a real over-rejection found in live testing: a
    fast model's generic connector/filler wording ("leveraging",
    "expertise", "demonstrating", "strong", "focus") was being rejected as
    fabrication on nearly every edit, even when the rewrite introduced no
    new fact, technology, or metric.
    """
    original = make_block(
        "Reduced API p95 latency by 40% through query optimization and caching."
    )
    result = make_result(
        original,
        "Demonstrated strong expertise in query optimization and caching, "
        "leveraging this focus to reduce API p95 latency by 40%.",
    )

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


def test_validate_edit_still_rejects_named_technology_alongside_filler_wording() -> None:
    """The loosening above must not create a blanket exemption -- a
    specific, fabricated technology name must still be caught even when
    it's wrapped in now-whitelisted filler wording.
    """
    original = make_block(
        "Designed and shipped a distributed job-scheduling service handling 2M+ tasks/day."
    )
    result = make_result(
        original,
        "Designed and shipped a distributed job-scheduling service, "
        "leveraging Python and cloud infrastructure to handle tasks daily, "
        "demonstrating strong expertise in scalable backend technologies.",
    )

    validation = validate_edit(original, result)

    assert validation.passed is False
    assert any("Python" in v for v in validation.violations)


def test_singular_normalization_does_not_break_stopwords_ending_in_bare_s() -> None:
    """Regression test for the bug the fix above surfaced: naive
    de-pluralization ("focus" -> "focu", "this" -> "thi") was mangling
    already-canonical stopwords before the stopword-set lookup, so
    literal, correctly-spelled common words were flagged as
    unrecognized/fabricated claims.
    """
    original = make_block("Built a small internal tool for the team.")
    result = make_result(original, "Built this small internal tool with focus for the team.")

    validation = validate_edit(original, result)

    assert validation.passed is True, validation.violations


# --- whole-resume vocabulary widening -------------------------------------
#
# Found via live testing: a real model naturally reuses a resume's own
# established vocabulary across bullets when tailoring (e.g. "distributed"
# already used in one Experience bullet, applied to a Projects bullet being
# reworded) -- rejecting that as fabrication because it wasn't in THIS
# block's own original text was too strict. `resume_vocabulary` widens
# `validate_edit`'s allowlist to the whole resume; omitting it preserves
# the original per-block-only behavior.


def test_build_resume_vocabulary_aggregates_across_all_sections_and_blocks() -> None:
    resume = make_resume(
        [
            ResumeSection(
                name="Experience",
                blocks=[make_block("Designed a distributed job-scheduling service.")],
            ),
            ResumeSection(
                name="Projects",
                blocks=[make_block("Built a personal budgeting app.")],
            ),
        ]
    )

    vocabulary = build_resume_vocabulary(resume)

    assert "distributed" in vocabulary
    assert "budgeting" in vocabulary


def test_validate_edit_allows_word_traceable_to_a_different_block_via_resume_vocabulary() -> None:
    """The core fix: "distributed" never appears in THIS block's own
    original text, but does appear elsewhere in the resume, so passing
    `resume_vocabulary` must allow it -- and omitting it must still reject
    it (proving the widening, not some unrelated change, is what allows it).
    """
    original = make_block(
        "Built a personal budgeting app.", block_id="Projects[0].blocks[0]"
    )
    result = make_result(
        original, "Built a distributed personal budgeting app."
    )
    resume_vocabulary = {"distributed"}  # as if licensed by another block

    without_resume_vocab = validate_edit(original, result)
    assert without_resume_vocab.passed is False

    with_resume_vocab = validate_edit(original, result, resume_vocabulary)
    assert with_resume_vocab.passed is True, with_resume_vocab.violations


def test_validate_edit_still_rejects_word_absent_from_entire_resume() -> None:
    """The widening is not a blanket exemption: a word absent from both
    this block's text AND the wider resume vocabulary must still be
    rejected.
    """
    original = make_block(
        "Built a personal budgeting app.", block_id="Projects[0].blocks[0]"
    )
    result = make_result(original, "Built a Kubernetes-based budgeting app.")
    resume_vocabulary = {"distributed"}  # does not license "Kubernetes"

    validation = validate_edit(original, result, resume_vocabulary)

    assert validation.passed is False
    assert any("Kubernetes" in v for v in validation.violations)


def test_validate_edit_does_not_widen_number_traceability_via_resume_vocabulary() -> None:
    """Numbers are deliberately excluded from the whole-resume widening: a
    metric must still trace back to THIS block's own text, never merely to
    some other number appearing anywhere else in the resume, since a
    number is tied to the specific claim it was measured against.
    """
    original = make_block(
        "Built a personal budgeting app.", block_id="Projects[0].blocks[0]"
    )
    result = make_result(original, "Built a budgeting app used by 50 teams.")
    # "50" is real elsewhere in the resume (e.g. team size in Experience),
    # but that must not license attaching it to an unrelated new claim here.
    resume_vocabulary = {"team"}

    validation = validate_edit(original, result, resume_vocabulary)

    assert validation.passed is False
    assert any("50" in v for v in validation.violations)
