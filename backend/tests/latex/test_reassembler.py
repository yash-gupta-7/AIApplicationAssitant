"""Tests for the surgical reassembler.

The single property this module exists to defend: reassembling never
*regenerates* the resume, it only patches the byte ranges named by the
edited blocks' ``latex_span``. Every other character of ``raw_tex`` must
survive byte-identical, so the tests below diff the output against the
original character-by-character *outside* the edited spans rather than
eyeballing a substring.
"""

from pathlib import Path

import pytest

from app.latex.json_model import ResumeJSON, TextBlock, to_resume_json
from app.latex.parser import parse_tex
from app.latex.reassembler import escape_latex, escape_latex_strict, reassemble

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_resume.tex"


@pytest.fixture(scope="module")
def fixture_tex() -> str:
    return FIXTURE_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def resume(fixture_tex: str) -> ResumeJSON:
    return to_resume_json(parse_tex(fixture_tex), fixture_tex)


def all_blocks(resume: ResumeJSON) -> list[TextBlock]:
    return [b for section in resume.sections for b in section.blocks]


def assert_untouched(
    original: str, patched: str, replacements: list[tuple[int, int, str]]
) -> None:
    """Assert `patched` == `original` outside the replaced spans.

    `replacements` is a list of ``(start, end, replacement_text)``. The
    check is done by reconstructing the untouched runs from both documents
    and comparing them character-by-character.
    """
    ordered = sorted(replacements)
    orig_cursor = 0
    patched_cursor = 0

    for start, end, new_text in ordered:
        run_len = start - orig_cursor
        orig_run = original[orig_cursor : orig_cursor + run_len]
        patched_run = patched[patched_cursor : patched_cursor + run_len]
        assert orig_run == patched_run, (
            f"document diverges before offset {start}: "
            f"{_first_diff(orig_run, patched_run)}"
        )
        patched_cursor += run_len
        assert patched[patched_cursor : patched_cursor + len(new_text)] == new_text
        patched_cursor += len(new_text)
        orig_cursor = end

    assert original[orig_cursor:] == patched[patched_cursor:], (
        "document tail diverges: "
        f"{_first_diff(original[orig_cursor:], patched[patched_cursor:])}"
    )
    # Nothing trails the final untouched run.
    assert len(patched) == patched_cursor + len(original) - orig_cursor


def _first_diff(a: str, b: str) -> str:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f"at index {i}: {a[max(0, i - 20):i + 20]!r} != {b[max(0, i - 20):i + 20]!r}"
    return f"length differs: {len(a)} vs {len(b)}"


def test_reassemble_with_no_edits_is_the_identity(resume: ResumeJSON) -> None:
    assert reassemble(resume, {}) == resume.raw_tex


def test_reassemble_replaces_only_targeted_span(
    resume: ResumeJSON, fixture_tex: str
) -> None:
    experience = next(s for s in resume.sections if s.name == "Experience")
    target = [b for b in experience.blocks if b.kind == "bullet"][0]
    new_text = "Rebuilt the scheduler to handle 5M+ tasks/day at 99.99% uptime."

    out = reassemble(resume, {target.id: new_text})

    start, end = target.latex_span
    escaped = escape_latex_strict(new_text)
    # (a) the new bullet text lands exactly at the block's span
    assert out[start : start + len(escaped)] == escaped
    assert "99.99\\% uptime" in out
    # the old text is gone
    assert fixture_tex[start:end] not in out
    # (b) every other character is byte-identical
    assert_untouched(fixture_tex, out, [(start, end, escaped)])
    # the source object was not mutated
    assert resume.raw_tex == fixture_tex


def test_reassemble_multiple_edits_do_not_corrupt_offsets(
    resume: ResumeJSON, fixture_tex: str
) -> None:
    experience = next(s for s in resume.sections if s.name == "Experience")
    projects = next(s for s in resume.sections if s.name == "Projects")
    skills = next(s for s in resume.sections if s.name == "Skills")

    exp_bullets = [b for b in experience.blocks if b.kind == "bullet"]
    # Deliberately non-adjacent: two bullets from Experience with another
    # bullet between them, one from Projects, and the Skills body block --
    # spread across the whole document so a mis-ordered patch loop would
    # shift a later span onto the wrong offsets.
    edits = {
        exp_bullets[0].id: "Rebuilt the scheduler for 5M+ tasks/day.",
        exp_bullets[3].id: "Cut nightly batch runtime by 80% via an index on user_id.",
        [b for b in projects.blocks if b.kind == "bullet"][0].id: (
            "Shipped a JD-aware tailoring pipeline for LaTeX resumes."
        ),
        skills.blocks[0].id: "Python, FastAPI, PostgreSQL, Docker, AWS, Terraform",
    }
    # Replacements are deliberately shorter AND longer than the originals so
    # every subsequent span would be off if ordering were wrong.
    edits[exp_bullets[0].id] = (
        "Rebuilt the scheduler to sustain 5M+ tasks/day across 3 regions "
        "with zero-downtime rollouts and a 40% cost reduction."
    )

    out = reassemble(resume, edits)

    blocks = {b.id: b for b in all_blocks(resume)}
    replacements = [
        (blocks[bid].latex_span[0], blocks[bid].latex_span[1], escape_latex_strict(text))
        for bid, text in edits.items()
    ]
    assert_untouched(fixture_tex, out, replacements)

    # Escaping happened on the way in.
    assert "by 80\\% via an index on user\\_id" in out
    # Structural LaTeX around the edits is untouched.
    assert out.count("\\begin{itemize}[leftmargin=*]") == 2
    assert out.startswith("\\documentclass[11pt,letterpaper]{article}")
    assert out.endswith("\\end{document}\n")


def test_reassemble_rejects_unknown_block_id(resume: ResumeJSON) -> None:
    with pytest.raises(KeyError):
        reassemble(resume, {"Nope[0].blocks[0]": "hello"})


class TestEscapeLatex:
    def test_escapes_bare_specials_in_plain_text(self) -> None:
        assert escape_latex("R&D spend up 40% (see #3)") == (
            "R\\&D spend up 40\\% (see \\#3)"
        )
        assert escape_latex("a ~ b") == "a \\textasciitilde{} b"
        assert escape_latex("100% of user_id rows") == "100\\% of user\\_id rows"

    def test_preserves_existing_escapes_and_commands(self) -> None:
        assert escape_latex("Led billing \\& reporting") == "Led billing \\& reporting"
        assert escape_latex("\\textbf{Bold} text") == "\\textbf{Bold} text"

    def test_stray_backslash_is_escaped(self) -> None:
        assert escape_latex("path C:\\ here") == "path C:\\textbackslash{} here"

    def test_unbalanced_braces_are_escaped(self) -> None:
        assert escape_latex("a } b") == "a \\} b"

    def test_round_trips_every_fixture_block(
        self, resume: ResumeJSON, fixture_tex: str
    ) -> None:
        """The strongest correctness check for `escape_latex`.

        A block's `text` *is* a slice of the original `.tex` source, so
        feeding it back through `escape_latex` must reproduce that source
        byte-for-byte -- i.e. escaping is idempotent on real LaTeX and only
        touches genuinely bare special characters. The fixture deliberately
        exercises `\\%`, `\\&`, `\\_`, `$O(n^2)$` math mode with a
        superscript, the `\\log` control word, and `\\textbf{...}` braces.
        """
        blocks = all_blocks(resume)
        assert len(blocks) == 10, "fixture changed; update this test's coverage claim"
        for block in blocks:
            start, end = block.latex_span
            assert escape_latex(block.text) == fixture_tex[start:end], (
                f"block {block.id} did not round-trip"
            )

    def test_escaping_is_idempotent(self) -> None:
        for sample in [
            "R&D up 40% (see #3)",
            "Led billing \\& reporting",
            "$O(n^2)$ to $O(n \\log n)$ on user\\_id",
            "a } b ~ c",
        ]:
            once = escape_latex(sample)
            assert escape_latex(once) == once, sample

    def test_reassembling_every_block_with_its_own_text_is_the_identity(
        self, resume: ResumeJSON, fixture_tex: str
    ) -> None:
        """The whole-document form of the round-trip property."""
        edits = {b.id: b.text for b in all_blocks(resume)}
        assert reassemble(resume, edits) == fixture_tex


class TestEscapeLatexStrict:
    """`escape_latex_strict` is the path for genuinely edited (non-LaTeX)
    text: unconditional, per-character escaping with no "already balanced"
    leniency. These guard the bug the lenient `escape_latex` has when
    misapplied to freshly written prose.
    """

    def test_two_literal_dollar_figures_are_both_escaped(self) -> None:
        # The exact regression case: an even number of bare `$` in new LLM
        # text must NOT be treated as balanced math-mode delimiters, or the
        # currency symbols silently vanish from the compiled PDF.
        assert escape_latex_strict("Grew ARR from $1M to $5M in 18 months.") == (
            "Grew ARR from \\$1M to \\$5M in 18 months."
        )

    def test_literal_braces_are_escaped(self) -> None:
        assert escape_latex_strict("Built {internal} tooling") == (
            "Built \\{internal\\} tooling"
        )

    def test_backslash_letter_sequence_is_escaped_not_treated_as_control_word(
        self,
    ) -> None:
        # A Windows-style path: `\U` must not be read as the start of a
        # control word -- every bare backslash is escaped, unconditionally.
        assert escape_latex_strict("C:\\Users\\dev") == (
            "C:\\textbackslash{}Users\\textbackslash{}dev"
        )

    def test_is_unconditional_even_when_globally_balanced(self) -> None:
        # Unlike `escape_latex`, balance never grants leniency: every bare
        # special character is escaped regardless of what else is in the
        # string.
        assert escape_latex_strict("$O(n^2)$ and #tags & 100%") == (
            "\\$O(n\\textasciicircum{}2)\\$ and \\#tags \\& 100\\%"
        )


class TestReassembleProvenance:
    """`reassemble` decides which escaper to use by comparing the incoming
    text to `block.text` directly, not by inferring provenance from a
    heuristic on the text's shape.
    """

    def test_unedited_block_text_round_trips_byte_for_byte(
        self, resume: ResumeJSON, fixture_tex: str
    ) -> None:
        block = all_blocks(resume)[0]
        start, end = block.latex_span
        out = reassemble(resume, {block.id: block.text})
        assert out == fixture_tex
        assert out[start:end] == fixture_tex[start:end]

    def test_edited_dollar_figures_are_escaped_in_the_document(
        self, resume: ResumeJSON
    ) -> None:
        experience = next(s for s in resume.sections if s.name == "Experience")
        target = [b for b in experience.blocks if b.kind == "bullet"][0]
        new_text = "Grew ARR from $1M to $5M in 18 months."

        out = reassemble(resume, {target.id: new_text})

        assert "Grew ARR from \\$1M to \\$5M in 18 months." in out
        assert "Grew ARR from $1M to $5M in 18 months." not in out

    def test_re_escaping_latex_shaped_edit_is_a_documented_misuse(
        self, resume: ResumeJSON
    ) -> None:
        """Documents the contract boundary the module docstring warns about.

        `reassemble`'s `new_text` contract requires plain text for anything
        that is not byte-identical to `block.text`. This test simulates the
        misuse case a naive future caller (e.g. Task 15's LLM block editor)
        could hit: it takes a block whose *original* `.text` is a real LaTeX
        span containing `\\%`, makes a trivial one-word edit while leaving
        the LaTeX markup intact, and passes that LaTeX-shaped string back as
        `new_text`. Because it isn't byte-identical to `block.text`, it goes
        down the strict-escape path and gets double-escaped -- `\\%` becomes
        `\\textbackslash{}\\%` instead of staying `\\%`. This is the corrupted
        output the docstring warns about; it is asserted here (not fixed)
        to document the boundary for future implementers, per Task 8's
        review: the fix is a documented contract, not new escaping logic.
        """
        experience = next(s for s in resume.sections if s.name == "Experience")
        target = next(
            b for b in experience.blocks if b.kind == "bullet" and "40\\%" in b.text
        )
        assert "40\\%" in target.text  # sanity: original is LaTeX-shaped

        # A "lightly edited" LaTeX-shaped string: same markup, one word
        # changed ("Reduced" -> "Lowered"), exactly what an LLM asked to
        # tweak `block.text` in place might hand back.
        naive_edit = target.text.replace("Reduced", "Lowered", 1)
        assert naive_edit != target.text  # it is treated as a genuine edit

        out = reassemble(resume, {target.id: naive_edit})

        # Misuse case, documented not fixed: the surviving `\%` gets escaped
        # a second time, corrupting the compiled output.
        assert "\\textbackslash{}\\%" in out
        assert "40\\%" not in out
