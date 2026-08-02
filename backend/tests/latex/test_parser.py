"""Tests for the LaTeX tokenizer and parser.

The single most important property here is the round-trip invariant: the
tokenizer must account for every character of the input, and every parsed
node must carry a span that indexes back into the original source exactly.
Later stages (JSON conversion, surgical block editing, reassembly) rely on
this to edit individual text blocks without regenerating the document.
"""

import random
from pathlib import Path

import pytest

from app.latex.parser import parse
from app.latex.tokenizer import tokenize

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_resume.tex"

EXPECTED_FIRST_EXPERIENCE_BULLET = (
    "Led migration of the billing \\& reporting pipeline to event-driven ingestion."
)


@pytest.fixture(scope="module")
def fixture_tex() -> str:
    return FIXTURE_PATH.read_text(encoding="utf-8")


def _iter_nodes(node):
    yield node
    for child in node.args:
        yield from _iter_nodes(child)
    for child in node.children:
        yield from _iter_nodes(child)


def _raw(source: str, node) -> str:
    """The exact source slice a node covers."""
    return source[node.span[0] : node.span[1]]


def _group_body(source: str, node) -> str:
    """The source inside a brace group, braces excluded."""
    assert source[node.span[0]] == "{" and source[node.span[1] - 1] == "}"
    return source[node.span[0] + 1 : node.span[1] - 1]


def test_tokenize_preserves_all_characters(fixture_tex: str) -> None:
    tokens = tokenize(fixture_tex)

    assert "".join(token.value for token in tokens) == fixture_tex

    # Offsets must be contiguous and index back into the source exactly.
    cursor = 0
    for token in tokens:
        assert token.offset == cursor
        assert fixture_tex[token.offset : token.offset + len(token.value)] == token.value
        cursor += len(token.value)
    assert cursor == len(fixture_tex)


def test_parse_extracts_experience_bullets(fixture_tex: str) -> None:
    tree = parse(tokenize(fixture_tex))

    # Call sites carry an argument; the \newcommand definition in the preamble
    # mentions \resumeItem with none, so it is correctly excluded.
    resume_items = [
        n for n in _iter_nodes(tree) if n.command == "resumeItem" and n.args
    ]
    assert len(resume_items) == 3

    # The Experience section's bullets come first in document order.
    experience_bullets = [
        n for n in resume_items if n.span[0] < fixture_tex.index("\\section*{Projects}")
    ]
    assert len(experience_bullets) == 2

    bullet0 = experience_bullets[0]
    assert len(bullet0.args) == 1
    assert _group_body(fixture_tex, bullet0.args[0]) == EXPECTED_FIRST_EXPERIENCE_BULLET

    # The span must reproduce the exact source slice for the whole command.
    start, end = bullet0.span
    assert fixture_tex[start:end] == (
        "\\resumeItem{" + EXPECTED_FIRST_EXPERIENCE_BULLET + "}"
    )

    # And the argument's own span covers exactly the braced group.
    arg_start, arg_end = bullet0.args[0].span
    assert fixture_tex[arg_start:arg_end] == (
        "{" + EXPECTED_FIRST_EXPERIENCE_BULLET + "}"
    )


def test_parse_attaches_args_across_whitespace_multiline_command() -> None:
    """Jake's-Resume-style templates put whitespace/newlines between a
    command and its brace-group arguments, e.g.:

        \\resumeSubheading
          {Acme}{2022}
          {Engineer}{NY}

    The parser must still attach all four groups as args of the command,
    not leave them as orphaned top-level siblings."""
    source = (
        "\\resumeSubheading\n"
        "  {Acme}{2022}\n"
        "  {Engineer}{NY}\n"
    )
    tree = parse(tokenize(source))

    commands = [n for n in _iter_nodes(tree) if n.command == "resumeSubheading"]
    assert len(commands) == 1
    node = commands[0]

    assert len(node.args) == 4
    assert [_group_body(source, a) for a in node.args] == [
        "Acme", "2022", "Engineer", "NY",
    ]

    # The command node's own span still round-trips exactly, and it should
    # be the sole top-level child (no orphaned brace groups as siblings).
    assert _raw(source, node) == source.rstrip("\n")
    assert len(tree.children) == 2  # the command node, then the trailing newline
    assert tree.children[0] is node

    _assert_spans_tile(source, tree)


def test_parse_spans_round_trip_for_every_node(fixture_tex: str) -> None:
    """Every node's span must slice the source into something the node
    itself reproduces -- this is what the reassembler depends on."""
    tree = parse(tokenize(fixture_tex))

    assert tree.span == (0, len(fixture_tex))

    for node in _iter_nodes(tree):
        start, end = node.span
        assert 0 <= start <= end <= len(fixture_tex)
        if node.text is not None:
            assert fixture_tex[start:end] == node.text

    # Concatenating the top-level children's source slices reconstructs the file.
    assert "".join(fixture_tex[c.span[0] : c.span[1]] for c in tree.children) == fixture_tex


def test_tokenize_handles_special_chars() -> None:
    source = (
        "50\\% of \\$5 \\& more\\_stuff % trailing comment\n"
        "$a^2 + b_{i}$ and \\[ x \\] plus {{nested {braces}}}\n"
        "\\textbf{Bold \\& {inner{deep}}}\n"
    )

    tokens = tokenize(source)
    assert "".join(t.value for t in tokens) == source

    values = [t.value for t in tokens]
    # Escaped specials are single command tokens, not brace/comment/math starts.
    for escaped in ("\\%", "\\&", "\\_", "\\$"):
        assert escaped in values
    escaped_percent = next(t for t in tokens if t.value == "\\%")
    assert escaped_percent.type == "command"

    # A real comment swallows the rest of the line but NOT the newline.
    comments = [t for t in tokens if t.type == "comment"]
    assert len(comments) == 1
    assert comments[0].value == "% trailing comment"
    assert source[comments[0].offset :].startswith("% trailing comment\n")

    # Math mode delimiters are preserved verbatim as text.
    assert source.count("$") == "".join(values).count("$")

    tree = parse(tokens)
    assert "".join(source[c.span[0] : c.span[1]] for c in tree.children) == source

    # Nested braces nest in the tree and every group's span is exact.
    groups = [n for n in _iter_nodes(tree) if n.command is None and n.text is None and n is not tree]
    assert groups, "expected brace groups in the parse tree"
    for group in groups:
        start, end = group.span
        assert source[start] == "{"
        assert source[end - 1] == "}"

    bold = next(n for n in _iter_nodes(tree) if n.command == "textbf")
    assert _raw(source, bold) == "\\textbf{Bold \\& {inner{deep}}}"
    assert _group_body(source, bold.args[0]) == "Bold \\& {inner{deep}}"
    # The nested group inside the argument is itself a child node.
    inner = [c for c in bold.args[0].children if c.text is None and c.command is None]
    assert len(inner) == 1
    assert _raw(source, inner[0]) == "{inner{deep}}"
    assert _raw(source, inner[0].children[-1]) == "{deep}"


def _assert_spans_tile(source: str, node) -> None:
    """A node's own slice must be exactly its parts, in order, with no gaps.

    Exception: a command node's args may have whitespace-only gaps between
    them (the command's own span absorbs skipped whitespace/newlines rather
    than emitting a node for it -- see the multi-line
    ``\\resumeSubheading`` attachment in parser.py). Any gap must still be
    pure whitespace, and parts must never go backwards/overlap, so real
    content loss or a regression back to strict adjacency both still fail
    loudly.
    """
    parts = node.args + node.children
    if not parts:
        return
    is_command = node.command is not None
    cursor = node.span[0]
    if is_command:
        # Command nodes start with the control sequence itself, then args.
        assert source[cursor] == "\\"
        cursor = parts[0].span[0]
    elif source[cursor : cursor + 1] == "{" and source[node.span[1] - 1] == "}":
        cursor += 1  # group node: skip the opening brace
    for part in parts:
        if is_command:
            assert part.span[0] >= cursor, (source[node.span[0] : node.span[1]], part)
            gap = source[cursor : part.span[0]]
            assert gap.strip() == "", (source[node.span[0] : node.span[1]], part, gap)
        else:
            assert part.span[0] == cursor, (source[node.span[0] : node.span[1]], part)
        cursor = part.span[1]
        _assert_spans_tile(source, part)
    trailing = source[cursor : node.span[1]]
    assert trailing in ("", "}"), trailing


@pytest.mark.parametrize(
    "source",
    [
        "\\section*{A}\ntext\n",
        "% only a comment",
        "$x$ \\& {a{b}c} \\_ 100\\%\n",
        "\\begin{itemize}[leftmargin=*]\n  \\item one\n\\end{itemize}\n",
        "\\newcommand{\\x}[1]{{\\small{#1}}}\n",
        "no commands at all, just prose.",
        "trailing backslash \\",
        "\r\n mixed \r line \n endings \r\n",
    ],
)
def test_spans_tile_source_exactly(source: str) -> None:
    tree = parse(tokenize(source))
    assert "".join(t.value for t in tokenize(source)) == source
    assert "".join(source[c.span[0] : c.span[1]] for c in tree.children) == source
    _assert_spans_tile(source, tree)


def test_fixture_spans_tile_exactly(fixture_tex: str) -> None:
    _assert_spans_tile(fixture_tex, parse(tokenize(fixture_tex)))


def test_round_trip_holds_on_random_latex_soup() -> None:
    """Seeded fuzz over adversarial fragments -- unbalanced braces, stray
    percent signs, escaped specials, mixed line endings."""
    alphabet = [
        "\\\\", "{", "}", "%", "\n", "\r\n", "\r", "$", "a b", "\\%",
        "\\section*", "\\&", "[1]", "\\_", "#1", "\\textbf", " ", "\\",
    ]
    rng = random.Random(20260802)
    for _ in range(2000):
        source = "".join(
            rng.choice(alphabet) for _ in range(rng.randint(0, 25))
        )
        tokens = tokenize(source)
        assert "".join(t.value for t in tokens) == source, repr(source)
        tree = parse(tokens)
        assert (
            "".join(source[c.span[0] : c.span[1]] for c in tree.children) == source
        ), repr(source)
        for node in _iter_nodes(tree):
            assert 0 <= node.span[0] <= node.span[1] <= len(source)
            if node.text is not None:
                assert source[node.span[0] : node.span[1]] == node.text


def test_tokenize_handles_unbalanced_and_empty_input() -> None:
    for source in ("", "{", "}", "\\", "%", "\\{escaped brace\\}", "a{b"):
        tokens = tokenize(source)
        assert "".join(t.value for t in tokens) == source
        tree = parse(tokens)
        assert "".join(source[c.span[0] : c.span[1]] for c in tree.children) == source
