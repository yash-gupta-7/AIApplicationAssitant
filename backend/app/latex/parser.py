"""Recursive-descent parser building a faithful LaTeX node tree.

The tree is deliberately generic: commands, their braced arguments, brace
groups, and runs of text/comments/newlines. It knows nothing about resumes --
no notion of "Experience", "Projects" or which commands are bullets. That
classification belongs to a later stage that consumes this tree.

Every node carries ``span = (start, end)`` such that ``source[start:end]`` is
exactly the source text the node represents. Sibling spans are contiguous and
non-overlapping, and the root's span covers the entire document, so a
reassembler can replace one node's slice and splice the rest through
untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.latex.tokenizer import Token, tokenize

__all__ = ["LatexNode", "parse", "parse_tex", "iter_nodes"]


@dataclass
class LatexNode:
    """A node in the LaTeX parse tree.

    Exactly one of the following shapes applies:

    * **command node** -- ``command`` is the control-sequence name (no
      backslash); ``args`` holds the braced groups that immediately followed
      it; ``text`` is None and ``children`` is empty.
    * **group node** -- a ``{...}`` group: ``command`` and ``text`` are None,
      ``children`` holds the contents, and ``span`` includes both braces.
    * **text node** -- a run of plain text, a comment, or a newline;
      ``text`` holds the exact source text and equals ``source[start:end]``.
    * **root node** -- returned by :func:`parse`; ``command`` and ``text`` are
      None, ``children`` is the whole document, ``span`` is ``(0, len(src))``.

    Attributes:
        command: Control-sequence name without the backslash, or None.
        args: Braced argument groups of a command node (group nodes).
        text: Verbatim source text for a text/comment/newline node, else None.
        children: Contents of a group or root node.
        span: ``(start_offset, end_offset)`` into the original source.
    """

    command: str | None = None
    args: list["LatexNode"] = field(default_factory=list)
    text: str | None = None
    children: list["LatexNode"] = field(default_factory=list)
    span: tuple[int, int] = (0, 0)


def parse(tokens: list[Token]) -> LatexNode:
    """Build a :class:`LatexNode` tree from a token stream."""
    end = (tokens[-1].offset + len(tokens[-1].value)) if tokens else 0
    start = tokens[0].offset if tokens else 0
    children, index = _parse_nodes(tokens, 0, stop_on_close=False)
    assert index == len(tokens)
    return LatexNode(children=children, span=(start, end))


def parse_tex(tex: str) -> LatexNode:
    """Convenience: tokenize and parse a source string in one step."""
    return parse(tokenize(tex))


def iter_nodes(node: LatexNode):
    """Yield ``node`` and all of its descendants (args before children)."""
    yield node
    for child in node.args:
        yield from iter_nodes(child)
    for child in node.children:
        yield from iter_nodes(child)


def _parse_nodes(
    tokens: list[Token], index: int, *, stop_on_close: bool
) -> tuple[list[LatexNode], int]:
    """Parse nodes until the token stream ends or a ``}`` closes the group.

    Returns the nodes plus the index of the terminating token (the ``}``
    itself when ``stop_on_close`` is set and one was found, otherwise
    ``len(tokens)``).
    """
    nodes: list[LatexNode] = []

    while index < len(tokens):
        token = tokens[index]

        if token.type == "brace_close":
            if stop_on_close:
                return nodes, index
            # Unbalanced closing brace at this level. Not valid LaTeX, but the
            # round-trip invariant outranks validity: keep it as literal text.
            nodes.append(_text_node(token))
            index += 1
            continue

        if token.type == "brace_open":
            node, index = _parse_group(tokens, index)
            nodes.append(node)
            continue

        if token.type == "command":
            node, index = _parse_command(tokens, index)
            nodes.append(node)
            continue

        # text, comment, newline
        nodes.append(_text_node(token))
        index += 1

    return nodes, index


def _parse_group(tokens: list[Token], index: int) -> tuple[LatexNode, int]:
    """Parse ``{ ... }`` starting at the ``{`` token at ``index``."""
    open_token = tokens[index]
    start = open_token.offset
    children, index = _parse_nodes(tokens, index + 1, stop_on_close=True)

    if index < len(tokens):  # landed on the matching '}'
        close_token = tokens[index]
        end = close_token.offset + len(close_token.value)
        index += 1
    else:  # unterminated group: run to end of input
        end = children[-1].span[1] if children else start + len(open_token.value)

    return LatexNode(children=children, span=(start, end)), index


_FIXED_SINGLE_ARG_COMMANDS = frozenset({"begin", "end"})
"""Commands whose argument count is fixed by LaTeX itself rather than by
whatever macro the resume author wrote. ``\\begin``/``\\end`` always take
exactly one mandatory argument (the environment name); the environment body
that follows -- typically starting with its own ``{...}`` group, e.g.
``\\begin{center}\n  {\\LARGE ...}`` -- must never be mistaken for a second
argument just because it happens to be separated from the command only by
whitespace. Ordinary macros have no such universal fixed arity, so this
carve-out is intentionally narrow.
"""


def _parse_command(tokens: list[Token], index: int) -> tuple[LatexNode, int]:
    """Parse a command and any brace groups attached to it.

    A brace group is taken as an argument if it follows the command
    immediately, or after only whitespace-only tokens (spaces, newlines --
    the multi-line ``\\resumeSubheading\n  {A}{B}`` style common in resume
    templates). Anything else in between -- actual text, a comment, an
    optional ``[..]`` argument -- ends the argument list, so a command can
    never swallow unrelated source. Skipped whitespace tokens are absorbed
    into the command node's own span rather than left as orphaned
    top-level siblings, so sibling spans stay contiguous.

    ``\\begin``/``\\end`` are one exception: they only ever accept their
    single immediately-adjacent argument (see ``_FIXED_SINGLE_ARG_COMMANDS``),
    never a further whitespace-separated group, since what follows is the
    environment body, not another argument.

    Control symbols (``\\&``, ``\\%``, ``\\_``, ``\\$``, ...) are another:
    they are escaped literal characters, not macros, and never take
    arguments at all in real LaTeX. Without this carve-out, a control
    symbol followed by unrelated whitespace and then some brace group
    elsewhere in the document (e.g. ``\\& {inner}``) would wrongly swallow
    that group as an "argument". Whitespace-gap matching is therefore
    restricted to control *words* -- alphabetic command names, optionally
    starred (``\\section*``) -- which is what resume macros like
    ``\\resumeSubheading`` actually are.
    """
    token = tokens[index]
    start = token.offset
    end = start + len(token.value)
    index += 1
    is_control_word = bool(token.name) and token.name[0].isalpha()
    allow_whitespace_gap = (
        is_control_word and token.name not in _FIXED_SINGLE_ARG_COMMANDS
    )

    args: list[LatexNode] = []
    while True:
        lookahead = index
        if allow_whitespace_gap:
            while lookahead < len(tokens) and _is_whitespace_only(tokens[lookahead]):
                lookahead += 1
        if lookahead >= len(tokens) or tokens[lookahead].type != "brace_open":
            break
        index = lookahead
        arg, index = _parse_group(tokens, index)
        args.append(arg)
        end = arg.span[1]

    return LatexNode(command=token.name, args=args, span=(start, end)), index


def _is_whitespace_only(token: Token) -> bool:
    """True for newline tokens and text tokens containing only whitespace.

    Comment tokens and text tokens with real content (including a bare
    ``[`` that starts an optional argument) are never whitespace-only, so
    they correctly stop the lookahead in :func:`_parse_command`.
    """
    if token.type == "newline":
        return True
    if token.type == "text":
        return token.value.strip() == ""
    return False


def _text_node(token: Token) -> LatexNode:
    return LatexNode(
        text=token.value,
        span=(token.offset, token.offset + len(token.value)),
    )
