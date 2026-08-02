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


def _parse_command(tokens: list[Token], index: int) -> tuple[LatexNode, int]:
    """Parse a command and any brace groups directly attached to it."""
    token = tokens[index]
    start = token.offset
    end = start + len(token.value)
    index += 1

    args: list[LatexNode] = []
    # Only groups *immediately* adjacent are taken as arguments. Anything in
    # between -- whitespace, a newline, an optional [..] argument -- ends the
    # argument list, so a command can never swallow unrelated source and
    # spans stay contiguous with their siblings.
    while index < len(tokens) and tokens[index].type == "brace_open":
        arg, index = _parse_group(tokens, index)
        args.append(arg)
        end = arg.span[1]

    return LatexNode(command=token.name, args=args, span=(start, end)), index


def _text_node(token: Token) -> LatexNode:
    return LatexNode(
        text=token.value,
        span=(token.offset, token.offset + len(token.value)),
    )
