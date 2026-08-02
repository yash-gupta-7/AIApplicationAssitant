"""A lossless LaTeX tokenizer.

The one invariant this module must never break:

    "".join(t.value for t in tokenize(src)) == src

Every character of the input ends up in exactly one token's ``value``, in
order, untransformed. Nothing is normalized, stripped, collapsed or dropped --
not whitespace, not comments, not newlines. The whole resume-tailoring
architecture depends on being able to edit one text block and reassemble the
document byte-for-byte, so the tokenizer is deliberately dumb and faithful
rather than clever.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TokenType = Literal[
    "command",
    "text",
    "brace_open",
    "brace_close",
    "comment",
    "newline",
]

# Characters that terminate a plain-text run.
_SPECIALS = frozenset("\\{}%\n\r")

_ASCII_LETTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


@dataclass(frozen=True)
class Token:
    """A single lexical unit of a LaTeX source file.

    Attributes:
        type: One of "command", "text", "brace_open", "brace_close",
            "comment", "newline".
        value: The exact source text of this token. Concatenating the values
            of all tokens reproduces the input exactly.
        offset: Byte/character index of ``value[0]`` in the original source,
            i.e. ``src[offset:offset + len(value)] == value``.
        name: For "command" tokens, the control sequence name without the
            leading backslash (``"section*"`` for ``\\section*``, ``"&"`` for
            the escaped ``\\&``). ``None`` for every other token type.
    """

    type: TokenType
    value: str
    offset: int
    name: str | None = None


def tokenize(tex: str) -> list[Token]:
    """Scan ``tex`` left to right into a lossless list of tokens."""
    tokens: list[Token] = []
    i = 0
    n = len(tex)

    while i < n:
        ch = tex[i]

        if ch == "\\":
            start = i
            i += 1
            if i < n and tex[i] in _ASCII_LETTERS:
                # Multi-letter control word, plus an optional starred form
                # (\section*) which LaTeX treats as part of the command.
                while i < n and tex[i] in _ASCII_LETTERS:
                    i += 1
                if i < n and tex[i] == "*":
                    i += 1
                value = tex[start:i]
                tokens.append(
                    Token("command", value, start, name=value[1:])
                )
            elif i < n:
                # Control symbol: \%, \&, \_, \$, \#, \{, \}, \\, ...
                # Crucially this keeps escaped specials out of the brace,
                # comment and math machinery below.
                i += 1
                value = tex[start:i]
                tokens.append(
                    Token("command", value, start, name=value[1:])
                )
            else:
                # Trailing lone backslash: not valid LaTeX, but we still have
                # to account for the character.
                tokens.append(Token("command", "\\", start, name=""))
            continue

        if ch == "{":
            tokens.append(Token("brace_open", "{", i))
            i += 1
            continue

        if ch == "}":
            tokens.append(Token("brace_close", "}", i))
            i += 1
            continue

        if ch == "%":
            # A comment runs to (but does not include) the end of the line;
            # the line terminator is emitted as its own newline token so the
            # reconstruction stays exact regardless of line endings.
            start = i
            while i < n and tex[i] not in "\n\r":
                i += 1
            tokens.append(Token("comment", tex[start:i], start))
            continue

        if ch == "\r":
            if i + 1 < n and tex[i + 1] == "\n":
                tokens.append(Token("newline", "\r\n", i))
                i += 2
            else:
                tokens.append(Token("newline", "\r", i))
                i += 1
            continue

        if ch == "\n":
            tokens.append(Token("newline", "\n", i))
            i += 1
            continue

        # Plain text run. Math-mode delimiters ($, $$) and optional-argument
        # brackets ([...]) are ordinary text here: math content must survive
        # untouched, and giving it structure would only create ways to lose it.
        start = i
        while i < n and tex[i] not in _SPECIALS:
            i += 1
        tokens.append(Token("text", tex[start:i], start))

    return tokens
