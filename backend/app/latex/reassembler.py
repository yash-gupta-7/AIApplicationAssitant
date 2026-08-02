"""Surgically patch edited text blocks back into the original LaTeX source.

The project's central rule is that we *never* regenerate a resume from the
structured model -- we only overwrite the byte ranges that
``TextBlock.latex_span`` names. Everything outside those ranges (preamble,
`\\newcommand` definitions, environments, spacing, comments, the author's
own macros) is copied through untouched, so a tailored resume compiles and
looks exactly like the original apart from the words that changed.

Escaping note
-------------
``TextBlock.text`` is a *raw slice* of ``raw_tex`` (see
``app.latex.json_model``), so a block's text is LaTeX, not plain prose:
the fixture's bullet is stored as ``"Reduced API p95 latency by 40\\%..."``
with the backslash intact. Edits therefore also come back as LaTeX-shaped
text, and a naive "escape every special character" pass would double-escape
them (``\\%`` -> ``\\textbackslash{}\\%``) and corrupt the document.

:func:`escape_latex` is consequently *conservative*: it preserves syntax
that is already valid LaTeX (escape sequences, control words, balanced
braces, balanced math mode) and escapes only characters that are bare --
i.e. that would break compilation or silently change meaning. This makes it
idempotent on real LaTeX, which is what lets an unedited block round-trip
to its original source byte-for-byte.

Provenance, not heuristics
--------------------------
The leniency above is only safe when the text actually *is* the original
LaTeX span. Applying it to freshly written prose -- e.g. an LLM's edited
bullet text -- is unsound: a "balanced ``$`` count" or "balanced braces"
check is a property of the *whole string*, not of any single character, so
one stray ``$`` or brace elsewhere in the text flips how every other
``$``/``{``/``}`` in that same string is interpreted. Concretely,
``"Grew ARR from $1M to $5M in 18 months."`` has an even number of ``$``
and would, under the lenient rules, be treated as balanced math-mode
delimiters and passed through verbatim -- silently dropping both currency
symbols from the compiled PDF.

:func:`reassemble` therefore never applies the lenient path to genuinely
edited text. It compares the incoming text to ``block.text`` directly:

* If they're equal, the span is unedited -- the original LaTeX source for
  that span is already correct, so it's spliced back in as-is (no escaping
  call at all).
* If they differ, it's a real edit (LLM or caller), and it goes through
  :func:`escape_latex_strict`, which escapes every bare ``$ { } & % # _ ~
  ^ \\`` unconditionally, with no "already looks balanced/valid" leniency.

This removes the ambiguity entirely: unedited blocks never go through the
lenient escaper, and edited blocks are always strictly escaped.
"""

from __future__ import annotations

from app.latex.json_model import ResumeJSON, TextBlock

__all__ = ["reassemble", "escape_latex", "escape_latex_strict"]

# Characters that `\x` escapes to a literal glyph in LaTeX.
_ESCAPABLE = frozenset("&%$#_{}")

# Bare characters with no context-sensitive meaning worth preserving inside
# a resume text block: `%` starts a comment, `#` is a macro parameter, `&`
# is an alignment tab. All three are, in prose, meant literally.
_ALWAYS_ESCAPE = {"&": "\\&", "%": "\\%", "#": "\\#"}

# Bare characters with no `\x` form; they need a command instead.
_COMMAND_FORM = {
    "~": "\\textasciitilde{}",
    "^": "\\textasciicircum{}",
    "\\": "\\textbackslash{}",
}


def _is_balanced(text: str, opener: str, closer: str) -> bool:
    """Whether unescaped `opener`/`closer` pairs nest correctly in `text`."""
    depth = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2  # skip the escaped character, whatever it is
            continue
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def escape_latex(text: str) -> str:
    """Make `text` safe to splice into a `.tex` document.

    Escapes bare special characters while leaving valid LaTeX alone:

    * ``\\&``, ``\\%``, ``\\_`` ... (an escape sequence) pass through.
    * ``\\log``, ``\\textbf`` ... (a control word) passes through, as does
      the ``\\\\`` line break.
    * ``{`` / ``}`` pass through when the string's braces balance, so
      ``\\textbf{Bold}`` survives; otherwise a stray brace is escaped.
    * ``$`` and, inside math mode, ``^`` and ``_`` pass through when the
      string's ``$`` delimiters balance, so ``$O(n^2)$`` survives;
      otherwise a stray ``$`` is escaped.
    * Everything else bare (``& % # ~ ^ _`` and a lone ``\\``) is escaped.

    Because valid LaTeX is preserved verbatim, the function is idempotent:
    ``escape_latex(escape_latex(s)) == escape_latex(s)``, and
    ``escape_latex(block.text) == raw_tex[slice(*block.latex_span)]`` for
    any unedited block.
    """
    braces_ok = _is_balanced(text, "{", "}")
    # `$...$` toggles rather than nests, so "balanced" just means an even
    # count of unescaped delimiters.
    math_ok = sum(1 for i, c in enumerate(text) if c == "$" and not _escaped_at(text, i)) % 2 == 0

    out: list[str] = []
    in_math = False
    i = 0
    while i < len(text):
        char = text[i]

        if char == "\\":
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if nxt in _ESCAPABLE or nxt == "\\":
                out.append(text[i : i + 2])  # `\%`, `\_`, `\\` ...
                i += 2
                continue
            if nxt.isalpha():
                j = i + 1
                while j < len(text) and text[j].isalpha():
                    j += 1
                out.append(text[i:j])  # `\log`, `\textbf` ...
                i = j
                continue
            out.append(_COMMAND_FORM["\\"])  # lone backslash
            i += 1
            continue

        if char == "$":
            if math_ok:
                out.append(char)
                in_math = not in_math
            else:
                out.append("\\$")
        elif char in "{}":
            out.append(char if braces_ok else "\\" + char)
        elif char in "^_":
            # Sub/superscripts are meaningful in math mode only.
            out.append(char if in_math else _COMMAND_FORM.get(char, "\\" + char))
        elif char in _ALWAYS_ESCAPE:
            out.append(_ALWAYS_ESCAPE[char])
        elif char == "~":
            out.append(_COMMAND_FORM["~"])
        else:
            out.append(char)
        i += 1

    return "".join(out)


def escape_latex_strict(text: str) -> str:
    """Make freshly written prose safe to splice into a `.tex` document.

    Unlike :func:`escape_latex`, this has no leniency: every bare special
    character is escaped unconditionally, character by character, with no
    string-wide "is this already balanced/valid LaTeX" heuristic. This is
    the correct function for text that is *not* itself a LaTeX source slice
    -- e.g. an LLM's edited bullet text -- because a global "looks
    balanced" check on such text is unsound: one stray ``$`` or brace
    elsewhere in the string would otherwise flip how every other
    ``$``/``{``/``}`` in that same string is treated (see module
    docstring). Every ``$ { } & % # _ ~ ^ \\`` is escaped, always,
    regardless of context -- so two literal dollar figures in the same
    bullet (``"Grew ARR from $1M to $5M..."``) both become ``\\$``, and a
    stray backslash before letters (e.g. a Windows path) is escaped to
    ``\\textbackslash{}`` rather than treated as a control word.
    """
    out: list[str] = []
    for char in text:
        if char in _COMMAND_FORM:
            out.append(_COMMAND_FORM[char])
        elif char in _ALWAYS_ESCAPE:
            out.append(_ALWAYS_ESCAPE[char])
        elif char in "$_{}":
            out.append("\\" + char)
        else:
            out.append(char)
    return "".join(out)


def _escaped_at(text: str, index: int) -> bool:
    """Whether `text[index]` is preceded by an odd run of backslashes."""
    backslashes = 0
    j = index - 1
    while j >= 0 and text[j] == "\\":
        backslashes += 1
        j -= 1
    return backslashes % 2 == 1


def _index_blocks(resume_json: ResumeJSON) -> dict[str, TextBlock]:
    return {b.id: b for section in resume_json.sections for b in section.blocks}


def reassemble(resume_json: ResumeJSON, edits: dict[str, str]) -> str:
    """Return `resume_json.raw_tex` with each edited block's span replaced.

    `edits` maps ``TextBlock.id`` to the block's new text. For each named
    block:

    * If the new text is identical to ``block.text``, the span is
      unedited -- the original LaTeX bytes are copied through as-is, with
      no call to either escaper (its LaTeX source was already correct).
    * Otherwise it's a genuine edit, and the new text is escaped with
      :func:`escape_latex_strict` (unconditional, per-character escaping,
      no "already balanced" leniency) before being spliced in.

    Every other byte of the document is copied through unchanged. With no
    edits this is the identity function.

    Replacements are applied in descending start-offset order, so patching
    a later span never shifts the offsets of the earlier spans still
    waiting to be processed.

    Raises:
        KeyError: an edit names a block id that is not in the model.
        ValueError: two edited blocks have overlapping spans (which would
            make the result depend on application order).
    """
    blocks = _index_blocks(resume_json)

    unknown = sorted(set(edits) - set(blocks))
    if unknown:
        raise KeyError(f"unknown block id(s): {', '.join(unknown)}")

    targets = sorted(
        (blocks[block_id].latex_span, new_text, blocks[block_id].text)
        for block_id, new_text in edits.items()
    )
    for ((_, prev_end), _, _), ((next_start, _), _, _) in zip(targets, targets[1:]):
        if next_start < prev_end:
            raise ValueError("edited blocks have overlapping latex_spans")

    out = resume_json.raw_tex
    for (start, end), new_text, original_text in reversed(targets):
        if new_text == original_text:
            replacement = out[start:end]  # unedited: re-emit the original LaTeX as-is
        else:
            replacement = escape_latex_strict(new_text)
        out = out[:start] + replacement + out[end:]
    return out
