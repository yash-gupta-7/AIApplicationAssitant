"""Convert a generic :class:`~app.latex.parser.LatexNode` tree into the
structured, editable ``ResumeJSON`` model.

This module knows what the parser deliberately does not: which commands
start a resume section (``\\section``), which commands wrap a bullet item
(``\\resumeItem``, plain ``\\item``), and which commands carry contact
information (``\\contact``, ``\\name``, ...). Those command names vary
across real-world LaTeX resume templates, so every allowlist here is a
plain, overridable list/dict rather than a hardcoded assumption about one
fixture.

Every ``TextBlock.latex_span`` is a direct slice of ``raw_tex`` -- never a
reconstruction -- so ``block.text == raw_tex[block.latex_span[0]:block.latex_span[1]]``
always holds, and the reassembler (Task 8) can splice a replacement back
into exactly that span.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from app.latex.parser import LatexNode

__all__ = [
    "TextBlock",
    "ResumeSection",
    "ResumeJSON",
    "to_resume_json",
    "DEFAULT_SECTION_COMMANDS",
    "DEFAULT_BULLET_COMMANDS",
    "DEFAULT_CONTACT_COMMANDS",
]


class TextBlock(BaseModel):
    id: str
    kind: Literal["summary", "bullet", "project_description", "heading", "other"]
    text: str
    latex_span: tuple[int, int]
    locked: bool = False


class ResumeSection(BaseModel):
    name: str
    blocks: list[TextBlock]


class ResumeJSON(BaseModel):
    contact: dict[str, str]
    sections: list[ResumeSection]
    raw_tex: str


# Commands that introduce a new resume section, e.g. `\section*{Experience}`.
# The trailing `*` LaTeX star-form is matched automatically -- callers only
# need to list the bare command name.
DEFAULT_SECTION_COMMANDS: tuple[str, ...] = ("section", "heading", "cvsection")

# Commands whose (first) brace argument -- or, for argument-less commands
# like plain `\item`, the trailing text up to the next newline/command --
# is a single bullet's content.
DEFAULT_BULLET_COMMANDS: tuple[str, ...] = ("resumeItem", "item", "cvitem")

# Commands that carry contact/header information, mapped to the ordered
# field names their brace arguments fill in. A call site is only honored
# when its argument count matches the expected field count, which is what
# distinguishes an actual call (`\contact{Jane}{...}{...}{...}`) from the
# command merely being *mentioned* with no arguments inside its own
# `\newcommand{\contact}[4]{...}` definition.
DEFAULT_CONTACT_COMMANDS: dict[str, tuple[str, ...]] = {
    "contact": ("name", "email", "phone", "links"),
    "name": ("name",),
    "email": ("email",),
    "phone": ("phone",),
    "homepage": ("website",),
    "linkedin": ("linkedin",),
    "github": ("github",),
    "address": ("address",),
}


def _norm(command: str) -> str:
    """Strip the LaTeX star-form suffix so `section*` matches `section`."""
    return command[:-1] if command.endswith("*") else command


def _group_inner(group: LatexNode) -> tuple[int, int]:
    """The span of a brace-group's contents, braces excluded."""
    start, end = group.span
    return (start + 1, end - 1)


def _trimmed_span(raw_tex: str, start: int, end: int) -> tuple[int, int]:
    """Shrink ``(start, end)`` inward past any leading/trailing whitespace."""
    while start < end and raw_tex[start].isspace():
        start += 1
    while end > start and raw_tex[end - 1].isspace():
        end -= 1
    return start, end


def _is_newline_text(node: LatexNode) -> bool:
    return node.text in ("\n", "\r", "\r\n")


def _is_structural(node: LatexNode) -> bool:
    """`\\begin`/`\\end` environment markers -- never resume content."""
    return node.command is not None and _norm(node.command) in ("begin", "end")


def _plain_item_span(
    siblings: list[LatexNode],
    index: int,
    section_cmds: frozenset[str],
    bullet_cmds: frozenset[str],
    raw_tex: str,
) -> tuple[int, int]:
    """Trailing-text span for an argument-less bullet command (plain `\\item`).

    Absorbs sibling text/comment/newline/other-command nodes until a
    newline or the next section/bullet command, then trims whitespace so
    the result is exactly the bullet's inner text with no leading space or
    trailing newline.
    """
    node = siblings[index]
    start = node.span[1]
    end = start
    j = index + 1
    while j < len(siblings):
        candidate = siblings[j]
        if _is_newline_text(candidate):
            break
        if candidate.command is not None:
            name = _norm(candidate.command)
            if name in section_cmds or name in bullet_cmds:
                break
        end = candidate.span[1]
        j += 1
    return _trimmed_span(raw_tex, start, end)


def to_resume_json(
    tree: LatexNode,
    raw_tex: str,
    *,
    section_commands: tuple[str, ...] = DEFAULT_SECTION_COMMANDS,
    bullet_commands: tuple[str, ...] = DEFAULT_BULLET_COMMANDS,
    contact_commands: dict[str, tuple[str, ...]] = DEFAULT_CONTACT_COMMANDS,
) -> ResumeJSON:
    """Walk the top level of ``tree`` and classify it into a ``ResumeJSON``.

    Section/bullet/contact commands in real resume templates always sit at
    the document's top level -- this parser never nests `\\begin{itemize}`
    contents inside an environment node, so top-level (``tree.children``)
    traversal is sufficient without recursing into arbitrary brace groups.

    Besides bullets, each section may also contribute one leading
    "heading"/"summary"/"other" block: the free text that appears before
    the first bullet (e.g. a `\\textbf{Title}, Company \\hfill Date` line),
    or -- for a section with no bullets at all (Skills, Education) -- all
    of its text. That capture always stops at the first structural
    `\\begin`/`\\end` marker or bullet command so it never swallows
    environment boilerplate into the block's text.
    """
    section_cmds = frozenset(section_commands)
    bullet_cmds = frozenset(bullet_commands)

    siblings = tree.children
    sections: list[ResumeSection] = []
    contact: dict[str, str] = {}
    name_counts: dict[str, int] = {}

    current_section: ResumeSection | None = None
    current_has_bullet = False
    heading_done = False
    pending_start: int | None = None
    pending_end: int | None = None

    def section_block_id(kind_index: int) -> str:
        assert current_section is not None
        section_idx = name_counts[current_section.name] - 1
        return f"{current_section.name}[{section_idx}].blocks[{kind_index}]"

    def flush_heading() -> None:
        nonlocal pending_start, pending_end, heading_done
        if current_section is None or pending_start is None:
            pending_start = pending_end = None
            return
        start, end = _trimmed_span(raw_tex, pending_start, pending_end)
        pending_start = pending_end = None
        heading_done = True
        if start >= end:
            return
        kind = "summary" if current_section.name == "Summary" else "heading"
        block = TextBlock(
            id=section_block_id(len(current_section.blocks)),
            kind=kind,
            text=raw_tex[start:end],
            latex_span=(start, end),
        )
        current_section.blocks.append(block)

    for i, node in enumerate(siblings):
        command_name = _norm(node.command) if node.command else None

        if command_name in contact_commands:
            fields = contact_commands[command_name]
            if len(node.args) == len(fields):
                for field_name, arg in zip(fields, node.args):
                    start, end = _trimmed_span(raw_tex, *_group_inner(arg))
                    contact[field_name] = raw_tex[start:end]
                continue

        if command_name in section_cmds and node.args:
            flush_heading()
            start, end = _trimmed_span(raw_tex, *_group_inner(node.args[0]))
            name = raw_tex[start:end]
            name_counts[name] = name_counts.get(name, 0) + 1
            current_section = ResumeSection(name=name, blocks=[])
            sections.append(current_section)
            current_has_bullet = False
            heading_done = False
            continue

        if command_name in bullet_cmds and current_section is not None:
            if not current_has_bullet:
                flush_heading()
                current_has_bullet = True
            if node.args:
                start, end = _trimmed_span(raw_tex, *_group_inner(node.args[0]))
            else:
                start, end = _plain_item_span(siblings, i, section_cmds, bullet_cmds, raw_tex)
            block = TextBlock(
                id=section_block_id(len(current_section.blocks)),
                kind="bullet",
                text=raw_tex[start:end],
                latex_span=(start, end),
            )
            current_section.blocks.append(block)
            continue

        if _is_structural(node):
            # `\begin{itemize}`/`\end{...}`: flush whatever heading text was
            # accumulating and never resume accumulating in this section
            # (avoids picking up trailing `[leftmargin=*]`-style text after
            # `\begin{...}` as though it were resume content).
            if not current_has_bullet:
                flush_heading()
            continue

        if _is_newline_text(node):
            continue

        if current_section is not None and not current_has_bullet and not heading_done:
            if pending_start is None:
                pending_start = node.span[0]
            pending_end = node.span[1]

    # Flush any trailing heading/summary/other content for the last section
    # (covers bullet-less sections like Skills/Education whose body runs to
    # the end of the document without a `\begin`/`\end` interruption).
    if current_section is not None and not current_has_bullet:
        flush_heading()

    return ResumeJSON(contact=contact, sections=sections, raw_tex=raw_tex)
