"""Structural and fabrication guardrails -- the last line of defense.

Two entry points:

* :func:`validate_edit` compares one ``TextBlock`` against the
  ``BlockEditResult`` an LLM produced for it and rejects the edit if the
  new text introduces any *claim* -- a proper noun, a number/metric, or a
  recognizable skill/technology term -- that cannot be traced back to the
  original block. This is an allowlist, not a blocklist: only material
  already present in the original may appear in the rewrite.
* :func:`validate_resume` compares the whole resume before/after and
  rejects removed sections, removed blocks, excessive length loss,
  mutated contact information, and any edit at all to
  Education/Certifications.

Escaping contract (important)
-----------------------------
Per Task 15, ``BlockEditResult.updated_text`` is *plain* text while
``TextBlock.text`` / ``BlockEditResult.original_text`` is LaTeX-shaped raw
source (``40\\%``, ``\\textbf{Python}``, ``user\\_id``, ``$O(n^2)$``).
Comparing the two sides token-by-token without normalizing would
manufacture false fabrication reports (``\\%`` vs ``%``) and could hide
real ones. Both sides therefore go through :func:`_normalize`, which

1. runs ``app.latex.reassembler.unescape_latex`` to turn ``\\%``/``\\&``/
   ``\\_``/``\\$``/... back into their literal glyphs (a no-op on the
   already-plain edited side), and
2. strips LaTeX control words (``\\textbf``, ``\\hfill``, ``\\log``) and
   turns braces/math delimiters into whitespace, so ``\\textbf{Python}``
   contributes the word ``Python`` rather than the words ``textbf`` and
   ``Python``.

Only after that is the claim surface extracted from either side.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from app.latex.json_model import ResumeJSON, TextBlock
from app.latex.reassembler import unescape_latex
from app.llm.block_editor import BlockEditResult

__all__ = ["ValidationResult", "validate_edit", "validate_resume", "MIN_WORD_COUNT_RATIO"]


class ValidationResult(BaseModel):
    passed: bool
    violations: list[str]


# Total resume word count must stay at or above this fraction of the
# original. The product target is 95-100% preservation; 90% leaves a
# safety margin for legitimately terser wording.
MIN_WORD_COUNT_RATIO = 0.90

# Sections that are never eligible for editing. Enforced upstream too;
# re-checked here as a safety net. Matched case-insensitively.
_UNEDITABLE_SECTIONS = frozenset({"education", "certifications", "certification"})

# LaTeX control words: `\textbf`, `\section*`, `\\`.
_LATEX_COMMAND = re.compile(r"\\(?:[a-zA-Z]+\*?|.)")
# Leftover LaTeX syntax that should read as a word boundary, not a letter.
_LATEX_SYNTAX = re.compile(r"[{}$&~^]")

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#./'-]*")
# 40, 40%, 2.5, 1,200, 2M -- a magnitude claim in any of its spellings.
_NUMBER = re.compile(r"\d[\d,.]*")

# Words that may legitimately appear in a rewrite even when absent from
# the original: articles, prepositions, auxiliaries, and the ordinary
# resume verbs an LLM swaps in when rephrasing. Capitalized occurrences of
# these (e.g. a sentence-initial "Led") are not proper nouns and must not
# be treated as fabricated claims.
_STOPWORDS = frozenset(
    """
a an the and or but nor so yet for of to in on at by with from into onto over under
as is are was were be been being am do does did doing have has had having will would
can could shall should may might must not no if then than that this these those there
here it its it's their his her our your my we i you they he she them us
across after against all also among any because before between both during each
either every few how including more most much other others out per since some such
through throughout until up upon via when where which while who whom whose why
new used using use uses used work working works team teams member members
led lead leads leading manage manages managed managing build builds built building
create creates created creating develop develops developed developing
design designs designed designing deliver delivers delivered delivering
drive drives drove driving driven own owns owned owning run runs ran running
improve improves improved improving increase increases increased increasing
reduce reduces reduced reducing cut cuts cutting grow grows grew growing
ship ships shipped shipping launch launches launched launching
support supports supported supporting maintain maintains maintained maintaining
implement implements implemented implementing partner partners partnered
collaborate collaborates collaborated collaborating coordinate coordinated
architect architects architected scale scales scaled scaling optimize optimizes
optimized optimizing automate automates automated automating migrate migrates
migrated migrating enable enables enabled enabling drove spearhead spearheaded
oversee oversees oversaw overseeing mentor mentors mentored mentoring
engineer engineers engineering developer developers senior junior staff lead
project projects product products service services system systems platform platforms
feature features customer customers user users client clients stakeholder stakeholders
company companies business process processes pipeline pipelines application applications
year years month months day days week weeks time times people person
end to end cross functional first second third
""".split()
)

# Recognizable skill/technology terms. A term from this list appearing in
# the rewrite but not in the original is fabrication even when it is not
# capitalized in the edit (e.g. "kubernetes"). The list is deliberately
# short and high-signal; uncapitalized terms outside it are covered by the
# proper-noun rule instead.
_TECH_TERMS = frozenset(
    """
python java javascript typescript golang rust ruby php scala kotlin swift perl
c++ c# .net dotnet nodejs deno react angular vue svelte nextjs
django flask fastapi rails graphql grpc soap
sql nosql postgres postgresql mysql mariadb sqlite oracle mongodb dynamodb cassandra
redis elasticsearch opensearch kafka rabbitmq celery airflow hadoop snowflake
databricks bigquery redshift tableau looker dbt
aws azure gcp ec2 s3 ecs eks rds cloudformation
docker kubernetes k8s terraform ansible jenkins circleci gitlab github
svn linux unix nginx istio helm prometheus grafana datadog
splunk sentry pagerduty jira confluence figma salesforce sap servicenow workday
tensorflow pytorch keras sklearn scikit numpy pandas matplotlib huggingface langchain
openai anthropic llm rag nlp cuda
scrum kanban agile devops mlops sre ci/cd
""".split()
)


def _normalize(text: str) -> str:
    """LaTeX-shaped or plain text -> plain, command-free prose.

    Safe to apply to either side of a comparison: on already-plain text
    (``BlockEditResult.updated_text``) every step is a no-op.
    """
    plain = unescape_latex(text)
    plain = _LATEX_COMMAND.sub(" ", plain)
    return _LATEX_SYNTAX.sub(" ", plain)


def _singular(word: str) -> str:
    """Crude de-pluralization so "engineer" matches "engineers"."""
    for suffix in ("ies", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _word_tokens(text: str) -> list[str]:
    """Word matches with trailing sentence punctuation trimmed, so
    ``"FastAPI."`` reads as ``FastAPI`` while ``".net"`` and ``"ci/cd"``
    keep the punctuation that is part of the term itself."""
    return [w for w in (raw.rstrip(".'-/") for raw in _WORD.findall(text)) if w]


def _words(text: str) -> list[str]:
    """All word tokens, hyphen-split so "5-engineer" yields "engineer"."""
    out: list[str] = []
    for raw in _word_tokens(text):
        out.append(raw)
        out.extend(part for part in re.split(r"[-/']", raw) if part)
    return out


def _numbers(text: str) -> set[str]:
    """Magnitude tokens, punctuation-normalized ("1,200" == "1200")."""
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def _vocabulary(text: str) -> set[str]:
    """Everything the original is allowed to license, case-folded and
    singularized (both the raw and the hyphen-split forms)."""
    return {_singular(w.lower()) for w in _words(text)}


def _claims(text: str) -> list[tuple[str, str]]:
    """The claim surface of ``text``: ``(kind, token)`` pairs that assert
    something factual -- proper nouns, skill/tech terms, and numbers."""
    claims: list[tuple[str, str]] = []
    for word in _word_tokens(text):
        lowered = word.lower()
        if lowered in _TECH_TERMS:
            claims.append(("technology", word))
        elif word[0].isupper() and _singular(lowered) not in _STOPWORDS:
            claims.append(("proper noun", word))
    claims.extend(("number", n) for n in sorted(_numbers(text)))
    return claims


def validate_edit(original: TextBlock, result: BlockEditResult) -> ValidationResult:
    """Reject ``result`` if it fabricates anything absent from ``original``.

    ``original.text`` is LaTeX-shaped and ``result.updated_text`` is plain
    (Task 15's contract), so both are run through :func:`_normalize` first
    -- otherwise ``40\\%`` vs ``40%`` or ``\\textbf{Python}`` vs ``Python``
    would read as fabrication.
    """
    violations: list[str] = []

    original_plain = _normalize(original.text)
    updated_plain = _normalize(result.updated_text)

    if original.locked or result.locked:
        if updated_plain.split() != original_plain.split():
            violations.append(
                f"Locked block {original.id!r} was modified; locked blocks must be returned verbatim."
            )
        return ValidationResult(passed=not violations, violations=violations)

    if not updated_plain.strip():
        violations.append(f"Block {original.id!r} was emptied by the edit.")
        return ValidationResult(passed=False, violations=violations)

    allowed_words = _vocabulary(original_plain)
    allowed_numbers = _numbers(original_plain)

    seen: set[str] = set()
    for kind, token in _claims(updated_plain):
        if token.lower() in seen:
            continue
        if kind == "number":
            if token in allowed_numbers:
                continue
        elif _singular(token.lower()) in allowed_words:
            continue
        seen.add(token.lower())
        violations.append(
            f"Fabricated {kind} {token!r} in block {original.id!r}: not present in the original text."
        )

    return ValidationResult(passed=not violations, violations=violations)


def _word_count(resume: ResumeJSON) -> int:
    return sum(
        len(_normalize(block.text).split())
        for section in resume.sections
        for block in section.blocks
    )


def validate_resume(original: ResumeJSON, updated: ResumeJSON) -> ValidationResult:
    """Reject ``updated`` if it damages the resume's structure."""
    violations: list[str] = []

    original_sections = {s.name: s for s in original.sections}
    updated_sections = {s.name: s for s in updated.sections}

    for name in original_sections:
        if name not in updated_sections:
            violations.append(f"Section {name!r} was removed from the tailored resume.")

    for name, section in original_sections.items():
        updated_section = updated_sections.get(name)
        if updated_section is None:
            continue
        if len(updated_section.blocks) < len(section.blocks):
            violations.append(
                f"Section {name!r} lost blocks: {len(section.blocks)} -> "
                f"{len(updated_section.blocks)}."
            )

    original_words = _word_count(original)
    updated_words = _word_count(updated)
    if original_words and updated_words / original_words < MIN_WORD_COUNT_RATIO:
        violations.append(
            f"Total resume word count dropped to {updated_words / original_words:.0%} of the "
            f"original ({updated_words}/{original_words} words); minimum is "
            f"{MIN_WORD_COUNT_RATIO:.0%}."
        )

    if original.contact != updated.contact:
        violations.append("Contact information was modified; it must be preserved exactly.")

    for name, section in original_sections.items():
        if name.strip().lower() not in _UNEDITABLE_SECTIONS:
            continue
        updated_section = updated_sections.get(name)
        if updated_section is None:
            continue
        for index, block in enumerate(section.blocks):
            if index >= len(updated_section.blocks):
                break
            if updated_section.blocks[index].text != block.text:
                violations.append(
                    f"{name} block {block.id!r} was edited; {name} content is never eligible for edits."
                )

    return ValidationResult(passed=not violations, violations=violations)
