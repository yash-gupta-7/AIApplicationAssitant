"""Structural and fabrication guardrails -- the last line of defense.

Two entry points:

* :func:`validate_edit` compares one ``TextBlock`` against the
  ``BlockEditResult`` an LLM produced for it and rejects the edit if the
  new text introduces any *claim* -- a proper noun, a skill/technology
  term, a spelled-out or numeric magnitude, or any other word -- that
  cannot be traced back to the original block, OR (if the caller passes
  ``resume_vocabulary``, see :func:`build_resume_vocabulary`) to anywhere
  else in the original resume. This is an allowlist, not a blocklist: only
  material already present in the original resume may appear in the
  rewrite. The only words exempt from that requirement are ordinary
  English connectors and the common resume verbs an LLM swaps in when
  rephrasing (``_STOPWORDS``); everything else -- however it is
  capitalized, however common the underlying technology -- must trace back
  to the original text. Numbers are the one exception to the whole-resume
  widening: a number must still trace back to *this block's own* original
  text and the same surrounding claim, never merely to some other number
  appearing anywhere in the resume (see ``build_resume_vocabulary``'s
  docstring for why).
* :func:`validate_resume` compares the whole resume before/after and
  rejects removed sections, removed blocks, excessive length loss,
  mutated contact information, and any edit at all to
  Education/Certifications.

Known limitation (documented, not fixed): this module does not detect
fabricated seniority/tenure/founding claims composed entirely of common
vocabulary words such as "senior", "staff", "founded", "promoted", or
"mentored" -- those words are treated as safe-to-substitute common
English (``_STOPWORDS``) rather than claims requiring traceability.
Only proper nouns, technology terms, and numeric magnitudes are
currently traced back to the original text. Closing this gap would
need a separate "loaded claim words" list distinct from ordinary
stopwords; deferred to avoid reintroducing over-rejection.

Known limitation (documented, not fixed): LaTeX commands or math mode
that survive into an LLM's response verbatim (e.g. a block containing
``$O(n \\log n)$`` echoed back unchanged) can be falsely flagged as
fabricated content. ``_normalize_original`` strips LaTeX control words
(``\\log`` contributes nothing once ``\\textbf``, ``\\log``, etc. are
removed), but ``_normalize_updated`` deliberately does not -- see the
"Escaping contract" section below for why removing that asymmetry
would itself create a worse false negative. The practical effect: a
literal control word like ``\\log`` that appears in ``updated_text``
reads as the bare claim word ``log``, which then fails the
allowlist. This is asymmetric by design per Task 16 and is an
unresolved, accepted tradeoff, not a bug to fix in this module.

Escaping contract (important)
-----------------------------
Per Task 15, ``BlockEditResult.updated_text`` is *plain* text while
``TextBlock.text`` / ``BlockEditResult.original_text`` is LaTeX-shaped raw
source (``40\\%``, ``\\textbf{Python}``, ``user\\_id``, ``$O(n^2)$``).
Comparing the two sides token-by-token without normalizing would
manufacture false fabrication reports (``\\%`` vs ``%``) and could hide
real ones -- so the two sides are normalized *differently*:

* :func:`_normalize_original` runs ``app.latex.reassembler.unescape_latex``
  to turn ``\\%``/``\\&``/``\\_``/``\\$``/... back into their literal
  glyphs, then strips LaTeX control words (``\\textbf``, ``\\hfill``,
  ``\\log``) and turns braces/math delimiters into whitespace, so
  ``\\textbf{Python}`` contributes the word ``Python`` rather than the
  words ``textbf`` and ``Python``. Only ``original.text`` ever goes
  through this: it is the only side that can legitimately contain LaTeX
  markup.
* :func:`_normalize_updated` does **not** strip LaTeX control words --
  ``updated_text`` is already plain prose per Task 15's contract, so a
  stray backslash in it is not markup to discard. Deleting it *and the
  word after it* (as a LaTeX-command stripper would) can erase a
  fabricated token before the claim-checker ever sees it (``"...and
  \\Kubernetes."`` -> ``"...and  ."``), turning a real fabrication into a
  false negative. A literal backslash on this side is replaced with a
  space instead, never consuming what follows.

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

# LaTeX control words: `\textbf`, `\section*`, `\\`. Only ever applied to
# `original.text` -- see the module docstring's escaping contract.
_LATEX_COMMAND = re.compile(r"\\(?:[a-zA-Z]+\*?|.)")
# Leftover LaTeX syntax that should read as a word boundary, not a letter.
_LATEX_SYNTAX = re.compile(r"[{}$&~^]")

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#./'-]*")
# 40, 40%, 2.5, 1,200, 2M -- a magnitude claim in any of its spellings.
_NUMBER = re.compile(r"\d(?:[.,]?\d)*")
# Clause boundaries for binding a number to the specific claim it
# accompanies: sentence punctuation plus the coordinating conjunctions an
# LLM uses to bolt a second claim onto a sentence that already has one
# ("...by 40% and cut infrastructure cost by 40%.").
#
# This must NEVER be applied directly to raw text before numbers are
# tokenized: `.` and `,` are also decimal points and thousands
# separators ("2.5", "1,200"), so splitting on them first would fragment
# a single number into two clauses before `_numbers()` ever sees it as
# one token ("2.5" -> "2" + "5", neither of which is the licensed
# number). `_number_contexts` guards against this by masking every
# number token (via `_numbers`'s own regex) into a punctuation-free
# placeholder *before* splitting, then unmasking each clause back to
# real text -- so clause-splitting only ever sees the punctuation that
# separates whole numbers, never punctuation inside one.
_CLAUSE_SPLIT = re.compile(r"[.!?;,]+|\band\b|\bbut\b", re.IGNORECASE)
_NUMBER_PLACEHOLDER = re.compile(r"\x00(\d+)\x00")

# Words that may legitimately appear in a rewrite even when absent from
# the original: articles, prepositions, auxiliaries, and the ordinary
# resume verbs an LLM swaps in when rephrasing. This is the *only* gate on
# claim detection below -- there is no separate capitalization or
# curated-tech-list gate. A word not on this list must trace back to the
# original regardless of case, so "supabase", "pinecone", "ios", "forty",
# and "millions" are all caught precisely because none of them are here,
# while a sentence-initial resume verb like "Streamlined" passes because
# its lowercase, un-conjugated form is.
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
streamline streamlines streamlined streamlining
orchestrate orchestrates orchestrated orchestrating
accelerate accelerates accelerated accelerating
execute executes executed executing
revamp revamps revamped revamping
overhaul overhauls overhauled overhauling
transform transforms transformed transforming
establish establishes established establishing
initiate initiates initiated initiating
pioneer pioneers pioneered pioneering
formulate formulates formulated formulating
administer administers administered administering
facilitate facilitates facilitated facilitating
negotiate negotiates negotiated negotiating
resolve resolves resolved resolving
author authors authored authoring
produce produces produced producing
generate generates generated generating
expand expands expanded expanding
consolidate consolidates consolidated consolidating
standardize standardizes standardized standardizing
modernize modernizes modernized modernizing
refactor refactors refactored refactoring
restructure restructures restructured restructuring
upgrade upgrades upgraded upgrading
deploy deploys deployed deploying
configure configures configured configuring
integrate integrates integrated integrating
curate curates curated curating
evaluate evaluates evaluated evaluating
assess assesses assessed assessing
audit audits audited auditing
review reviews reviewed reviewing
train trains trained training
coach coaches coached coaching
hire hires hired hiring
onboard onboards onboarded onboarding
present presents presented presenting
publish publishes published publishing
research researches researched researching
analyze analyzes analyzed analyzing
test tests tested testing
debug debugs debugged debugging
fix fixes fixed fixing
patch patches patched patching
monitor monitors monitored monitoring
track tracks tracked tracking
measure measures measured measuring
plan plans planned planning
prioritize prioritizes prioritized prioritizing
forecast forecasts forecasted forecasting
budget budgets budgeted budgeting
communicate communicates communicated communicating
liaise liaises liaised liaising
consult consults consulted consulting
advise advises advised advising
guide guides guided guiding
direct directs directed directing
head heads headed heading
found founds founded founding
pilot pilots piloted piloting
prototype prototypes prototyped prototyping
validate validates validated validating
verify verifies verified verifying
secure secures secured securing
achieve achieves achieved achieving
exceed exceeds exceeded exceeding
boost boosts boosted boosting
elevate elevates elevated elevating
enhance enhances enhanced enhancing
strengthen strengthens strengthened strengthening
bolster bolsters bolstered bolstering
simplify simplifies simplified simplifying
unify unifies unified unifying
centralize centralizes centralized centralizing
staff staffs staffed staffing
recruit recruits recruited recruiting
retain retains retained retaining
cultivate cultivates cultivated cultivating
foster fosters fostered fostering
champion champions championed championing
advocate advocates advocated advocating
promote promotes promoted promoting
allocate allocates allocated allocating
forge forges forged forging
leverage leverages leveraged leveraging
utilize utilizes utilized utilizing
demonstrate demonstrates demonstrated demonstrating
showcase showcases showcased showcasing
expertise proficiency knowledge background
focus focused focusing strong solid deep extensive broad
foundation foundations solution solutions
principle principles approach approaches methodology methodologies
performance handle handles handled handling
daily weekly monthly quarterly annually regularly
preserve preserves preserved preserving
robust effective efficient seamless
""".split()
)

# The block above is a deliberate, moderate loosening (added after live
# testing showed a fast, smaller model's generic connector/filler wording
# -- "leveraging", "expertise", "demonstrating" and similar -- being
# rejected as fabrication on nearly every edit). These are words that
# describe HOW something was phrased, not WHAT was done: no proper noun,
# named technology, or number is whitelisted here, so a genuinely
# fabricated skill, tool, or metric is still caught. If real fabrications
# start slipping through via this list, trim it back rather than adding
# more words to "fix" a specific rejection.

# Recognizable skill/technology terms. Purely a *label*: a word already
# has to fail the stopword check (above) to be considered a claim at all,
# so this list only decides whether that claim is reported as
# "technology" (higher-signal) or a generic "term" -- it is never the
# thing that lets a lowercase fabrication like "supabase" or "pinecone"
# slip through.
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


def _normalize_original(text: str) -> str:
    """LaTeX-shaped ``original.text`` -> plain, command-free prose."""
    plain = unescape_latex(text)
    plain = _LATEX_COMMAND.sub(" ", plain)
    return _LATEX_SYNTAX.sub(" ", plain)


def _normalize_updated(text: str) -> str:
    """Already-plain ``result.updated_text`` -> prose, without deleting
    anything. See the module docstring's escaping contract for why this
    must not run the LaTeX-command stripper that :func:`_normalize_original`
    uses: doing so could delete a fabricated word that happens to follow a
    stray backslash in the LLM's output.
    """
    plain = unescape_latex(text)
    return plain.replace("\\", " ")


_SIBILANT_STEM = re.compile(r"(?:[sxz]|ch|sh)$")


def _singular(word: str) -> str:
    """Crude de-pluralization so "engineers" matches "engineer".

    Only drops "-es" when the stem before it ends in a sibilant (s/x/z/ch/sh)
    -- "boxes" -> "box", "watches" -> "watch" -- since that is the only case
    English actually appends "-es" rather than plain "-s". Without that
    guard, "sales" incorrectly stripped to "sal" (its true singular is
    "sale", which only loses the trailing "s"), producing a false
    fabrication report for a truthful "sale" -> "Sales" rewording.
    """
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and _SIBILANT_STEM.search(word[:-2]):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _is_stopword(word: str) -> bool:
    """Whether ``word`` (already lowercased) is common English vocabulary
    not requiring traceability.

    Checks both the word as-is and its ``_singular()`` form, in that order.
    A word already in its canonical singular form must never be dropped by
    ``_singular()``'s own de-pluralization guess -- e.g. "this" and "focus"
    both end in a bare "s" and are already listed in ``_STOPWORDS``
    verbatim, but naive de-pluralization mangles them ("this" -> "thi",
    "focus" -> "focu") before the *singularized* form is ever checked,
    so relying on that check alone would silently treat correctly-spelled
    stopwords as untraceable claims.
    """
    return word in _STOPWORDS or _singular(word) in _STOPWORDS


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


def _mask_numbers(text: str) -> tuple[str, list[str]]:
    """Replace every number token with a punctuation-free placeholder so
    `_CLAUSE_SPLIT` cannot mistake a decimal point or thousands separator
    for a clause boundary. Returns ``(masked_text, tokens)`` where
    ``tokens[i]`` is the original (un-normalized) text of placeholder
    ``i``, for `_unmask_numbers` to restore later."""
    tokens: list[str] = []

    def replace(match: re.Match[str]) -> str:
        tokens.append(match.group(0))
        return f"\x00{len(tokens) - 1}\x00"

    return _NUMBER.sub(replace, text), tokens


def _unmask_numbers(text: str, tokens: list[str]) -> str:
    """Undo `_mask_numbers`, restoring each placeholder to its original
    number text within a single (already clause-split) fragment."""
    return _NUMBER_PLACEHOLDER.sub(lambda m: tokens[int(m.group(1))], text)


def _vocabulary(text: str) -> set[str]:
    """Everything the original is allowed to license, case-folded and
    singularized (both the raw and the hyphen-split forms)."""
    return {_singular(w.lower()) for w in _words(text)}


def build_resume_vocabulary(resume: ResumeJSON) -> set[str]:
    """The union of every block's vocabulary across the whole resume.

    Passed into :func:`validate_edit` as ``resume_vocabulary`` so a word is
    licensed if it's traceable to *any* block in the original resume, not
    only the specific block being edited -- e.g. "distributed" already
    appearing in one Experience bullet licenses its use in a Projects
    bullet that's being reworded to also say "distributed", even though
    that exact word never appeared in the Projects bullet's own original
    text. This is a deliberate widening (found via live testing: models
    naturally reuse a resume's own established vocabulary across bullets
    when tailoring, and per-block-only traceability rejected that as
    fabrication even though the word is genuinely, verifiably true of the
    candidate). Numbers are NOT widened this way -- see
    :func:`validate_edit`; a metric is tied to the specific claim it was
    measured against, and reusing one resume-wide would let a number
    licensed for one fact silently attach to an unrelated one.
    """
    vocabulary: set[str] = set()
    for section in resume.sections:
        for block in section.blocks:
            vocabulary |= _vocabulary(_normalize_original(block.text))
    return vocabulary


# Grammatical remnants left over when an apostrophe-joined word is split on
# `'` (e.g. "company's" -> "company", "s"): these carry no claim content of
# their own, so a split part matching one of these is always allowed rather
# than requiring it to trace back to the original vocabulary.
_CONTRACTION_FRAGMENTS = frozenset({"s", "d", "t", "ll", "re", "ve", "m"})


def _hyphen_reword_allowed(token: str, allowed_words: set[str]) -> bool:
    """True if a multi-word ``token`` (e.g. "real-time", "company's") is a
    re-hyphenation/re-punctuation of words that already individually trace
    back to the original, even though the joined form itself does not.

    ``_vocabulary`` already expands the *original* side across hyphens and
    apostrophes so a hyphenated original licenses its unhyphenated parts
    ("cross-functional" in the original licenses a "cross functional"
    rewrite). Without the mirror-image expansion here, the reverse rewrite
    -- re-hyphenating words that were already separate in the original,
    e.g. "real time" -> "real-time", "company revenue" -> "company's
    revenue" -- reads as a brand-new, untraceable compound term and is
    falsely rejected.
    """
    parts = [p for p in re.split(r"[-/']", token) if p]
    if len(parts) < 2:
        return False
    return all(
        _singular(part) in allowed_words
        or _is_stopword(part)
        or part in _CONTRACTION_FRAGMENTS
        for part in parts
    )


def _claims(text: str) -> list[tuple[str, str]]:
    """The non-numeric claim surface of ``text``: ``(kind, token)`` pairs
    for every word that is not a stopword -- i.e. every word that asserts
    something specific enough that it must trace back to the original.
    Capitalization and ``_TECH_TERMS`` membership only pick the label
    (``"technology"`` / ``"proper noun"`` / ``"term"``); they do not gate
    whether a word is considered a claim at all, so lowercase fabrications
    ("supabase", "ios", "forty", "millions") are caught exactly like
    capitalized ones.
    """
    claims: list[tuple[str, str]] = []
    for word in _word_tokens(text):
        lowered = word.lower()
        if _is_stopword(lowered):
            continue
        if lowered in _TECH_TERMS:
            claims.append(("technology", word))
        elif word[0].isupper():
            claims.append(("proper noun", word))
        else:
            claims.append(("term", word))
    return claims


def _number_contexts(text: str) -> dict[str, list[set[str]]]:
    """Map each magnitude token to the list of content-word sets it shares
    a clause with, one set per occurrence.

    This binds a number to the specific claim it accompanies instead of
    treating numbers as an unordered bag: a licensed number reused for a
    brand-new claim ("Reduced p95 latency by 40% via caching." -> "...by
    40% and cut infrastructure cost by 40%.") has its second occurrence's
    context ({"infrastructure", "cost"}) share nothing with any clause the
    original ever paired that number with, so it is still flagged even
    though "40" by itself is a licensed digit.
    """
    contexts: dict[str, list[set[str]]] = {}
    masked_text, tokens = _mask_numbers(text)
    for masked_clause in _CLAUSE_SPLIT.split(masked_text):
        clause = _unmask_numbers(masked_clause, tokens)
        numbers_here = _numbers(clause)
        if not numbers_here:
            continue
        content = {
            _singular(lowered)
            for w in _words(clause)
            if not _is_stopword(lowered := w.lower())
        }
        for number in numbers_here:
            contexts.setdefault(number, []).append(content)
    return contexts


def validate_edit(
    original: TextBlock,
    result: BlockEditResult,
    resume_vocabulary: set[str] | None = None,
) -> ValidationResult:
    """Reject ``result`` if it fabricates anything absent from ``original``.

    ``original.text`` is LaTeX-shaped and ``result.updated_text`` is plain
    (Task 15's contract), so the two sides are normalized differently --
    see the module docstring's escaping contract.

    ``resume_vocabulary`` (see :func:`build_resume_vocabulary`) widens
    which words count as traceable: a claim word is allowed if it traces
    back to *this block's* original text OR to anywhere else in the
    original resume. Omitting it (the default) checks only this block's
    own text, as before. Numbers are never widened this way -- only
    ``allowed_words``, not ``allowed_numbers``/number-context binding.
    """
    violations: list[str] = []

    if result.original_text != original.text:
        violations.append(
            f"BlockEditResult.original_text for block {original.id!r} does not match the "
            "source block's text; this result appears to belong to a different block."
        )
        return ValidationResult(passed=False, violations=violations)

    if result.updated_text == original.text:
        # Byte-for-byte unchanged: by definition there is no new claim to
        # check, no matter what markup the text contains. This matters
        # because `original.text` may still carry real LaTeX (`\textbf{...}`,
        # `$...$` -- unescape_latex only reverses escapes, it does not strip
        # commands) and an LLM asked to lightly edit a block may plausibly
        # echo that markup back verbatim; running claim-detection on it would
        # misread the echoed `\textbf`/`$` as a fabricated term. Skipping
        # straight to "no violation" here also covers the locked-block case
        # identically to the raw-compare branch below.
        return ValidationResult(passed=True, violations=[])

    if original.locked or result.locked:
        # Locked blocks must come back byte-for-byte identical. Compared
        # RAW, not normalized: normalizing would make a locked
        # `\textbf{X}` read as equal to a plain `X` "update" that in fact
        # silently dropped the formatting.
        if result.updated_text != original.text:
            violations.append(
                f"Locked block {original.id!r} was modified; locked blocks must be returned verbatim."
            )
        return ValidationResult(passed=not violations, violations=violations)

    original_plain = _normalize_original(original.text)
    updated_plain = _normalize_updated(result.updated_text)

    if not updated_plain.strip():
        violations.append(f"Block {original.id!r} was emptied by the edit.")
        return ValidationResult(passed=False, violations=violations)

    allowed_words = _vocabulary(original_plain) | (resume_vocabulary or set())
    allowed_numbers = _numbers(original_plain)
    original_number_contexts = _number_contexts(original_plain)

    seen: set[str] = set()
    for kind, token in _claims(updated_plain):
        lowered = token.lower()
        if lowered in seen:
            continue
        if _singular(lowered) in allowed_words:
            continue
        if _hyphen_reword_allowed(lowered, allowed_words):
            continue
        seen.add(lowered)
        violations.append(
            f"Fabricated {kind} {token!r} in block {original.id!r}: not present in the original text."
        )

    for number, occurrences in _number_contexts(updated_plain).items():
        if number not in allowed_numbers:
            violations.append(
                f"Fabricated number {number!r} in block {original.id!r}: not present in the original text."
            )
            continue
        original_occurrences = original_number_contexts.get(number, [])
        for occurrence in occurrences:
            if not occurrence:
                # No specific content words around this occurrence to bind
                # it to (e.g. "a 5-engineer team") -- digit membership,
                # already confirmed above, is all there is to check.
                continue
            if not any(occurrence & licensed for licensed in original_occurrences):
                violations.append(
                    f"Number {number!r} in block {original.id!r} is attached to a new claim "
                    f"({sorted(occurrence)!r}) not found with that number in the original text."
                )
                break

    return ValidationResult(passed=not violations, violations=violations)


def _word_count(resume: ResumeJSON) -> int:
    return sum(
        len(_normalize_original(block.text).split())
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
