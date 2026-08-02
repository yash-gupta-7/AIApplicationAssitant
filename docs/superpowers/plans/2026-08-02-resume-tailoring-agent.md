# AI Resume Tailoring Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an AI Resume Editor that tailors an existing LaTeX resume to a job description via small, validated, per-block LLM edits — never regenerating the document — and produces a compiled PDF plus ATS/quality/diff reports and a recruiter message.

**Architecture:** A FastAPI backend parses uploaded `.tex` into a structured JSON model (source of truth for editing) while keeping the original `.tex` as the source of truth for formatting. A LaTeX↔JSON round-trip layer lets the pipeline mutate only individual JSON text-block values (summary, one bullet, one project description) and reassemble them back into the original `.tex` skeleton unchanged elsewhere. A pluggable LLM client rewrites one block at a time with strict truthfulness constraints, a validator diffs old vs. new JSON to reject any structural change (added/removed sections, changed dates/companies/skills lists), then `pdflatex` compiles the reassembled `.tex`. A Next.js/Tailwind frontend drives upload, JD input, diff review, and downloads. PostgreSQL stores resumes/versions/reports; local or S3-compatible storage holds `.tex`/`.pdf` blobs.

**Tech Stack:** Next.js (App Router) + Tailwind CSS (frontend) · FastAPI + Pydantic (backend) · `pylatexenc`/custom recursive-descent LaTeX tokenizer (parser) · pdflatex via subprocess in a Docker image with a TeX distribution (compilation) · OpenAI/Anthropic behind a `LLMClient` interface (AI) · PostgreSQL + SQLAlchemy + Alembic (storage) · boto3 for S3-compatible object storage (files) · Docker Compose (deployment) · pytest (backend tests) · Vitest/Playwright (frontend tests).

## Global Constraints

- Never fabricate experience, projects, companies, skills, technologies, certifications, metrics, dates, or achievements — only rewrite existing content.
- Preserve ~95–100% of original content; never remove projects/achievements/experience, never summarize or shorten sections.
- Never send the full resume to the LLM and never regenerate the whole document; only individual text blocks (one bullet, one project description, one summary paragraph) are editable per call.
- Every LLM edit must be validated against the original before acceptance; if validation fails, generation stops and the block is rejected (original block is kept, flagged in the report).
- All LaTeX commands, fonts, margins, spacing, tables, icons, hyperlinks, layout, and page structure must be byte-identical outside of edited text spans.
- The master resume is immutable; edits always produce a new version.
- Locked sections/bullets (user-specified) must never be sent to the LLM or modified.
- Every change shown to the user must include Original, Updated, and Reason for change.
- LinkedIn message: 60–120 words, professional/friendly/confident, truthful, never directly asks for a referral.
- Tailoring intensity is one of `conservative | balanced | aggressive`, default `balanced`; "aggressive" still forbids fabrication.

---

## File Structure

```
AI-Application-Assistant/
├── docker-compose.yml
├── docker-compose.dev.yml
├── backend/
│   ├── Dockerfile                      # includes texlive-latex-base/-extra + pdflatex
│   ├── pyproject.toml
│   ├── alembic/                        # migrations
│   ├── app/
│   │   ├── main.py                     # FastAPI app, router registration
│   │   ├── config.py                   # env-driven settings (Pydantic BaseSettings)
│   │   ├── db/
│   │   │   ├── session.py
│   │   │   └── models.py               # User, MasterResume, ResumeVersion, JobDescription, TailoringRun, Report
│   │   ├── auth/
│   │   │   ├── routes.py               # signup/login/refresh
│   │   │   ├── service.py              # password hashing, JWT issuing
│   │   │   └── deps.py                 # get_current_user dependency
│   │   ├── resumes/
│   │   │   ├── routes.py               # upload, list, get, delete master resumes; version history; restore
│   │   │   ├── service.py
│   │   │   └── storage.py              # local/S3-compatible blob storage abstraction
│   │   ├── latex/
│   │   │   ├── tokenizer.py            # .tex -> token stream
│   │   │   ├── parser.py               # token stream -> LatexNode tree
│   │   │   ├── json_model.py           # LatexNode tree <-> ResumeJSON (Pydantic schema)
│   │   │   ├── reassembler.py          # ResumeJSON edits -> patched .tex (surgical text replace)
│   │   │   └── compiler.py             # pdflatex subprocess wrapper, error capture
│   │   ├── jd/
│   │   │   ├── extractors.py           # PDF/DOCX/TXT/paste text extraction
│   │   │   └── analyzer.py             # skills/tech/responsibilities/seniority/ATS keyword extraction
│   │   ├── quality/
│   │   │   └── analyzer.py             # weak verbs, passive voice, grammar, repetition, long sentences
│   │   ├── ranking/
│   │   │   └── section_ranker.py       # embeddings-based relevance ranking of resume sections vs JD
│   │   ├── embeddings/
│   │   │   └── client.py               # pluggable embedding provider
│   │   ├── llm/
│   │   │   ├── client.py               # LLMClient protocol + OpenAI/Anthropic implementations
│   │   │   ├── prompts.py              # block-rewrite prompt templates per intensity
│   │   │   └── block_editor.py         # orchestrates one-block-at-a-time rewriting
│   │   ├── validation/
│   │   │   └── validator.py            # structural diff + fabrication guardrails
│   │   ├── diffing/
│   │   │   └── diff_engine.py          # word-level diff, change explanation assembly
│   │   ├── ats/
│   │   │   └── report.py               # ATS score, keyword coverage, strengths/weaknesses
│   │   ├── linkedin/
│   │   │   └── message.py              # recruiter message generator
│   │   ├── pipeline/
│   │   │   └── orchestrator.py         # Resume Processing Pipeline (steps 1-11 from spec)
│   │   └── reports/
│   │       └── routes.py               # download endpoints for all report types
│   └── tests/
│       ├── latex/ jd/ quality/ llm/ validation/ diffing/ ats/ linkedin/ pipeline/  # mirrors app/
├── frontend/
│   ├── package.json
│   ├── next.config.js
│   ├── tailwind.config.ts
│   └── src/
│       ├── app/
│       │   ├── (auth)/login/page.tsx
│       │   ├── (auth)/signup/page.tsx
│       │   ├── dashboard/page.tsx           # list master resumes
│       │   ├── resumes/[id]/page.tsx        # version history, restore
│       │   ├── tailor/[versionId]/page.tsx  # JD input, intensity, locks, run
│       │   ├── tailor/[runId]/review/page.tsx # diff viewer, explanations, ATS/quality reports
│       │   └── api/                          # thin proxy routes if needed
│       ├── components/
│       │   ├── ResumeUpload.tsx
│       │   ├── JDInput.tsx
│       │   ├── SectionLockPanel.tsx
│       │   ├── DiffViewer.tsx
│       │   ├── ChangeExplanationCard.tsx
│       │   ├── ATSReportPanel.tsx
│       │   ├── QualityReportPanel.tsx
│       │   └── LinkedInMessageCard.tsx
│       └── lib/api.ts                        # typed fetch client against FastAPI
└── docs/superpowers/plans/2026-08-02-resume-tailoring-agent.md   # this file
```

**Interfaces locked in by this structure** (used across phases):

```python
# app/latex/json_model.py
class TextBlock(BaseModel):
    id: str                  # stable id, e.g. "experience[0].bullets[2]"
    kind: Literal["summary", "bullet", "project_description", "heading", "other"]
    text: str                 # plain text content (LaTeX-escaped)
    latex_span: tuple[int, int]  # (start_offset, end_offset) in original .tex
    locked: bool = False

class ResumeSection(BaseModel):
    name: str                 # "Summary" | "Experience" | "Projects" | "Skills" | "Education" | "Certifications" | ...
    blocks: list[TextBlock]

class ResumeJSON(BaseModel):
    contact: dict[str, str]
    sections: list[ResumeSection]
    raw_tex: str               # original, unmodified

# app/llm/block_editor.py
class BlockEditRequest(BaseModel):
    block: TextBlock
    job_context: "JDAnalysis"
    intensity: Literal["conservative", "balanced", "aggressive"]

class BlockEditResult(BaseModel):
    block_id: str
    original_text: str
    updated_text: str
    reason: str

# app/validation/validator.py
class ValidationResult(BaseModel):
    passed: bool
    violations: list[str]

def validate_edit(original: TextBlock, edited: BlockEditResult) -> ValidationResult: ...
def validate_resume(original: ResumeJSON, updated: ResumeJSON) -> ValidationResult: ...
```

---

## Phase 1 — Foundation: Auth, Profile, Resume Upload, Versioning

### Task 1: Project scaffolding and Docker Compose

**Files:**
- Create: `docker-compose.yml`, `backend/Dockerfile`, `backend/pyproject.toml`, `backend/app/main.py`, `backend/app/config.py`, `frontend/package.json`, `frontend/next.config.js`, `frontend/tailwind.config.ts`

**Interfaces:**
- Produces: `GET /health` returning `{"status": "ok"}`; `Settings` class with `DATABASE_URL`, `STORAGE_BACKEND`, `LLM_PROVIDER`, `LLM_API_KEY`, `JWT_SECRET`.

- [ ] **Step 1:** Write `backend/app/config.py` with a Pydantic `BaseSettings` reading the env vars above, defaults for local dev (`sqlite:///./dev.db` overridden to Postgres via compose).
- [ ] **Step 2:** Write `backend/app/main.py` creating the FastAPI app and a `/health` route.
- [ ] **Step 3:** Write `backend/Dockerfile` (python:3.12-slim base, install `texlive-latex-base texlive-latex-extra texlive-fonts-recommended latexmk`, `pip install -e .`).
- [ ] **Step 4:** Write `docker-compose.yml` with services `backend`, `frontend`, `db` (postgres:16), `storage` (minio, optional profile).
- [ ] **Step 5:** Scaffold `frontend` with `npx create-next-app@latest` equivalent config (App Router, TS, Tailwind) — write `package.json`, `tailwind.config.ts`, `next.config.js` by hand to pin versions.
- [ ] **Step 6:** Run `docker compose up --build` and verify `curl localhost:8000/health` returns `{"status":"ok"}` and `localhost:3000` serves the Next.js placeholder.
- [ ] **Step 7: Commit**
  ```bash
  git init && git add -A && git commit -m "chore: scaffold backend, frontend, and docker compose"
  ```

### Task 2: Database models and migrations

**Files:**
- Create: `backend/app/db/session.py`, `backend/app/db/models.py`, `backend/alembic/`, `backend/tests/db/test_models.py`

**Interfaces:**
- Produces: SQLAlchemy models `User(id, email, hashed_password, created_at)`, `MasterResume(id, user_id, name, created_at)`, `ResumeVersion(id, master_resume_id, version_number, tex_storage_key, json_snapshot, parent_version_id, created_at)`, `JobDescription(id, user_id, source_type, raw_text, company, recruiter_name, hiring_manager_name, created_at)`, `TailoringRun(id, resume_version_id, job_description_id, intensity, locked_sections, status, output_version_id, created_at)`, `Report(id, tailoring_run_id, kind, payload_json, created_at)` where `kind` ∈ `{ats, quality, diff, linkedin}`.

- [ ] **Step 1:** Write the models in `backend/app/db/models.py` with SQLAlchemy 2.0 typed mappings, foreign keys, and `Enum` for `intensity` and `report.kind`.
- [ ] **Step 2:** Write `backend/tests/db/test_models.py::test_create_and_query_master_resume` — creates a `User`, `MasterResume`, `ResumeVersion` against an in-memory SQLite session, asserts round-trip.
- [ ] **Step 3:** Run `pytest backend/tests/db/test_models.py -v`; expect FAIL (`session.py` doesn't exist yet).
- [ ] **Step 4:** Write `backend/app/db/session.py` with `engine`, `SessionLocal`, `Base`, and a `get_db()` FastAPI dependency.
- [ ] **Step 5:** Run `pytest backend/tests/db/test_models.py -v`; expect PASS.
- [ ] **Step 6:** Initialize Alembic (`alembic init alembic`), configure `env.py` to import `Base.metadata`, generate initial migration `alembic revision --autogenerate -m "initial schema"`, apply with `alembic upgrade head` against the compose Postgres.
- [ ] **Step 7: Commit**
  ```bash
  git add backend/app/db backend/alembic backend/tests/db
  git commit -m "feat: add database models and initial migration"
  ```

### Task 3: Authentication (signup/login/JWT)

**Files:**
- Create: `backend/app/auth/service.py`, `backend/app/auth/routes.py`, `backend/app/auth/deps.py`, `backend/tests/auth/test_auth.py`

**Interfaces:**
- Consumes: `User` model from Task 2, `get_db` dependency.
- Produces: `POST /auth/signup {email, password} -> {access_token}`, `POST /auth/login {email, password} -> {access_token}`, `get_current_user(token) -> User` dependency used by every later authenticated route.

- [ ] **Step 1:** Write `backend/tests/auth/test_auth.py::test_signup_then_login_returns_token` using `TestClient`: POST `/auth/signup`, assert 201 and token present; POST `/auth/login` with same credentials, assert 200 and a valid JWT (decode and check `sub` == email).
- [ ] **Step 2:** Run `pytest backend/tests/auth/test_auth.py -v`; expect FAIL (routes not registered).
- [ ] **Step 3:** Write `backend/app/auth/service.py`: `hash_password`, `verify_password` (passlib/bcrypt), `create_access_token(sub: str) -> str` (PyJWT, `Settings.JWT_SECRET`, 24h expiry).
- [ ] **Step 4:** Write `backend/app/auth/routes.py` with `/auth/signup` and `/auth/login` routes using the service functions and `get_db`.
- [ ] **Step 5:** Write `backend/app/auth/deps.py::get_current_user` (decodes bearer token, loads `User`, raises 401 on failure) and register the router in `backend/app/main.py`.
- [ ] **Step 6:** Run `pytest backend/tests/auth/test_auth.py -v`; expect PASS.
- [ ] **Step 7: Commit**
  ```bash
  git add backend/app/auth backend/tests/auth
  git commit -m "feat: add JWT-based authentication"
  ```

### Task 4: Resume storage abstraction and upload endpoint

**Files:**
- Create: `backend/app/resumes/storage.py`, `backend/app/resumes/routes.py`, `backend/app/resumes/service.py`, `backend/tests/resumes/test_upload.py`

**Interfaces:**
- Consumes: `get_current_user`, `get_db`, `MasterResume`/`ResumeVersion` models.
- Produces: `ResumeStorage` protocol with `save(key: str, content: bytes) -> str` and `load(key: str) -> bytes`, backed by `LocalStorage` (dev) and `S3Storage` (prod, boto3). `POST /resumes {name, file: .tex}` -> creates `MasterResume` + `ResumeVersion(version_number=1)`.

- [ ] **Step 1:** Write `backend/tests/resumes/test_upload.py::test_upload_tex_creates_master_and_version_one` — authenticated client POSTs a small valid `.tex` fixture (`backend/tests/fixtures/sample_resume.tex`), asserts 201, response contains `master_resume_id` and `version = 1`, and storage contains the raw bytes unmodified.
- [ ] **Step 2:** Create the `.tex` fixture (a minimal but realistic resume: `\documentclass`, contact command, one Experience section with 2 bullets, one Projects section, Skills, Education).
- [ ] **Step 3:** Run the test; expect FAIL.
- [ ] **Step 4:** Write `backend/app/resumes/storage.py` with the `ResumeStorage` protocol, `LocalStorage(base_dir)` implementation (writes under `./data/resumes/{key}`), and `S3Storage(bucket, client)` implementation; select impl in `config.py` via `STORAGE_BACKEND`.
- [ ] **Step 5:** Write `backend/app/resumes/service.py::create_master_resume(db, storage, user, name, tex_bytes) -> ResumeVersion` that stores the file, computes storage key `{user_id}/{master_resume_id}/v1.tex`, and inserts DB rows in a transaction.
- [ ] **Step 6:** Write `backend/app/resumes/routes.py::POST /resumes` (multipart upload) wired to the service, requiring `get_current_user`.
- [ ] **Step 7:** Run the test; expect PASS.
- [ ] **Step 8: Commit**
  ```bash
  git add backend/app/resumes backend/tests/resumes
  git commit -m "feat: add resume upload and storage abstraction"
  ```

### Task 5: Multiple master resumes + version history + restore

**Files:**
- Modify: `backend/app/resumes/routes.py`, `backend/app/resumes/service.py`
- Test: `backend/tests/resumes/test_versioning.py`

**Interfaces:**
- Produces: `GET /resumes` (list master resumes for user), `GET /resumes/{id}/versions` (ordered list), `POST /resumes/{id}/versions/{version_id}/restore` (creates a new version copying that version's content — master is never mutated in place).

- [ ] **Step 1:** Write `test_versioning.py::test_list_versions_and_restore_creates_new_version` — upload v1, manually insert a v2 row via service helper, call restore on v1, assert a v3 is created whose content equals v1's content and v1/v2 are untouched.
- [ ] **Step 2:** Run test; expect FAIL.
- [ ] **Step 3:** Implement `list_master_resumes`, `list_versions`, `restore_version` in `service.py` (`restore_version` loads target bytes, calls the same `create_master_resume`-style insert logic incrementing `version_number`).
- [ ] **Step 4:** Add the three routes in `routes.py`.
- [ ] **Step 5:** Run test; expect PASS.
- [ ] **Step 6: Commit**
  ```bash
  git add backend/app/resumes backend/tests/resumes/test_versioning.py
  git commit -m "feat: add resume version history and restore"
  ```

---

## Phase 2 — LaTeX Parser, Structured JSON, PDF Compilation

### Task 6: LaTeX tokenizer and parser

**Files:**
- Create: `backend/app/latex/tokenizer.py`, `backend/app/latex/parser.py`, `backend/tests/latex/test_parser.py`, `backend/tests/fixtures/sample_resume.tex` (reuse Task 4 fixture)

**Interfaces:**
- Produces: `tokenize(tex: str) -> list[Token]` (`Token = {type: "command"|"text"|"brace_open"|"brace_close"|"comment"|"newline", value, offset}`), `parse(tokens) -> LatexNode` tree (`LatexNode = {command: str|None, args: list[LatexNode], text: str|None, children: list[LatexNode], span: (start,end)}`).

- [ ] **Step 1:** Write `test_parser.py::test_tokenize_preserves_all_characters` — tokenize the fixture, concatenate token values back together, assert exact equality with the original string (round-trip invariant is the whole point of this parser).
- [ ] **Step 2:** Write `test_parser.py::test_parse_extracts_experience_bullets` — parse the fixture, walk the tree for the `Experience` section's `\resumeItem{...}` commands, assert the extracted text of bullet 0 matches the known fixture string.
- [ ] **Step 3:** Run both tests; expect FAIL (`tokenizer.py`/`parser.py` don't exist).
- [ ] **Step 4:** Implement `tokenizer.py`: a single left-to-right scan tracking offsets, emitting tokens for `\command`, `{`, `}`, `%comment`, plain text runs, and newlines; must never drop or transform characters (guarantees the round-trip test).
- [ ] **Step 5:** Implement `parser.py`: recursive-descent building `LatexNode` from the token stream, recording `span` as `(start_offset, end_offset)` in the original source for every node (this span is what the reassembler later uses for surgical replacement).
- [ ] **Step 6:** Run both tests; expect PASS.
- [ ] **Step 7:** Add `test_parser.py::test_tokenize_handles_special_chars` covering `\%`, `\&`, `\_`, math mode `$...$`, and nested braces `{{}}` — run, fix tokenizer edge cases until it passes.
- [ ] **Step 8: Commit**
  ```bash
  git add backend/app/latex/tokenizer.py backend/app/latex/parser.py backend/tests/latex
  git commit -m "feat: add LaTeX tokenizer and parser with span tracking"
  ```

### Task 7: LaTeX → Structured JSON model (and back)

**Files:**
- Create: `backend/app/latex/json_model.py`, `backend/tests/latex/test_json_model.py`

**Interfaces:**
- Consumes: `LatexNode` tree from Task 6.
- Produces: `to_resume_json(tree: LatexNode, raw_tex: str) -> ResumeJSON` (schema defined in File Structure section above); classifies nodes into sections by heuristics: `\section{Experience}`-style commands start a new `ResumeSection`, `\resumeItem{...}`/`\item` commands within become `TextBlock(kind="bullet")`, a lone paragraph directly under `\section{Summary}` becomes `kind="summary"`.

- [ ] **Step 1:** Write `test_json_model.py::test_to_resume_json_produces_stable_block_ids` — parse the fixture, convert to `ResumeJSON`, assert `sections[i].name == "Experience"`, `blocks[0].kind == "bullet"`, `blocks[0].id == "Experience[0].blocks[0]"`, and `blocks[0].latex_span` slices `raw_tex` to exactly the bullet's inner text.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement `json_model.py::to_resume_json` walking the `LatexNode` tree, using a small allowlist of section-heading commands (`\section`, `\heading`, `\cvsection` — configurable list) to detect section boundaries, and a bullet-item allowlist (`\resumeItem`, `\item`, `\cvitem`) for blocks.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Write `test_json_model.py::test_contact_info_extracted_unchanged` asserting `contact` dict captures name/email/phone/links found in the preamble/header commands without alteration.
- [ ] **Step 6:** Extend `to_resume_json` to populate `contact` from known header commands; run; expect PASS.
- [ ] **Step 7: Commit**
  ```bash
  git add backend/app/latex/json_model.py backend/tests/latex/test_json_model.py
  git commit -m "feat: convert parsed LaTeX tree into structured ResumeJSON"
  ```

### Task 8: Reassembler (surgical text patching)

**Files:**
- Create: `backend/app/latex/reassembler.py`, `backend/tests/latex/test_reassembler.py`

**Interfaces:**
- Consumes: `ResumeJSON.raw_tex`, a list of `(block_id, new_text)` edits.
- Produces: `reassemble(resume_json: ResumeJSON, edits: dict[str, str]) -> str` returning a full `.tex` string identical to `raw_tex` except each edited block's `latex_span` is replaced with its new text (LaTeX-escaped), applied in reverse-offset order so earlier spans stay valid.

- [ ] **Step 1:** Write `test_reassembler.py::test_reassemble_replaces_only_targeted_span` — take the fixture's `ResumeJSON`, edit only `blocks[0]` of Experience, reassemble, and assert: (a) the new bullet text appears at the right place, (b) every other character of the document is byte-identical to `raw_tex` (diff the two strings outside the edited span and assert empty diff).
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement `reassemble`: sort edits by `latex_span[0]` descending, for each do `raw_tex = raw_tex[:start] + escape_latex(new_text) + raw_tex[end:]`; implement `escape_latex` for `& % $ # _ { } ~ ^ \` matching the fixture's usage.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Write `test_reassembler.py::test_reassemble_multiple_edits_do_not_corrupt_offsets` editing 3 non-adjacent blocks at once; run and fix any offset-ordering bugs until it passes.
- [ ] **Step 6: Commit**
  ```bash
  git add backend/app/latex/reassembler.py backend/tests/latex/test_reassembler.py
  git commit -m "feat: add surgical LaTeX reassembler for block-level edits"
  ```

### Task 9: PDF compilation

**Files:**
- Create: `backend/app/latex/compiler.py`, `backend/tests/latex/test_compiler.py`

**Interfaces:**
- Produces: `compile_tex(tex: str, workdir: Path) -> CompileResult` (`CompileResult = {success: bool, pdf_bytes: bytes|None, log: str}`) shelling out to `pdflatex -interaction=nonstopmode -halt-on-error` twice (for references) inside `workdir`.

- [ ] **Step 1:** Write `test_compiler.py::test_compile_valid_tex_produces_pdf` — compile the fixture, assert `success is True` and `pdf_bytes[:4] == b"%PDF"`.
- [ ] **Step 2:** Write `test_compiler.py::test_compile_invalid_tex_reports_failure` — compile a deliberately broken `.tex` (unclosed brace), assert `success is False` and `log` contains `"Emergency stop"` or the pdflatex error text.
- [ ] **Step 3:** Run both; expect FAIL (module doesn't exist) — this test requires `pdflatex` on PATH, so it only runs inside the Docker image built in Task 1; mark with `@pytest.mark.requires_latex` and ensure CI/dev docs note running these inside the container.
- [ ] **Step 4:** Implement `compile_tex` using `subprocess.run(["pdflatex", ..., "-output-directory", str(workdir), texfile], capture_output=True, timeout=30)`, run twice, read `.pdf` if present, else return log from stdout+stderr.
- [ ] **Step 5:** Run inside the backend container (`docker compose run backend pytest backend/tests/latex/test_compiler.py -v`); expect PASS.
- [ ] **Step 6: Commit**
  ```bash
  git add backend/app/latex/compiler.py backend/tests/latex/test_compiler.py
  git commit -m "feat: add pdflatex compilation wrapper"
  ```

---

## Phase 3 — Quality Analyzer, JD Analyzer, Section Ranking

### Task 10: Resume Quality Analyzer

**Files:**
- Create: `backend/app/quality/analyzer.py`, `backend/tests/quality/test_analyzer.py`

**Interfaces:**
- Consumes: `ResumeJSON` from Task 7.
- Produces: `analyze_quality(resume: ResumeJSON) -> QualityReport` where `QualityReport = {overall_score: int, findings: list[QualityFinding]}`, `QualityFinding = {block_id, issue_type: Literal["weak_verb","passive_voice","grammar","repetition","long_sentence","clarity"], detail: str, suggestion: str}`.

- [ ] **Step 1:** Write `test_analyzer.py::test_detects_weak_action_verb` — feed a `TextBlock` with text `"Responsible for managing a team"`, assert a finding with `issue_type == "weak_verb"` referencing "Responsible for".
- [ ] **Step 2:** Write `test_analyzer.py::test_detects_passive_voice` for `"The project was completed by me"`.
- [ ] **Step 3:** Write `test_analyzer.py::test_detects_long_sentence` for a >35-word bullet.
- [ ] **Step 4:** Write `test_analyzer.py::test_detects_repetitive_wording` across two blocks both starting with "Managed".
- [ ] **Step 5:** Run all four; expect FAIL.
- [ ] **Step 6:** Implement `analyzer.py`: a curated `WEAK_PHRASES` list (regex, e.g. `r"\bresponsible for\b"`), a lightweight passive-voice regex (`r"\bwas\b.*\bby\b"` plus `be`-verb + past participle heuristic), sentence length via naive split on `. `, repetition via first-2-word bigram counting across all blocks. Aggregate into `overall_score` (100 minus weighted deductions per finding, floored at 0).
- [ ] **Step 7:** Run all four tests; expect PASS.
- [ ] **Step 8: Commit**
  ```bash
  git add backend/app/quality backend/tests/quality
  git commit -m "feat: add resume quality analyzer"
  ```

### Task 11: Job Description ingestion (paste/PDF/DOCX/TXT)

**Files:**
- Create: `backend/app/jd/extractors.py`, `backend/tests/jd/test_extractors.py`
- Modify: `backend/pyproject.toml` (add `pypdf`, `python-docx`)

**Interfaces:**
- Produces: `extract_text(source_type: Literal["paste","pdf","docx","txt"], content: str|bytes) -> str`.

- [ ] **Step 1:** Write `test_extractors.py::test_extract_from_pdf_and_docx_and_txt_and_paste` using small fixture files (`backend/tests/fixtures/sample_jd.pdf`, `.docx`, `.txt`) each containing a known sentence; assert the extracted text contains that sentence for all four source types.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement `extract_text` dispatching to `pypdf.PdfReader` (concatenate page text), `python_docx.Document` (join paragraph text), raw decode for `.txt`, and passthrough for `paste`.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5: Commit**
  ```bash
  git add backend/app/jd/extractors.py backend/tests/jd/test_extractors.py backend/pyproject.toml
  git commit -m "feat: add job description extraction for paste/pdf/docx/txt"
  ```

### Task 12: JD Analyzer (skills, tech, responsibilities, seniority, ATS keywords)

**Files:**
- Create: `backend/app/jd/analyzer.py`, `backend/tests/jd/test_analyzer.py`

**Interfaces:**
- Consumes: LLM client from Task 15 (built as a stub/interface here, real client in Phase 4 — this task depends only on the `LLMClient` protocol, not a concrete provider).
- Produces: `JDAnalysis = {skills: list[str], technologies: list[str], responsibilities: list[str], seniority: str, ats_keywords: list[str]}`, `analyze_jd(text: str, llm: LLMClient) -> JDAnalysis`.

- [ ] **Step 1:** Define the `LLMClient` protocol now (`backend/app/llm/client.py::class LLMClient(Protocol): def complete(self, system: str, user: str, *, max_tokens: int) -> str`) so this task and Phase 4 share it — this is a small forward-declaration, not the full Task 15 implementation.
- [ ] **Step 2:** Write `test_analyzer.py::test_analyze_jd_extracts_structured_fields` using a `FakeLLMClient` (test double returning a canned JSON string) — assert `analyze_jd` parses it into `JDAnalysis` with the expected lists.
- [ ] **Step 3:** Run; expect FAIL.
- [ ] **Step 4:** Implement `analyze_jd`: build a prompt instructing the LLM to return strict JSON matching `JDAnalysis` fields, call `llm.complete(...)`, parse with `JDAnalysis.model_validate_json`, raise a clear error on malformed JSON (caller retries once).
- [ ] **Step 5:** Run; expect PASS.
- [ ] **Step 6:** Write `test_analyzer.py::test_analyze_jd_retries_once_on_malformed_json` — `FakeLLMClient` returns garbage then valid JSON on second call; assert success and `llm.call_count == 2`.
- [ ] **Step 7:** Implement retry-once logic; run; expect PASS.
- [ ] **Step 8: Commit**
  ```bash
  git add backend/app/jd/analyzer.py backend/app/llm/client.py backend/tests/jd/test_analyzer.py
  git commit -m "feat: add JD analyzer extracting skills, tech, seniority, ATS keywords"
  ```

### Task 13: Embeddings client and resume section ranking

**Files:**
- Create: `backend/app/embeddings/client.py`, `backend/app/ranking/section_ranker.py`, `backend/tests/ranking/test_section_ranker.py`

**Interfaces:**
- Consumes: `ResumeJSON`, `JDAnalysis`.
- Produces: `EmbeddingClient` protocol (`embed(texts: list[str]) -> list[list[float]]`), `rank_sections(resume: ResumeJSON, jd: JDAnalysis, embed: EmbeddingClient) -> list[RankedSection]` where `RankedSection = {section_name, relevance_score: float}` sorted descending by cosine similarity between section text embedding and JD embedding.

- [ ] **Step 1:** Write `test_section_ranker.py::test_rank_sections_orders_by_similarity` with a `FakeEmbeddingClient` returning hand-picked vectors so the expected order is deterministic (e.g. Experience vector close to JD vector, Education vector orthogonal); assert `rank_sections` returns Experience before Education.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement `embeddings/client.py` with the protocol and a real `OpenAIEmbeddingClient`/similar provider implementation gated behind `Settings.LLM_PROVIDER`.
- [ ] **Step 4:** Implement `section_ranker.py::rank_sections` (cosine similarity via plain Python — no numpy dependency needed for small vectors, or numpy if already a dependency).
- [ ] **Step 5:** Run; expect PASS.
- [ ] **Step 6: Commit**
  ```bash
  git add backend/app/embeddings backend/app/ranking backend/tests/ranking
  git commit -m "feat: add embeddings client and JD-relevance section ranking"
  ```

---

## Phase 4 — Small-Batch Editing, Validation, Diff Viewer, Change Explanations

### Task 14: Concrete LLM client implementation

**Files:**
- Create: `backend/app/llm/openai_client.py` (or `anthropic_client.py`), `backend/tests/llm/test_client.py`
- Modify: `backend/app/llm/client.py` (factory function)

**Interfaces:**
- Produces: `get_llm_client(settings: Settings) -> LLMClient`, concrete implementations calling the OpenAI or Anthropic SDK with the `LLMClient.complete` signature from Task 12.

- [ ] **Step 1:** Write `test_client.py::test_get_llm_client_returns_configured_provider` — set `LLM_PROVIDER=openai`/`anthropic` via monkeypatched settings, assert `get_llm_client` returns the matching class (no live network call — assert type only).
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement `openai_client.py::OpenAIClient.complete` and `anthropic_client.py::AnthropicClient.complete` (thin wrappers over each SDK's chat/messages call), and `get_llm_client` factory switching on `settings.LLM_PROVIDER`.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5: Commit**
  ```bash
  git add backend/app/llm backend/tests/llm/test_client.py
  git commit -m "feat: add pluggable OpenAI/Anthropic LLM client"
  ```

### Task 15: Block-level prompt templates and rewriting

**Files:**
- Create: `backend/app/llm/prompts.py`, `backend/app/llm/block_editor.py`, `backend/tests/llm/test_block_editor.py`

**Interfaces:**
- Consumes: `TextBlock`, `JDAnalysis`, `LLMClient`.
- Produces: `edit_block(block: TextBlock, jd: JDAnalysis, intensity: str, llm: LLMClient) -> BlockEditResult` (schema from File Structure section).

- [ ] **Step 1:** Write `test_block_editor.py::test_edit_block_returns_original_updated_reason` with a `FakeLLMClient` returning canned JSON `{"updated_text": "...", "reason": "..."}`; assert the returned `BlockEditResult` has `original_text == block.text` and the parsed `updated_text`/`reason`.
- [ ] **Step 2:** Write `test_block_editor.py::test_locked_block_is_never_sent_to_llm` — pass `block.locked = True`, assert `llm.call_count == 0` and the result echoes the original text with `reason == "Locked by user"`.
- [ ] **Step 3:** Run both; expect FAIL.
- [ ] **Step 4:** Write `prompts.py::build_block_prompt(block, jd, intensity) -> tuple[system, user]` with an explicit system prompt: *"You are editing exactly one resume text block. Do not invent facts, companies, dates, metrics, or skills not present in the original text. Only rephrase, reorder within the block, or emphasize existing content to better match the job description. Return strict JSON: {\"updated_text\": str, \"reason\": str}."* Vary imperative strength by `intensity` (conservative: minimal wording changes only; balanced: default; aggressive: maximal truthful reframing, still same-facts-only).
- [ ] **Step 5:** Implement `block_editor.py::edit_block`: short-circuit locked blocks, otherwise build the prompt, call `llm.complete`, parse JSON, wrap in `BlockEditResult`.
- [ ] **Step 6:** Run both tests; expect PASS.
- [ ] **Step 7: Commit**
  ```bash
  git add backend/app/llm/prompts.py backend/app/llm/block_editor.py backend/tests/llm/test_block_editor.py
  git commit -m "feat: add block-level LLM rewriting with lock and intensity support"
  ```

### Task 16: Validator (structural + fabrication guardrails)

**Files:**
- Create: `backend/app/validation/validator.py`, `backend/tests/validation/test_validator.py`

**Interfaces:**
- Consumes: `TextBlock` (before/after), `ResumeJSON` (before/after), `BlockEditResult`.
- Produces: `validate_edit(original: TextBlock, result: BlockEditResult) -> ValidationResult`, `validate_resume(original: ResumeJSON, updated: ResumeJSON) -> ValidationResult` (schema from File Structure section).

- [ ] **Step 1:** Write `test_validator.py::test_validate_edit_rejects_new_technology_not_in_original` — original text mentions "Python"; edited text mentions "Python and Kubernetes"; assert `passed is False` and a violation string mentions "Kubernetes".
- [ ] **Step 2:** Write `test_validator.py::test_validate_edit_rejects_new_metric` — original has no numbers, edited adds "increased revenue by 40%"; assert rejection.
- [ ] **Step 3:** Write `test_validator.py::test_validate_edit_accepts_truthful_rewording` — original "Managed a team of 5 engineers", edited "Led a 5-engineer team"; assert `passed is True`.
- [ ] **Step 4:** Write `test_validator.py::test_validate_resume_rejects_removed_section` — `updated` drops the Projects section entirely; assert `passed is False` with a violation naming "Projects".
- [ ] **Step 5:** Write `test_validator.py::test_validate_resume_rejects_length_drop_over_threshold` — `updated` total word count is 70% of `original`; assert rejection (threshold: total resume word count must stay ≥ 90% of original, matching the 95–100% preservation target with a safety margin for wording changes).
- [ ] **Step 6:** Run all five; expect FAIL.
- [ ] **Step 7:** Implement `validate_edit`: tokenize both texts into a "claim surface" — proper nouns/capitalized multi-word tokens, numbers/percentages, and a fixed skill/tech keyword list extracted from the original block — reject if `edited` contains any such token absent from `original` (allow common English stop-word variance). This is a conservative allowlist approach: only tokens present in `original` (case-insensitive) may appear in `updated`, except for connective/common words filtered via a stopword list.
- [ ] **Step 8:** Implement `validate_resume`: compare `{s.name for s in original.sections}` vs `updated` (reject removals), compare block counts per section (reject removals), compare total word count ratio against the 90% floor, compare `contact` dict for exact equality, compare Education/Certifications blocks for exact text equality (never eligible for edits at all — enforced upstream too, checked here as a safety net).
- [ ] **Step 9:** Run all five tests; expect PASS.
- [ ] **Step 10: Commit**
  ```bash
  git add backend/app/validation backend/tests/validation
  git commit -m "feat: add structural and fabrication-guard validation"
  ```

### Task 17: Diff engine and change explanations

**Files:**
- Create: `backend/app/diffing/diff_engine.py`, `backend/tests/diffing/test_diff_engine.py`
- Modify: `backend/pyproject.toml` (nothing new needed — use stdlib `difflib`)

**Interfaces:**
- Consumes: `BlockEditResult` list (accepted edits only, post-validation).
- Produces: `build_word_diff(original: str, updated: str) -> list[DiffToken]` (`DiffToken = {text: str, op: Literal["equal","insert","delete"]}`), `build_change_report(edits: list[BlockEditResult]) -> ChangeReport` (`ChangeReport = list[{block_id, original, updated, reason, word_diff}]`).

- [ ] **Step 1:** Write `test_diff_engine.py::test_build_word_diff_marks_insertions_and_deletions` — diff `"Managed a team"` vs `"Led a growing team"`, assert the token list contains a `delete` for "Managed", an `insert` for "Led"/"growing", and `equal` for "a"/"team".
- [ ] **Step 2:** Write `test_diff_engine.py::test_build_change_report_includes_reason_for_every_edit` — pass two `BlockEditResult`s, assert the report has one entry per edit with `reason` populated and `word_diff` non-empty when text changed.
- [ ] **Step 3:** Run both; expect FAIL.
- [ ] **Step 4:** Implement `build_word_diff` using `difflib.SequenceMatcher` over word-tokenized strings (split on whitespace, keep punctuation attached), mapping opcodes to `DiffToken`s.
- [ ] **Step 5:** Implement `build_change_report` mapping each edit through `build_word_diff`.
- [ ] **Step 6:** Run both; expect PASS.
- [ ] **Step 7: Commit**
  ```bash
  git add backend/app/diffing backend/tests/diffing
  git commit -m "feat: add word-level diff engine and change explanation report"
  ```

### Task 18: Pipeline orchestrator (ties Phases 1-4 together end-to-end)

**Files:**
- Create: `backend/app/pipeline/orchestrator.py`, `backend/tests/pipeline/test_orchestrator.py`

**Interfaces:**
- Consumes: everything above — `ResumeJSON`, `analyze_jd`, `rank_sections`, `edit_block`, `validate_edit`/`validate_resume`, `reassemble`, `compile_tex`, `build_change_report`.
- Produces: `run_tailoring(resume_version: ResumeVersion, jd_text: str, intensity: str, locked_block_ids: set[str], deps: PipelineDeps) -> TailoringResult` (`TailoringResult = {new_resume_json, patched_tex, pdf_bytes, change_report, rejected_edits: list[str]}`), implementing spec steps 1–11.

- [ ] **Step 1:** Write `test_orchestrator.py::test_run_tailoring_end_to_end_with_fakes` — wire `FakeLLMClient` (deterministic canned responses per block) and `FakeEmbeddingClient`, run the full pipeline against the fixture resume + a short fake JD, assert: `new_resume_json` differs only in the edited blocks vs original, `patched_tex` compiles successfully (`pdf_bytes[:4] == b"%PDF"` — run inside container), `change_report` has one entry per accepted edit, contact/education/certifications sections are byte-identical to the original.
- [ ] **Step 2:** Write `test_orchestrator.py::test_run_tailoring_rejects_and_reports_fabricated_edit` — `FakeLLMClient` returns a response introducing a new technology for one block; assert that block ends up in `rejected_edits` and its text in `new_resume_json` equals the original (unchanged), while other accepted edits still applied.
- [ ] **Step 3:** Write `test_orchestrator.py::test_run_tailoring_skips_locked_blocks` — pass a `locked_block_ids` set covering one bullet, assert it's untouched and not present in `change_report`.
- [ ] **Step 4:** Run all three; expect FAIL.
- [ ] **Step 5:** Implement `orchestrator.py::run_tailoring` following spec steps: parse (already done upstream, receives `ResumeJSON`) → `analyze_jd` → `rank_sections` (used to prioritize which blocks get edited first / logged, all eligible non-locked blocks are still processed) → for each eligible `TextBlock` not locked: `edit_block` → `validate_edit`; on pass, stage the edit, on fail add to `rejected_edits` and keep original → after all blocks processed, build candidate `new_resume_json` with staged edits applied → `validate_resume(original, candidate)`; if this fails, discard **all** staged edits for this run and return `TailoringResult` with empty `change_report` and a top-level `rejected_edits` entry `"resume-level validation failed: <reason>"` → `reassemble` → `compile_tex` → `build_change_report` on accepted edits only.
- [ ] **Step 6:** Run all three tests; expect PASS (compile-dependent parts run in container).
- [ ] **Step 7: Commit**
  ```bash
  git add backend/app/pipeline backend/tests/pipeline
  git commit -m "feat: add end-to-end tailoring pipeline orchestrator"
  ```

### Task 19: Tailoring API + persistence of runs/versions

**Files:**
- Create: `backend/app/pipeline/routes.py`
- Modify: `backend/app/resumes/service.py` (add `create_version_from_pipeline_result`)
- Test: `backend/tests/pipeline/test_routes.py`

**Interfaces:**
- Produces: `POST /resumes/{version_id}/tailor {jd_text|jd_file, company?, recruiter_name?, hiring_manager_name?, intensity, locked_block_ids} -> {run_id}`, `GET /runs/{run_id}` -> `{status, new_version_id?, change_report?, rejected_edits?}`.

- [ ] **Step 1:** Write `test_routes.py::test_tailor_endpoint_creates_run_and_new_version` — authenticated client, upload a resume, POST `/resumes/{id}/tailor` with a short JD and `FakeLLMClient` injected via dependency override; poll `GET /runs/{run_id}` (synchronous for MVP — no background queue) until `status == "completed"`; assert `new_version_id` is a new `ResumeVersion` row and its `version_number` is the previous max + 1.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement the route: load `ResumeVersion` + parse to `ResumeJSON` (cache `json_snapshot` on the model to avoid re-parsing), call `run_tailoring`, persist a new `ResumeVersion` (patched tex + pdf in storage), a `TailoringRun` row, and `Report` rows for `diff`/`change_report` (the ATS/quality/linkedin reports are added in Phase 5 tasks 20–22 and inserted here too once those tasks land — this task creates the `Report` insertion helper `save_report(run_id, kind, payload)` used by all of them).
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5: Commit**
  ```bash
  git add backend/app/pipeline/routes.py backend/app/resumes/service.py backend/tests/pipeline/test_routes.py
  git commit -m "feat: add tailoring run API endpoint"
  ```

---

## Phase 5 — ATS Report, LinkedIn Message, Downloads, UI Polish

### Task 20: ATS Report

**Files:**
- Create: `backend/app/ats/report.py`, `backend/tests/ats/test_report.py`

**Interfaces:**
- Consumes: `ResumeJSON` (updated), `JDAnalysis`.
- Produces: `generate_ats_report(resume: ResumeJSON, jd: JDAnalysis) -> ATSReport` (`ATSReport = {score: int, keyword_coverage: dict[str, bool], missing_keywords: list[str], strengths: list[str], weaknesses: list[str], suggestions: list[str]}`).

- [ ] **Step 1:** Write `test_report.py::test_generate_ats_report_flags_missing_keywords` — `jd.ats_keywords = ["Kubernetes", "Python", "CI/CD"]`, resume text contains "Python" only; assert `missing_keywords == ["Kubernetes", "CI/CD"]` and `keyword_coverage == {"Kubernetes": False, "Python": True, "CI/CD": False}`.
- [ ] **Step 2:** Write `test_report.py::test_suggestions_never_ask_to_invent_experience` — assert every string in `suggestions` is drawn from a fixed template set that only ever proposes wording/keyword-placement changes (e.g. `"Consider naturally incorporating '{kw}' if you have relevant experience with it"`), never `"add experience with X"`.
- [ ] **Step 3:** Run both; expect FAIL.
- [ ] **Step 4:** Implement `generate_ats_report`: case-insensitive substring/keyword match across all block text for coverage, `score = round(100 * covered / total_keywords)` blended with the quality report's `overall_score` (weighted average, e.g. 70% keyword coverage / 30% quality), strengths from covered high-priority keywords, weaknesses/suggestions templated off `missing_keywords` using the safe template from Step 2.
- [ ] **Step 5:** Run both; expect PASS.
- [ ] **Step 6: Commit**
  ```bash
  git add backend/app/ats backend/tests/ats
  git commit -m "feat: add ATS report generator"
  ```

### Task 21: LinkedIn recruiter message generator

**Files:**
- Create: `backend/app/linkedin/message.py`, `backend/tests/linkedin/test_message.py`

**Interfaces:**
- Consumes: `ResumeJSON`, `JDAnalysis`, `company`/`recruiter_name`/`hiring_manager_name` (optional), `LLMClient`.
- Produces: `generate_linkedin_message(resume, jd, company, recruiter_name, llm) -> str`.

- [ ] **Step 1:** Write `test_message.py::test_message_length_within_bounds` — `FakeLLMClient` returns a canned ~90-word message; assert `60 <= word_count <= 120`.
- [ ] **Step 2:** Write `test_message.py::test_message_never_directly_requests_referral` — assert the output doesn't match a phrase blocklist (`"refer me"`, `"can you refer"`, `"put in a good word"`, `"submit my resume for"`).
- [ ] **Step 3:** Write `test_message.py::test_generator_retries_if_length_out_of_bounds` — `FakeLLMClient` first returns a 20-word message, then a valid one; assert the final returned message is the valid one and `llm.call_count == 2`.
- [ ] **Step 4:** Run all three; expect FAIL.
- [ ] **Step 5:** Implement `message.py`: prompt instructs 60–120 words, professional/friendly/confident tone, personalize with company/recruiter name if provided, explicitly forbid asking for a referral; after generation, word-count-check and blocklist-check the response, retry once (regenerate) if either check fails, otherwise trim/flag.
- [ ] **Step 6:** Run all three; expect PASS.
- [ ] **Step 7: Commit**
  ```bash
  git add backend/app/linkedin backend/tests/linkedin
  git commit -m "feat: add LinkedIn recruiter message generator"
  ```

### Task 22: Wire ATS/LinkedIn reports into the pipeline + download endpoints

**Files:**
- Modify: `backend/app/pipeline/orchestrator.py` (call `generate_ats_report`, `generate_linkedin_message` after successful compile), `backend/app/pipeline/routes.py`
- Create: `backend/app/reports/routes.py`, `backend/tests/reports/test_downloads.py`

**Interfaces:**
- Produces: `GET /runs/{run_id}/download/{artifact}` where `artifact` ∈ `{tex, pdf, ats_report, quality_report, diff_report, linkedin_message}`, each returning the appropriate content type (`text/x-tex`, `application/pdf`, `application/json` for reports, `text/plain` for the message).

- [ ] **Step 1:** Write `test_downloads.py::test_download_all_six_artifacts_for_completed_run` — run the full pipeline via the Task 19 endpoint with fakes, then GET each of the six download URLs, assert 200 and correct `Content-Type` for each.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Extend `orchestrator.py::run_tailoring` to also return `ats_report` and `linkedin_message` in `TailoringResult`; extend the Task 19 route to persist these via `save_report`.
- [ ] **Step 4:** Implement `reports/routes.py` reading the appropriate `Report`/`ResumeVersion` row by `run_id` + `artifact` and streaming it back with the right media type.
- [ ] **Step 5:** Run; expect PASS.
- [ ] **Step 6: Commit**
  ```bash
  git add backend/app/pipeline backend/app/reports backend/tests/reports
  git commit -m "feat: wire ATS report and LinkedIn message into pipeline and add downloads"
  ```

### Task 23: Frontend — auth, dashboard, upload

**Files:**
- Create: `frontend/src/app/(auth)/login/page.tsx`, `frontend/src/app/(auth)/signup/page.tsx`, `frontend/src/app/dashboard/page.tsx`, `frontend/src/components/ResumeUpload.tsx`, `frontend/src/lib/api.ts`
- Test: `frontend/tests/dashboard.spec.ts` (Playwright)

**Interfaces:**
- Produces: `lib/api.ts` typed client: `login()`, `signup()`, `listResumes()`, `uploadResume(file, name)`, storing JWT in an httpOnly-cookie-backed session (Next.js route handler proxying to FastAPI, or `localStorage` for MVP simplicity with a note to harden later).

- [ ] **Step 1:** Write `frontend/tests/dashboard.spec.ts::"user can sign up, log in, and upload a resume"` (Playwright, against a running dev stack) — fills signup form, expects redirect to dashboard, uploads the fixture `.tex`, expects it to appear in the resume list.
- [ ] **Step 2:** Run `npx playwright test dashboard.spec.ts`; expect FAIL (pages don't exist).
- [ ] **Step 3:** Implement `lib/api.ts` with `fetch`-based typed functions matching the backend routes from Tasks 3–5.
- [ ] **Step 4:** Implement `login`/`signup` pages (form + `lib/api.ts` calls + redirect on success) and `dashboard/page.tsx` (server component fetching `listResumes`, rendering `ResumeUpload` + a list/table).
- [ ] **Step 5:** Implement `ResumeUpload.tsx` (file input restricted to `.tex`, name field, submit calling `uploadResume`).
- [ ] **Step 6:** Run the Playwright test against `docker compose up`; expect PASS.
- [ ] **Step 7: Commit**
  ```bash
  git add frontend/src/app/\(auth\) frontend/src/app/dashboard frontend/src/components/ResumeUpload.tsx frontend/src/lib/api.ts frontend/tests/dashboard.spec.ts
  git commit -m "feat: add frontend auth flow, dashboard, and resume upload"
  ```

### Task 24: Frontend — JD input, intensity, section locks, run trigger

**Files:**
- Create: `frontend/src/app/tailor/[versionId]/page.tsx`, `frontend/src/components/JDInput.tsx`, `frontend/src/components/SectionLockPanel.tsx`
- Test: `frontend/tests/tailor.spec.ts`

**Interfaces:**
- Consumes: `lib/api.ts` additions — `getResumeJson(versionId)`, `startTailoring(versionId, payload)`, `getRun(runId)`.

- [ ] **Step 1:** Write `frontend/tests/tailor.spec.ts::"user configures JD, locks a section, and starts a run"` — navigates to `/tailor/[versionId]`, pastes JD text, toggles a lock checkbox on one section, selects "Aggressive" intensity, submits, expects navigation to the review page once the run completes.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Add `getResumeJson`/`startTailoring`/`getRun` to `lib/api.ts`.
- [ ] **Step 4:** Implement `JDInput.tsx` (tabs for paste/PDF/DOCX/TXT upload + optional company/recruiter/hiring-manager fields).
- [ ] **Step 5:** Implement `SectionLockPanel.tsx` (renders sections/blocks from `getResumeJson`, checkbox per section and per bullet, feeding `locked_block_ids`).
- [ ] **Step 6:** Implement `tailor/[versionId]/page.tsx` composing the two components, an intensity `<select>`, and a submit handler that polls `getRun` until `status !== "pending"` then routes to `/tailor/[runId]/review`.
- [ ] **Step 7:** Run; expect PASS.
- [ ] **Step 8: Commit**
  ```bash
  git add frontend/src/app/tailor/\[versionId\] frontend/src/components/JDInput.tsx frontend/src/components/SectionLockPanel.tsx frontend/tests/tailor.spec.ts
  git commit -m "feat: add JD input, intensity, and section-lock UI"
  ```

### Task 25: Frontend — diff viewer, change explanations, ATS/quality reports, LinkedIn message, downloads

**Files:**
- Create: `frontend/src/app/tailor/[runId]/review/page.tsx`, `frontend/src/components/DiffViewer.tsx`, `frontend/src/components/ChangeExplanationCard.tsx`, `frontend/src/components/ATSReportPanel.tsx`, `frontend/src/components/QualityReportPanel.tsx`, `frontend/src/components/LinkedInMessageCard.tsx`
- Test: `frontend/tests/review.spec.ts`

**Interfaces:**
- Consumes: `GET /runs/{run_id}` payload (change_report, ats_report, quality_report, linkedin_message), download URLs from Task 22.

- [ ] **Step 1:** Write `frontend/tests/review.spec.ts::"user reviews diffs, reports, and downloads all artifacts"` — loads the review page for a completed run fixture, asserts diff highlights render (inserted/deleted spans have distinct test-ids), each change card shows Original/Updated/Reason, ATS score and missing keywords render, LinkedIn message renders with a word count in [60,120], and all six download links are present and point to the correct URLs.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement `DiffViewer.tsx` rendering `DiffToken[]` with `<ins>`/`<del>` styling (Tailwind: green bg for insert, red strike for delete).
- [ ] **Step 4:** Implement `ChangeExplanationCard.tsx` (Original/Updated/Reason layout, one per accepted edit; also render a distinct "rejected" badge for entries in `rejected_edits`).
- [ ] **Step 5:** Implement `ATSReportPanel.tsx`, `QualityReportPanel.tsx`, `LinkedInMessageCard.tsx` (score badges, keyword chips, message text with copy-to-clipboard).
- [ ] **Step 6:** Implement `review/page.tsx` composing all of the above plus a downloads section (six `<a href>` links to the Task 22 endpoints).
- [ ] **Step 7:** Run; expect PASS.
- [ ] **Step 8: Commit**
  ```bash
  git add frontend/src/app/tailor/\[runId\] frontend/src/components/DiffViewer.tsx frontend/src/components/ChangeExplanationCard.tsx frontend/src/components/ATSReportPanel.tsx frontend/src/components/QualityReportPanel.tsx frontend/src/components/LinkedInMessageCard.tsx frontend/tests/review.spec.ts
  git commit -m "feat: add diff viewer, change explanations, reports, and downloads UI"
  ```

### Task 26: Version comparison view

**Files:**
- Create: `frontend/src/app/resumes/[id]/page.tsx`
- Modify: `backend/app/resumes/routes.py` (add `GET /resumes/{id}/versions/{v1}/compare/{v2}` reusing `diff_engine` on full section text)
- Test: `backend/tests/resumes/test_compare.py`, `frontend/tests/versions.spec.ts`

**Interfaces:**
- Produces: `GET /resumes/{id}/versions/{v1}/compare/{v2} -> {sections: [{name, word_diff}]}`.

- [ ] **Step 1:** Write `backend/tests/resumes/test_compare.py::test_compare_two_versions_returns_section_diffs` — two versions differing in one bullet, assert the response's diff for that section is non-empty and other sections are empty diffs (all `equal` tokens).
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement the compare route reusing `build_word_diff` per matching section name.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Write `frontend/tests/versions.spec.ts::"user views version history and compares two versions"` — navigates to `/resumes/[id]`, sees a version list, selects two versions, sees the diff render.
- [ ] **Step 6:** Implement `resumes/[id]/page.tsx` (version list + restore button wired to Task 5's restore endpoint + a compare picker reusing `DiffViewer`).
- [ ] **Step 7:** Run; expect PASS.
- [ ] **Step 8: Commit**
  ```bash
  git add backend/app/resumes/routes.py backend/tests/resumes/test_compare.py frontend/src/app/resumes/\[id\] frontend/tests/versions.spec.ts
  git commit -m "feat: add version history comparison view"
  ```

### Task 27: End-to-end smoke test and Docker Compose production profile

**Files:**
- Create: `backend/tests/e2e/test_full_flow.py`
- Modify: `docker-compose.yml` (add healthchecks, restart policies)

**Interfaces:**
- None new — validates the whole system.

- [ ] **Step 1:** Write `backend/tests/e2e/test_full_flow.py::test_signup_upload_tailor_download_full_flow` — using `TestClient` against the real app (with a `FakeLLMClient`/`FakeEmbeddingClient` dependency override, but **real** `pdflatex` — run inside the container): signup → upload fixture resume → POST tailor with a fixture JD → poll run to completion → download all six artifacts → assert PDF magic bytes, non-empty reports, and that `raw` sections outside edits are unchanged versus the originally uploaded `.tex`.
- [ ] **Step 2:** Run inside the backend container; expect FAIL until all prior tasks are wired; fix any integration gaps found (this is the acceptance test for the whole MVP — the "Definition of Done" in the spec).
- [ ] **Step 3:** Run again; expect PASS.
- [ ] **Step 4:** Add healthchecks (`pg_isready`, `/health`) and `restart: unless-stopped` to `docker-compose.yml`; verify `docker compose up` brings the stack up clean from a cold volume.
- [ ] **Step 5: Commit**
  ```bash
  git add backend/tests/e2e docker-compose.yml
  git commit -m "test: add end-to-end smoke test covering the full MVP flow"
  ```

---

## Self-Review Notes

- **Spec coverage:** Inputs/Outputs (Tasks 4, 11, 22), Never fabricate / Preserve info / Preserve formatting (Tasks 8, 15, 16, 18), Resume Architecture — 3 representations (Tasks 6–9, 13), Pipeline steps 1–11 (Task 18), Small Batch Editing Rules (Task 15), Quality Analyzer (Task 10), Tailoring allowed/forbidden (Tasks 15–16), Validation (Task 16), Diff Viewer (Tasks 17, 25), Change Explanation Engine (Tasks 17, 25), ATS Report (Task 20), Version History (Tasks 5, 26), Tailoring Intensity (Task 15), LinkedIn Message (Task 21), Locking (Tasks 15, 18, 24), Tech Stack (all), Roadmap Phases 1–5 (task groupings match), Definition of Done (Task 27).
- **Placeholder scan:** all steps include concrete file paths, function signatures, or literal test/prompt text; no "TBD"/"add validation" placeholders remain.
- **Type consistency:** `TextBlock`, `ResumeJSON`, `BlockEditResult`, `ValidationResult`, `JDAnalysis`, `DiffToken`, `ATSReport` are defined once (File Structure interfaces + Task 6/7/12/15/16/17/20) and referenced identically by name in every later task.

---

## Notes on Sequencing and Risk

- Phase 2 (LaTeX round-trip) is the highest-risk area — the tokenizer/parser/reassembler round-trip invariant (Task 6 Step 1, Task 8 Step 1) must hold before any editing work is trustworthy. Do not proceed to Phase 4 until Task 9's compiler test passes inside the Docker image.
- `pdflatex`-dependent tests only run inside the backend container; local host runs without a TeX distribution should skip `@pytest.mark.requires_latex`.
- The `FakeLLMClient`/`FakeEmbeddingClient` test doubles introduced in Tasks 12/13/15 should live in a shared `backend/tests/fakes.py` to avoid duplication — create this file when Task 12 first needs it.
- MVP intentionally runs tailoring synchronously in the request/response cycle (Task 19); if resumes are large or LLM calls slow, swap in a background task queue (Celery/RQ) as a follow-up — out of scope for this plan per the spec's Out of Scope list (no infra beyond Docker Compose specified).
