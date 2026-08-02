"""The project's acceptance test (spec "Definition of Done"): one user
journey, end to end, against the real application.

signup -> upload the fixture ``.tex`` master resume -> POST a job
description to ``/resumes/{version_id}/tailor`` -> poll ``/runs/{run_id}``
to completion -> download all six output artifacts -> assert the PDF is a
real PDF, the reports are non-empty and well-shaped, and every part of the
resume the run did *not* edit is byte-for-byte identical to what was
uploaded.

What is faked and what is not
-----------------------------
Only the two outbound network dependencies are faked --
``LLMClient``/``EmbeddingClient``, swapped in via
``app.dependency_overrides`` exactly as ``tests/pipeline/test_routes.py``
and ``tests/reports/test_downloads.py`` already do. Everything else runs
for real: auth, upload, storage, the LaTeX tokenizer/parser/reassembler,
validation, the ATS/quality/diff analyzers, the DB writes, the download
routes -- and, crucially, ``pdflatex`` itself. ``compile_tex`` is **not**
mocked here; the ``%PDF`` assertion below is only meaningful if a real TeX
distribution actually rendered the tailored source, which is why this test
carries ``@pytest.mark.requires_latex`` and only passes inside the backend
Docker image (see ``backend/Dockerfile``'s texlive packages). On a host
without ``pdflatex`` it is skipped by the project's standard
``pytest -m "not requires_latex"`` invocation.

Why exactly one block is edited
-------------------------------
The "nothing outside the edits changed" assertion is only meaningful if
*something* changed: the pre-existing fakes echo every block back
unchanged, so any implementation -- including one that ignores the JD
entirely -- trivially satisfies it. This test instead drives one real,
targeted edit and holds the rest of the document as a control group whose
bytes must survive the round trip untouched. Two mechanisms combine to do
that deterministically:

* The fake LLM rewrites one specific bullet, using only words already
  present in that bullet, so the rewrite survives the fabrication
  validator on its own merits rather than by any test-only bypass.
* Every *other* block is passed to the tailor endpoint as locked, so the
  pipeline never sends it to the LLM at all. This is not just
  belt-and-braces: an echo fake cannot express "no change" reliably,
  because ``edit_block`` shows the LLM the *unescaped* block text
  (``40\\%`` -> ``40%``), so echoing that back reads as an edit whose
  reassembly happens to round-trip to the same bytes -- and for the math
  bullet (``$O(n \\log n)$``) it reads as a fabricated ``log`` term and is
  rejected outright. Locking sidesteps that fake-fidelity noise entirely
  and exercises the spec's locking feature at the same time.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base, get_db
from app.embeddings.client import EmbeddingClient
from app.latex.json_model import ResumeJSON, to_resume_json
from app.latex.parser import parse_tex
from app.llm.client import LLMClient
from app.main import app
from app.pipeline.routes import get_embedding_client_dependency, get_llm_client_dependency
from app.resumes.storage import LocalStorage, get_storage

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_resume.tex"

JD_TEXT = (
    "Senior Backend Engineer. You will own distributed services, reduce "
    "latency, and drive migrations of data pipelines."
)

JD_JSON = json.dumps(
    {
        "skills": ["Python", "distributed systems"],
        "technologies": ["Python", "FastAPI", "PostgreSQL"],
        "responsibilities": ["own distributed services", "drive migrations"],
        "seniority": "Senior",
        "ats_keywords": ["distributed", "latency", "migration"],
    }
)

# The one block this run rewrites, and its rewrite. Every word of the
# rewrite already appears in the original bullet (it is a reordering/
# trimming, not new material), so `validate_edit` accepts it on its own
# merits -- no test-only bypass of the fabrication guardrail.
_TARGET_BLOCK_ID = "Experience[0].blocks[1]"
_TARGET_ORIGINAL = (
    "Designed and shipped a distributed job-scheduling service handling "
    "2M+ tasks/day."
)
_TARGET_UPDATED = (
    "Shipped a distributed job-scheduling service handling 2M+ tasks/day."
)
_EDIT_REASON = "Leads with the distributed-systems scope the JD asks for."

_LINKEDIN_MESSAGE = (
    "Hi! I've been following your team's work on distributed backend "
    "systems and wanted to reach out directly. In my current role I've "
    "focused on reducing p95 latency and driving large-scale data pipeline "
    "migrations, which lines up closely with what this role is about. I'd "
    "love the chance to talk about how my experience with distributed "
    "systems and backend services could contribute to your team. Thank you "
    "for your time, and I hope we can connect soon to discuss the role "
    "further and see if there's a good mutual fit."
)


class FakeLLMClient:
    """Answers all three prompt shapes the pipeline issues: the JD
    analyzer, the LinkedIn outreach generator, and per-block editing."""

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        if "job description analyzer" in system:
            return JD_JSON
        if "LinkedIn outreach message" in system:
            return _LINKEDIN_MESSAGE

        marker = "Current text of this resume block (kind:"
        start = user.index(marker)
        start = user.index("):\n", start) + len("):\n")
        end = user.index("\n\nJob description analysis:", start)
        current_text = user[start:end]

        if current_text.strip() == _TARGET_ORIGINAL:
            return json.dumps({"updated_text": _TARGET_UPDATED, "reason": _EDIT_REASON})
        return json.dumps({"updated_text": current_text, "reason": "No change needed."})


class FakeEmbeddingClient:
    """Deterministic ``EmbeddingClient``: a crude bag-of-characters vector."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [
            [float(text.lower().count(c)) for c in "abcdefghijklmnopqrstuvwxyz"]
            for text in texts
        ]


@pytest.fixture()
def storage_dir(tmp_path: Path) -> Path:
    return tmp_path / "resumes"


@pytest.fixture()
def session_factory(storage_dir: Path):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(engine)
    return TestingSessionLocal


@pytest.fixture()
def client(storage_dir: Path, session_factory) -> TestClient:
    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    def override_get_storage():
        return LocalStorage(base_dir=storage_dir)

    def override_get_llm_client() -> LLMClient:
        return FakeLLMClient()

    def override_get_embedding_client() -> EmbeddingClient:
        return FakeEmbeddingClient()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_storage] = override_get_storage
    app.dependency_overrides[get_llm_client_dependency] = override_get_llm_client
    app.dependency_overrides[get_embedding_client_dependency] = override_get_embedding_client
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _blocks_by_id(tex: str) -> dict[str, str]:
    """``{block_id: raw block text}`` for every block in ``tex``.

    Block ids are derived from section name + position (Task 7's
    ``section_block_id``), so ids are stable across a re-parse of the
    tailored document as long as the run only changed block *text*.
    """
    resume: ResumeJSON = to_resume_json(parse_tex(tex), tex)
    return {
        block.id: block.text for section in resume.sections for block in section.blocks
    }


def _preamble(tex: str) -> str:
    """Everything before the first ``\\section*`` -- documentclass, packages,
    custom macros, ``\\begin{document}`` and the ``\\contact`` line."""
    return tex[: tex.index("\\section*")]


def _run_full_flow(client: TestClient) -> tuple[dict, str, str]:
    """signup -> upload -> tailor -> poll to completion.

    Returns ``(headers, run_id, original_tex)``. Factored out of the test
    body so the journey and its assertions read separately.
    """
    signup = client.post(
        "/auth/signup",
        json={"email": "jane@example.com", "password": "correct-horse-battery-staple"},
    )
    assert signup.status_code == 201, signup.text
    headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}

    original_tex = FIXTURE_PATH.read_text(encoding="utf-8")
    upload = client.post(
        "/resumes",
        headers=headers,
        data={"name": "My Resume"},
        files={"file": ("sample_resume.tex", original_tex.encode("utf-8"), "application/x-tex")},
    )
    assert upload.status_code == 201, upload.text
    master_resume_id = upload.json()["master_resume_id"]

    versions = client.get(f"/resumes/{master_resume_id}/versions", headers=headers)
    assert versions.status_code == 200, versions.text
    version_id = versions.json()[0]["id"]

    # Lock every block but the one the fake LLM rewrites -- see the module
    # docstring for why.
    original_block_ids = _blocks_by_id(original_tex)
    assert _TARGET_BLOCK_ID in original_block_ids, sorted(original_block_ids)
    locked = ",".join(sorted(set(original_block_ids) - {_TARGET_BLOCK_ID}))

    tailor = client.post(
        f"/resumes/{version_id}/tailor",
        headers=headers,
        data={
            "jd_text": JD_TEXT,
            "intensity": "balanced",
            "locked_block_ids": locked,
            "company": "Acme Corp",
            "recruiter_name": "Sam Recruiter",
        },
    )
    assert tailor.status_code == 201, tailor.text
    run_id = tailor.json()["run_id"]

    # Tailoring is synchronous for MVP, so the run is already complete by
    # the first poll -- poll in a loop anyway so this journey still holds if
    # a background queue is introduced later.
    run_payload = None
    for _ in range(5):
        run_response = client.get(f"/runs/{run_id}", headers=headers)
        assert run_response.status_code == 200, run_response.text
        run_payload = run_response.json()
        if run_payload["status"] == "complete":
            break
    assert run_payload is not None
    assert run_payload["status"] == "complete", run_payload

    return headers, run_id, original_tex


@pytest.mark.requires_latex
def test_signup_upload_tailor_download_full_flow(client: TestClient) -> None:
    """The whole MVP in one pass, with a real ``pdflatex`` compile."""
    headers, run_id, original_tex = _run_full_flow(client)

    run_payload = client.get(f"/runs/{run_id}", headers=headers).json()
    assert run_payload["new_version_id"], run_payload
    change_report = run_payload["change_report"]
    assert change_report, "the run produced no edits at all"
    assert run_payload["rejected_edits"] == [], run_payload["rejected_edits"]

    edited = {entry["block_id"]: entry for entry in change_report}
    assert set(edited) == {_TARGET_BLOCK_ID}, sorted(edited)
    assert edited[_TARGET_BLOCK_ID]["updated"] == _TARGET_UPDATED
    assert edited[_TARGET_BLOCK_ID]["original"] == _TARGET_ORIGINAL

    # --- all six artifacts download, with the right media type ---------
    expected_media_types = {
        "tex": "text/x-tex",
        "pdf": "application/pdf",
        "ats_report": "application/json",
        "quality_report": "application/json",
        "diff_report": "application/json",
        "linkedin_message": "text/plain",
    }
    responses = {}
    for artifact, media_type in expected_media_types.items():
        response = client.get(f"/runs/{run_id}/download/{artifact}", headers=headers)
        assert response.status_code == 200, (artifact, response.text)
        assert response.headers["content-type"].startswith(media_type), (
            artifact,
            response.headers["content-type"],
        )
        assert len(response.content) > 0, artifact
        responses[artifact] = response

    # --- the PDF is a real PDF -----------------------------------------
    pdf_bytes = responses["pdf"].content
    assert pdf_bytes[:4] == b"%PDF", pdf_bytes[:16]

    # --- the reports are non-empty and well-shaped ----------------------
    ats_payload = responses["ats_report"].json()
    assert "score" in ats_payload
    assert "keyword_coverage" in ats_payload
    assert ats_payload["keyword_coverage"], ats_payload

    quality_payload = responses["quality_report"].json()
    assert "overall_score" in quality_payload
    assert "findings" in quality_payload

    diff_payload = responses["diff_report"].json()
    assert diff_payload["change_report"], diff_payload
    assert diff_payload["rejected_edits"] == []
    assert all(entry["word_diff"] for entry in diff_payload["change_report"])

    assert responses["linkedin_message"].text.strip() == _LINKEDIN_MESSAGE

    # --- nothing outside the edits changed ------------------------------
    tailored_tex = responses["tex"].text
    assert tailored_tex != original_tex, "the tailored .tex is byte-identical to the upload"

    # Preamble (documentclass, packages, custom macros, contact line) is
    # untouched: the reassembler only ever splices into edited block spans.
    assert _preamble(tailored_tex) == _preamble(original_tex)

    original_blocks = _blocks_by_id(original_tex)
    tailored_blocks = _blocks_by_id(tailored_tex)
    assert set(tailored_blocks) == set(original_blocks), "block structure changed"

    for block_id, original_text in original_blocks.items():
        if block_id in edited:
            assert tailored_blocks[block_id] != original_text, block_id
        else:
            assert tailored_blocks[block_id] == original_text, block_id

    # And the never-editable sections in particular survive verbatim.
    assert "B.S. in Computer Science, State University" in tailored_tex
    assert "Python, FastAPI, SQLAlchemy, PostgreSQL, Docker, AWS" in tailored_tex
    assert "\\contact{Jane Doe}{jane.doe@example.com}" in tailored_tex
