"""Tests for ``GET /runs/{run_id}/download/{artifact}``: the six output
artifacts a completed tailoring run can produce (``tex``/``pdf``/
``ats_report``/``quality_report``/``diff_report``/``linkedin_message``).

Fixtures/fakes mirror ``tests/pipeline/test_routes.py`` exactly (same
``FakeLLMClient``/``FakeEmbeddingClient``, same in-memory SQLite +
``LocalStorage`` override wiring) so the full Task 19 pipeline runs for
real and produces a genuinely completed run to download from, rather than
hand-constructing DB rows that might not match what the real pipeline
writes.

Only the ``pdf`` artifact requires ``pdflatex`` to have actually compiled the
tailored resume -- like every other PDF-dependent assertion in this project
(see ``tests/pipeline/test_orchestrator.py``'s
``test_run_tailoring_end_to_end_produces_a_pdf``), the full six-artifact
test is marked ``requires_latex`` and is skipped by the project's standard
``pytest -m "not requires_latex"`` invocation in environments without a TeX
distribution on PATH. ``ats_report``/``quality_report`` are pure heuristics
over ``new_resume_json`` and no longer depend on a successful compile (Fix
Round 1), and ``diff_report`` never did, so each of those three has its own
dedicated test below that runs in the normal (non-``requires_latex``) suite.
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
    """Same behavior as ``tests/pipeline/test_routes.py``'s fake: answers
    the JD analyzer, echoes back the block's unescaped current text as
    `updated_text` for block-edit requests (not always byte-identical to the
    original raw LaTeX -- see that fake's docstring for why), and returns a
    canned, valid (60-120 word, no referral-ask) message for the LinkedIn
    generator's prompt."""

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
        return json.dumps({"updated_text": current_text, "reason": "No change needed."})


class FakeEmbeddingClient:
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


def _signup_and_get_token(client: TestClient, email: str = "jane@example.com") -> str:
    password = "correct-horse-battery-staple"
    response = client.post("/auth/signup", json={"email": email, "password": password})
    assert response.status_code == 201
    return response.json()["access_token"]


def _upload_and_tailor(client: TestClient, headers: dict) -> str:
    """Uploads the fixture resume and runs a real tailoring run against it
    (via fakes), returning the completed run's id."""
    upload_response = client.post(
        "/resumes",
        headers=headers,
        data={"name": "My Resume"},
        files={
            "file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")
        },
    )
    assert upload_response.status_code == 201, upload_response.text
    master_resume_id = upload_response.json()["master_resume_id"]

    versions_response = client.get(
        f"/resumes/{master_resume_id}/versions", headers=headers
    )
    version_id = versions_response.json()[0]["id"]

    tailor_response = client.post(
        f"/resumes/{version_id}/tailor",
        headers=headers,
        data={
            "jd_text": JD_TEXT,
            "intensity": "balanced",
            "locked_block_ids": "",
            "company": "Acme Corp",
            "recruiter_name": "Sam Recruiter",
        },
    )
    assert tailor_response.status_code == 201, tailor_response.text
    run_id = tailor_response.json()["run_id"]

    run_response = None
    for _ in range(5):
        run_response = client.get(f"/runs/{run_id}", headers=headers)
        assert run_response.status_code == 200, run_response.text
        if run_response.json()["status"] == "complete":
            break
    assert run_response is not None
    assert run_response.json()["status"] == "complete", run_response.text

    return run_id


@pytest.mark.requires_latex
def test_download_all_six_artifacts_for_completed_run(client: TestClient) -> None:
    """All six artifacts download with 200 and the right Content-Type, for
    a run whose compile actually succeeded (hence ``requires_latex``: the
    ``pdf``/``ats_report``/``quality_report``/``linkedin_message``
    artifacts are only produced when ``compiled.success`` is true)."""
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    run_id = _upload_and_tailor(client, headers)

    expectations = {
        "tex": "text/x-tex",
        "pdf": "application/pdf",
        "ats_report": "application/json",
        "quality_report": "application/json",
        "diff_report": "application/json",
        "linkedin_message": "text/plain",
    }

    for artifact, expected_content_type in expectations.items():
        response = client.get(f"/runs/{run_id}/download/{artifact}", headers=headers)
        assert response.status_code == 200, (artifact, response.text)
        assert response.headers["content-type"].startswith(expected_content_type), (
            artifact,
            response.headers["content-type"],
        )
        assert len(response.content) > 0

    pdf_response = client.get(f"/runs/{run_id}/download/pdf", headers=headers)
    assert pdf_response.content[:4] == b"%PDF"

    ats_payload = client.get(
        f"/runs/{run_id}/download/ats_report", headers=headers
    ).json()
    assert "score" in ats_payload
    assert "keyword_coverage" in ats_payload

    quality_payload = client.get(
        f"/runs/{run_id}/download/quality_report", headers=headers
    ).json()
    assert "overall_score" in quality_payload
    assert "findings" in quality_payload

    diff_payload = client.get(
        f"/runs/{run_id}/download/diff_report", headers=headers
    ).json()
    assert "change_report" in diff_payload

    linkedin_response = client.get(
        f"/runs/{run_id}/download/linkedin_message", headers=headers
    )
    assert linkedin_response.text == _LINKEDIN_MESSAGE


def test_download_requires_ownership(client: TestClient) -> None:
    """A run belonging to another user 404s for every artifact, never
    403/200 -- this project's established convention. Uses ``tex`` since
    it, unlike ``pdf``, does not require a real ``pdflatex`` on PATH."""
    owner_token = _signup_and_get_token(client, email="owner@example.com")
    other_token = _signup_and_get_token(client, email="other@example.com")
    owner_headers = {"Authorization": f"Bearer {owner_token}"}
    other_headers = {"Authorization": f"Bearer {other_token}"}

    run_id = _upload_and_tailor(client, owner_headers)

    response = client.get(f"/runs/{run_id}/download/tex", headers=other_headers)
    assert response.status_code == 404


def test_download_unknown_run_404s(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    response = client.get("/runs/does-not-exist/download/tex", headers=headers)
    assert response.status_code == 404


def test_download_unknown_artifact_404s(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    run_id = _upload_and_tailor(client, headers)

    response = client.get(f"/runs/{run_id}/download/not_a_real_artifact", headers=headers)
    assert response.status_code == 404


def test_download_tex_artifact_available_without_latex(client: TestClient) -> None:
    """The ``.tex`` artifact does not depend on a successful ``pdflatex``
    compile (``patched_tex`` is produced regardless), so this must pass
    even in this environment, which has no TeX distribution on PATH."""
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    run_id = _upload_and_tailor(client, headers)

    response = client.get(f"/runs/{run_id}/download/tex", headers=headers)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/x-tex")
    assert len(response.content) > 0


def test_download_pdf_missing_when_compile_unavailable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When ``compile_tex`` fails/is skipped, ``pdf_bytes`` is ``None`` and
    no PDF is ever stored -- the download route must 404, not 500, for that
    artifact.

    The failure is forced explicitly by monkeypatching
    ``app.pipeline.orchestrator.compile_tex`` to always return a failed
    ``CompileResult``, rather than relying on this sandbox happening to lack
    a ``pdflatex`` binary on PATH -- that made the test's polarity backwards:
    it would fail on a machine with a real, working TeX install (e.g. the
    project's own Docker image), since the compile would then succeed and a
    PDF would actually be stored, making the expected-404 assertion false.
    """
    from app.latex.compiler import CompileResult
    from app.pipeline import orchestrator

    def fake_compile_tex(tex: str, workdir):
        return CompileResult(success=False, pdf_bytes=None, log="forced failure for test")

    monkeypatch.setattr(orchestrator, "compile_tex", fake_compile_tex)

    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    run_id = _upload_and_tailor(client, headers)

    response = client.get(f"/runs/{run_id}/download/pdf", headers=headers)
    assert response.status_code == 404


def test_download_diff_report_without_latex(client: TestClient) -> None:
    """``diff_report`` is saved unconditionally by ``tailor_resume``
    regardless of compile outcome, so it must download with 200 even in this
    environment, which has no TeX distribution on PATH."""
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    run_id = _upload_and_tailor(client, headers)

    response = client.get(f"/runs/{run_id}/download/diff_report", headers=headers)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    payload = response.json()
    assert "change_report" in payload


def test_download_ats_report_without_latex(client: TestClient) -> None:
    """``ats_report`` is a pure heuristic over ``new_resume_json``/``jd`` and
    no longer gated on ``compiled.success`` (Fix Round 1), so it must
    download with 200 even without a TeX distribution on PATH."""
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    run_id = _upload_and_tailor(client, headers)

    response = client.get(f"/runs/{run_id}/download/ats_report", headers=headers)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    payload = response.json()
    assert "score" in payload
    assert "keyword_coverage" in payload


def test_download_quality_report_without_latex(client: TestClient) -> None:
    """``quality_report`` is a pure heuristic over ``new_resume_json`` and
    no longer gated on ``compiled.success`` (Fix Round 1), so it must
    download with 200 even without a TeX distribution on PATH."""
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}
    run_id = _upload_and_tailor(client, headers)

    response = client.get(f"/runs/{run_id}/download/quality_report", headers=headers)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    payload = response.json()
    assert "overall_score" in payload
    assert "findings" in payload
