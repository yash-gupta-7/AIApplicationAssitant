"""End-to-end tests for the tailoring run HTTP endpoint: ``POST
/resumes/{version_id}/tailor`` and ``GET /runs/{run_id}``.

The real ``LLMClient``/``EmbeddingClient`` are swapped for fakes via
``app.dependency_overrides`` (mirroring how ``get_db``/``get_storage`` are
already overridden by ``tests/resumes/test_versioning.py``); everything
else runs for real, including the DB writes and storage side effects
Task 19 wires up. Compilation (``pdflatex``) is exercised for real too, but
its success/failure is never asserted here -- ``compile_tex`` degrades
gracefully (``pdf_bytes=None``) when no TeX distribution is on PATH, which
is exactly the environment this test suite runs in outside
``requires_latex``-marked tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import ResumeVersion
from app.db.session import Base, get_db
from app.embeddings.client import EmbeddingClient
from app.latex.json_model import ResumeJSON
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


class FakeLLMClient:
    """Returns the JD analysis JSON for the analyzer's system prompt, and
    for every other call echoes back the block's *unescaped* current text as
    ``updated_text`` -- enough to drive a full pipeline run without needing a
    canned rewrite per fixture block.

    Note this is not always a true no-op: `edit_block` shows the LLM
    `unescape_latex`-ed block text, but this fake returns that unescaped text
    without re-escaping it, so for blocks whose raw LaTeX contains escapes or
    control words (`\\%`, `\\&`, `$O(n \\log n)$`) the "edit" is not
    byte-identical to `block.text` and goes through `validate_edit`'s normal
    (not byte-identical fast-path) comparison. See
    `app/validation/validator.py`'s module docstring for the known
    false-positive risk this can trigger on such blocks.
    """

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        if "job description analyzer" in system:
            return JD_JSON

        marker = "Current text of this resume block (kind:"
        start = user.index(marker)
        start = user.index("):\n", start) + len("):\n")
        end = user.index("\n\nJob description analysis:", start)
        current_text = user[start:end]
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


def _signup_and_get_token(client: TestClient, email: str = "jane@example.com") -> str:
    password = "correct-horse-battery-staple"
    response = client.post("/auth/signup", json={"email": email, "password": password})
    assert response.status_code == 201
    return response.json()["access_token"]


def test_tailor_endpoint_creates_run_and_new_version(
    client: TestClient, session_factory
) -> None:
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}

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
    assert versions_response.status_code == 200, versions_response.text
    version_id = versions_response.json()[0]["id"]
    previous_max_version_number = max(
        v["version_number"] for v in versions_response.json()
    )

    tailor_response = client.post(
        f"/resumes/{version_id}/tailor",
        headers=headers,
        data={
            "jd_text": JD_TEXT,
            "intensity": "balanced",
            "locked_block_ids": "",
        },
    )
    assert tailor_response.status_code == 201, tailor_response.text
    run_id = tailor_response.json()["run_id"]
    assert run_id

    # Synchronous for MVP: the run has already completed by the time this
    # first poll happens, but poll in a small loop anyway so this test
    # would still work if a real queue were introduced later.
    run_response = None
    for _ in range(5):
        run_response = client.get(f"/runs/{run_id}", headers=headers)
        assert run_response.status_code == 200, run_response.text
        if run_response.json()["status"] == "complete":
            break
    assert run_response is not None
    run_payload = run_response.json()
    assert run_payload["status"] == "complete"

    new_version_id = run_payload["new_version_id"]
    assert new_version_id is not None
    assert new_version_id != version_id
    assert run_payload["change_report"] is not None
    assert run_payload["rejected_edits"] is not None

    db = session_factory()
    try:
        new_version = db.query(ResumeVersion).filter(ResumeVersion.id == new_version_id).one()
        assert new_version.version_number == previous_max_version_number + 1
        assert new_version.parent_version_id == version_id
        # The json_snapshot placeholder gap is closed: this version's
        # snapshot is populated (not `{}`) so a later tailoring run can
        # take the fast path in `load_resume_json`. Validate it structurally
        # (not just "truthy") -- it must parse as a real ResumeJSON with at
        # least one section, not just some non-empty-but-meaningless dict.
        assert new_version.json_snapshot
        assert new_version.json_snapshot != {}
        parsed_snapshot = ResumeJSON.model_validate(new_version.json_snapshot)
        assert len(parsed_snapshot.sections) > 0
    finally:
        db.close()


def test_tailor_endpoint_requires_ownership(client: TestClient) -> None:
    """Tailoring someone else's resume version, or polling someone else's
    run, must 404 -- never 403 or 200."""
    owner_token = _signup_and_get_token(client, email="owner@example.com")
    other_token = _signup_and_get_token(client, email="other@example.com")

    upload_response = client.post(
        "/resumes",
        headers={"Authorization": f"Bearer {owner_token}"},
        data={"name": "Owner Resume"},
        files={
            "file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")
        },
    )
    assert upload_response.status_code == 201
    master_resume_id = upload_response.json()["master_resume_id"]
    versions_response = client.get(
        f"/resumes/{master_resume_id}/versions",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    version_id = versions_response.json()[0]["id"]

    other_headers = {"Authorization": f"Bearer {other_token}"}
    tailor_response = client.post(
        f"/resumes/{version_id}/tailor",
        headers=other_headers,
        data={"jd_text": JD_TEXT, "intensity": "balanced", "locked_block_ids": ""},
    )
    assert tailor_response.status_code == 404

    run_response = client.get("/runs/some-run-id", headers=other_headers)
    assert run_response.status_code == 404


def test_get_run_requires_ownership_for_real_run(client: TestClient) -> None:
    """A real, completed run belonging to one user must 404 for a different
    user -- proving the ownership join in `GET /runs/{run_id}` actually
    filters (not just that a nonexistent id 404s, which every implementation
    -- including one with no ownership filter at all -- would pass)."""
    owner_token = _signup_and_get_token(client, email="run-owner@example.com")
    other_token = _signup_and_get_token(client, email="run-other@example.com")
    owner_headers = {"Authorization": f"Bearer {owner_token}"}
    other_headers = {"Authorization": f"Bearer {other_token}"}

    upload_response = client.post(
        "/resumes",
        headers=owner_headers,
        data={"name": "Owner Resume"},
        files={
            "file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")
        },
    )
    assert upload_response.status_code == 201
    master_resume_id = upload_response.json()["master_resume_id"]
    versions_response = client.get(
        f"/resumes/{master_resume_id}/versions", headers=owner_headers
    )
    version_id = versions_response.json()[0]["id"]

    tailor_response = client.post(
        f"/resumes/{version_id}/tailor",
        headers=owner_headers,
        data={"jd_text": JD_TEXT, "intensity": "balanced", "locked_block_ids": ""},
    )
    assert tailor_response.status_code == 201, tailor_response.text
    run_id = tailor_response.json()["run_id"]

    # Confirm the owner themself can see the (real, completed) run.
    owner_run_response = client.get(f"/runs/{run_id}", headers=owner_headers)
    assert owner_run_response.status_code == 200
    assert owner_run_response.json()["status"] == "complete"

    # A different user must get 404 for that same real run_id, never the
    # actual status/new_version_id/change_report payload.
    other_run_response = client.get(f"/runs/{run_id}", headers=other_headers)
    assert other_run_response.status_code == 404


def test_tailor_endpoint_requires_jd_text_or_file(client: TestClient) -> None:
    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    upload_response = client.post(
        "/resumes",
        headers=headers,
        data={"name": "My Resume"},
        files={
            "file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")
        },
    )
    master_resume_id = upload_response.json()["master_resume_id"]
    versions_response = client.get(
        f"/resumes/{master_resume_id}/versions", headers=headers
    )
    version_id = versions_response.json()[0]["id"]

    response = client.post(
        f"/resumes/{version_id}/tailor",
        headers=headers,
        data={"intensity": "balanced", "locked_block_ids": ""},
    )
    assert response.status_code == 422


def test_resume_level_validation_failure_is_reported_as_failed_with_no_new_version(
    client: TestClient, session_factory, monkeypatch
) -> None:
    """When whole-document validation fails, every edit is discarded and the
    pipeline returns the *original* resume unchanged.

    Persisting a byte-identical new ``ResumeVersion`` and reporting
    ``complete`` would show the user a green "done" plus a spurious version
    for a run that achieved nothing, with the real reason buried in
    ``rejected_edits``. The run must be ``failed``, with no new version.
    """
    from app.pipeline import routes as pipeline_routes

    real_run_tailoring = pipeline_routes.run_tailoring

    def failing_run_tailoring(*args, **kwargs):
        result = real_run_tailoring(*args, **kwargs)
        return result.model_copy(
            update={
                "resume_validation_failed": True,
                "change_report": [],
                "rejected_edits": ["resume-level validation failed: word count too low"],
            }
        )

    monkeypatch.setattr(pipeline_routes, "run_tailoring", failing_run_tailoring)

    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}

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
    versions_response = client.get(f"/resumes/{master_resume_id}/versions", headers=headers)
    version_id = versions_response.json()[0]["id"]
    version_count_before = len(versions_response.json())

    tailor_response = client.post(
        f"/resumes/{version_id}/tailor",
        headers=headers,
        data={"jd_text": JD_TEXT, "intensity": "balanced", "locked_block_ids": ""},
    )
    assert tailor_response.status_code == 201, tailor_response.text
    run_id = tailor_response.json()["run_id"]

    run_payload = client.get(f"/runs/{run_id}", headers=headers).json()
    assert run_payload["status"] == "failed"
    assert run_payload["new_version_id"] is None
    # The reason is still retrievable from the persisted diff report.
    assert run_payload["rejected_edits"] == [
        "resume-level validation failed: word count too low"
    ]

    # No spurious version row was created.
    after = client.get(f"/resumes/{master_resume_id}/versions", headers=headers).json()
    assert len(after) == version_count_before


class TwoEditFakeLLMClient(FakeLLMClient):
    """Like ``FakeLLMClient``, but returns a specific truthful rewrite for
    two keyed blocks (so a run produces a deterministic, 2-entry
    ``change_report`` to finalize a subset of), falling back to the default
    echo-as-no-op behavior for every other block.
    """

    _EDITS = {
        "40\\%": (
            "Improved API p95 latency by 40% through caching.",
            "Led with the latency win.",
        ),
        "billing": (
            "Drove migration of the billing pipeline to event-driven ingestion.",
            "Emphasized migration ownership.",
        ),
    }

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        if "job description analyzer" not in system:
            for key, (updated, reason) in self._EDITS.items():
                if key in user:
                    return json.dumps({"updated_text": updated, "reason": reason})
        return super().complete(system, user, max_tokens=max_tokens)


def test_finalize_run_keeps_only_accepted_edits_and_reverts_the_rest(
    client: TestClient, session_factory
) -> None:
    """``POST /runs/{run_id}/finalize`` with one of two accepted edits must
    persist a new version where the accepted block is tailored and the
    rejected one reverts to its original wording -- not partially applied,
    not re-validated.
    """
    app.dependency_overrides[get_llm_client_dependency] = lambda: TwoEditFakeLLMClient()

    token = _signup_and_get_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    upload_response = client.post(
        "/resumes",
        headers=headers,
        data={"name": "My Resume"},
        files={"file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")},
    )
    assert upload_response.status_code == 201, upload_response.text
    master_resume_id = upload_response.json()["master_resume_id"]
    version_id = client.get(
        f"/resumes/{master_resume_id}/versions", headers=headers
    ).json()[0]["id"]

    tailor_response = client.post(
        f"/resumes/{version_id}/tailor",
        headers=headers,
        data={"jd_text": JD_TEXT, "intensity": "balanced", "locked_block_ids": ""},
    )
    assert tailor_response.status_code == 201, tailor_response.text
    run_id = tailor_response.json()["run_id"]

    run_payload = client.get(f"/runs/{run_id}", headers=headers).json()
    assert run_payload["status"] == "complete"
    change_report = run_payload["change_report"]
    # The two keyed edits were accepted by the validator (a third,
    # unrelated block may also appear: the default echo fake's fallback
    # behavior produces a real, harmless escape-unescape "edit" for any
    # block containing a LaTeX escape sequence -- not relevant here).
    latency_entry = next(e for e in change_report if "40%" in e["updated"])
    billing_entry = next(e for e in change_report if "billing" in e["updated"])

    finalize_response = client.post(
        f"/runs/{run_id}/finalize",
        headers=headers,
        json={"accepted_block_ids": [latency_entry["block_id"]]},
    )
    assert finalize_response.status_code == 200, finalize_response.text
    finalize_payload = finalize_response.json()
    new_version_id = finalize_payload["new_version_id"]
    assert new_version_id != version_id
    # Only the accepted edit survives in the finalized change report.
    assert [e["block_id"] for e in finalize_payload["change_report"]] == [
        latency_entry["block_id"]
    ]

    db = session_factory()
    try:
        new_version = db.query(ResumeVersion).filter(ResumeVersion.id == new_version_id).one()
        snapshot = ResumeJSON.model_validate(new_version.json_snapshot)
        blocks_by_id = {b.id: b for s in snapshot.sections for b in s.blocks}
        # Accepted edit made it into the persisted resume. The stored block
        # text is LaTeX-shaped (re-escaped on the way back through
        # `reassemble`), while `updated` in the diff report is plain, so
        # compare on content rather than exact escaping.
        assert "40\\%" in blocks_by_id[latency_entry["block_id"]].text
        assert "caching" in blocks_by_id[latency_entry["block_id"]].text
        # ...but the rejected one reverted to its ORIGINAL wording, not the
        # LLM's proposed (and available, validator-approved) rewrite.
        assert blocks_by_id[billing_entry["block_id"]].text == billing_entry["original"]
        assert "Drove migration" not in blocks_by_id[billing_entry["block_id"]].text
    finally:
        db.close()

    # GET /runs/{run_id} now reflects the finalized selection, not the
    # original full set -- exercising the "update in place, don't insert a
    # second DIFF report row" fix directly.
    refreshed = client.get(f"/runs/{run_id}", headers=headers).json()
    assert refreshed["new_version_id"] == new_version_id
    assert [e["block_id"] for e in refreshed["change_report"]] == [latency_entry["block_id"]]


def test_finalize_run_requires_ownership(client: TestClient) -> None:
    app.dependency_overrides[get_llm_client_dependency] = lambda: TwoEditFakeLLMClient()

    owner_token = _signup_and_get_token(client, email="owner@example.com")
    owner_headers = {"Authorization": f"Bearer {owner_token}"}
    upload_response = client.post(
        "/resumes",
        headers=owner_headers,
        data={"name": "My Resume"},
        files={"file": ("sample_resume.tex", FIXTURE_PATH.read_bytes(), "application/x-tex")},
    )
    version_id = client.get(
        f"/resumes/{upload_response.json()['master_resume_id']}/versions", headers=owner_headers
    ).json()[0]["id"]
    tailor_response = client.post(
        f"/resumes/{version_id}/tailor",
        headers=owner_headers,
        data={"jd_text": JD_TEXT, "intensity": "balanced", "locked_block_ids": ""},
    )
    run_id = tailor_response.json()["run_id"]

    other_token = _signup_and_get_token(client, email="other@example.com")
    other_headers = {"Authorization": f"Bearer {other_token}"}
    response = client.post(
        f"/runs/{run_id}/finalize",
        headers=other_headers,
        json={"accepted_block_ids": []},
    )
    assert response.status_code == 404


def test_get_embedding_client_dependency_returns_none_for_non_openai_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: under a provider with no embeddings support (e.g.
    Groq, Anthropic), the dependency must degrade to ``None`` rather than
    raising -- a raise during dependency resolution would 503 every tailor
    request before auth/ownership checks even run.
    """
    import app.config as config_module

    monkeypatch.setattr(config_module.settings, "LLM_PROVIDER", "groq")

    assert get_embedding_client_dependency() is None


def test_get_embedding_client_dependency_returns_openrouter_client_for_openrouter_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlike Groq/Anthropic, OpenRouter proxies a real embeddings endpoint,
    so section ranking should work normally (not degrade to ``None``) under
    this provider.
    """
    import app.config as config_module
    from app.embeddings.client import OpenRouterEmbeddingClient

    monkeypatch.setattr(config_module.settings, "LLM_PROVIDER", "openrouter")
    monkeypatch.setattr(config_module.settings, "LLM_API_KEY", "sk-or-test")

    client = get_embedding_client_dependency()
    assert isinstance(client, OpenRouterEmbeddingClient)
    assert str(client._client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
