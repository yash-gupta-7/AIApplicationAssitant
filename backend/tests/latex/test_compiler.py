"""Tests for the pdflatex compilation wrapper.

These tests shell out to the real `pdflatex` binary and therefore only run
where a TeX distribution is on PATH (the backend Docker image built in
Task 1: texlive-latex-base, texlive-latex-extra, texlive-fonts-recommended).
They're marked `requires_latex` so environments without LaTeX installed can
deselect them, e.g.:

    pytest -m "not requires_latex"
"""

from pathlib import Path

import pytest

from app.latex.compiler import compile_tex

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_resume.tex"

BROKEN_TEX = r"""
\documentclass{article}
\begin{document}
\section{Broken
This section heading has an unclosed brace.
\end{document}
"""


@pytest.fixture(scope="module")
def fixture_tex() -> str:
    return FIXTURE_PATH.read_text(encoding="utf-8")


def test_compile_missing_binary_reports_failure(
    fixture_tex: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs everywhere (no TeX distribution required): simulates pdflatex
    being absent from PATH and checks the error path is reported cleanly
    instead of raising."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path-dir"))

    result = compile_tex(fixture_tex, tmp_path)

    assert result.success is False
    assert result.pdf_bytes is None
    assert "pdflatex" in result.log
    assert "not found" in result.log


@pytest.mark.requires_latex
def test_compile_valid_tex_produces_pdf(fixture_tex: str, tmp_path: Path) -> None:
    result = compile_tex(fixture_tex, tmp_path)

    assert result.success is True
    assert result.pdf_bytes is not None
    assert result.pdf_bytes[:4] == b"%PDF"


@pytest.mark.requires_latex
def test_compile_invalid_tex_reports_failure(tmp_path: Path) -> None:
    result = compile_tex(BROKEN_TEX, tmp_path)

    assert result.success is False
    assert result.pdf_bytes is None
    assert "Emergency stop" in result.log or "Undefined control sequence" in result.log or "!" in result.log
