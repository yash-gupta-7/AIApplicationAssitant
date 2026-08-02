"""Tests for job description text extraction from paste/pdf/docx/txt."""

from pathlib import Path

import pytest

from app.jd.extractors import JDExtractionError, extract_text

FIXTURES = Path(__file__).parent.parent / "fixtures"

KNOWN_SENTENCE = (
    "We are hiring a Senior Backend Engineer with strong Python and Kubernetes experience."
)


def test_extract_from_paste_is_passthrough() -> None:
    text = extract_text("paste", f"  {KNOWN_SENTENCE}  ")
    assert KNOWN_SENTENCE in text


def test_extract_from_txt() -> None:
    content = (FIXTURES / "sample_jd.txt").read_bytes()
    text = extract_text("txt", content)
    assert KNOWN_SENTENCE in text


def test_extract_from_pdf() -> None:
    content = (FIXTURES / "sample_jd.pdf").read_bytes()
    text = extract_text("pdf", content)
    assert KNOWN_SENTENCE in text


def test_extract_from_docx() -> None:
    content = (FIXTURES / "sample_jd.docx").read_bytes()
    text = extract_text("docx", content)
    assert KNOWN_SENTENCE in text


def test_extract_from_pdf_and_docx_and_txt_and_paste() -> None:
    """Single combined check mirroring the task brief's named test."""
    assert KNOWN_SENTENCE in extract_text("paste", KNOWN_SENTENCE)
    assert KNOWN_SENTENCE in extract_text("txt", (FIXTURES / "sample_jd.txt").read_bytes())
    assert KNOWN_SENTENCE in extract_text("pdf", (FIXTURES / "sample_jd.pdf").read_bytes())
    assert KNOWN_SENTENCE in extract_text("docx", (FIXTURES / "sample_jd.docx").read_bytes())


def test_extract_unknown_source_type_raises() -> None:
    with pytest.raises(ValueError):
        extract_text("bogus", "irrelevant")  # type: ignore[arg-type]


def test_extract_from_garbage_pdf_raises_jd_extraction_error() -> None:
    with pytest.raises(JDExtractionError):
        extract_text("pdf", b"not a real pdf")


def test_extract_from_truncated_pdf_raises_jd_extraction_error() -> None:
    content = (FIXTURES / "sample_jd.pdf").read_bytes()
    with pytest.raises(JDExtractionError):
        extract_text("pdf", content[: len(content) // 3])


def test_extract_from_garbage_docx_raises_jd_extraction_error() -> None:
    with pytest.raises(JDExtractionError):
        extract_text("docx", b"not a real docx")


def test_extract_from_truncated_docx_raises_jd_extraction_error() -> None:
    content = (FIXTURES / "sample_jd.docx").read_bytes()
    with pytest.raises(JDExtractionError):
        extract_text("docx", content[: len(content) // 3])
