"""Plain-text extraction for job descriptions from paste/PDF/DOCX/TXT
sources.

Extraction must be faithful: this module never fabricates, summarizes, or
paraphrases the job description content. The only normalization performed
is stripping incidental leading/trailing whitespace so downstream storage
and analysis (Task 12's JD analyzer) get clean, but unaltered, text.
"""

from __future__ import annotations

import io
from typing import Literal

from docx import Document
from pypdf import PdfReader

JDSourceType = Literal["paste", "pdf", "docx", "txt"]

_SUPPORTED_SOURCE_TYPES: frozenset[str] = frozenset({"paste", "pdf", "docx", "txt"})


def extract_text(source_type: JDSourceType, content: str | bytes) -> str:
    """Extract plain text from a job description source.

    Args:
        source_type: One of "paste", "pdf", "docx", "txt".
        content: The raw pasted string (for "paste") or raw file bytes
            (for "pdf"/"docx"/"txt").

    Returns:
        The extracted text, stripped of leading/trailing whitespace.

    Raises:
        ValueError: If ``source_type`` is not one of the supported values.
    """
    if source_type not in _SUPPORTED_SOURCE_TYPES:
        raise ValueError(f"Unsupported job description source_type: {source_type!r}")

    if source_type == "paste":
        text = content if isinstance(content, str) else content.decode("utf-8")
        return text.strip()

    if not isinstance(content, (bytes, bytearray)):
        raise ValueError(f"source_type {source_type!r} requires bytes content")

    if source_type == "txt":
        return _extract_txt(bytes(content))
    if source_type == "pdf":
        return _extract_pdf(bytes(content))
    return _extract_docx(bytes(content))


def _extract_txt(content: bytes) -> str:
    return content.decode("utf-8").strip()


def _extract_pdf(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text).strip()


def _extract_docx(content: bytes) -> str:
    document = Document(io.BytesIO(content))
    paragraphs = [p.text for p in document.paragraphs]
    return "\n".join(paragraphs).strip()
