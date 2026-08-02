"""Plain-text extraction for job descriptions from paste/PDF/DOCX/TXT
sources.

Extraction must be faithful: this module never fabricates, summarizes, or
paraphrases the job description content. The only normalization performed
is stripping incidental leading/trailing whitespace so downstream storage
and analysis (Task 12's JD analyzer) get clean, but unaltered, text.
"""

from __future__ import annotations

import io
import zipfile
from typing import Literal

from docx import Document
from docx.opc.exceptions import OpcError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

JDSourceType = Literal["paste", "pdf", "docx", "txt"]

_SUPPORTED_SOURCE_TYPES: frozenset[str] = frozenset({"paste", "pdf", "docx", "txt"})


class JDExtractionError(Exception):
    """Raised when the uploaded file's bytes cannot be parsed as the
    declared ``source_type`` (e.g. corrupt/garbage PDF, DOCX, or TXT
    content). Callers (the HTTP layer) should map this to a 4xx response
    rather than letting the underlying parser exception surface as a 500.
    """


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
    try:
        return content.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise JDExtractionError(
            "Could not decode the uploaded TXT file as UTF-8 text."
        ) from exc


def _extract_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(content))
        pages_text = [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as exc:
        raise JDExtractionError(
            "Could not parse the uploaded file as a valid PDF."
        ) from exc
    return "\n".join(pages_text).strip()


def _extract_docx(content: bytes) -> str:
    try:
        document = Document(io.BytesIO(content))
        paragraphs = [p.text for p in document.paragraphs]
    except (zipfile.BadZipFile, OpcError, KeyError) as exc:
        raise JDExtractionError(
            "Could not parse the uploaded file as a valid DOCX."
        ) from exc
    return "\n".join(paragraphs).strip()
