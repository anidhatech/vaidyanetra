"""
Document text extraction for the VaidyaNetra Anonymiser service.

Extracts plain text from uploaded documents in multiple formats:

* **PDF** -- via PyPDF2 (text-layer extraction).
* **DOCX** -- via ``python-docx`` (paragraphs + table cells).
* **Plain text / CSV** -- direct UTF-8 decode with latin-1 fallback.

Each extractor returns a single string of extracted text suitable
for processing by the detection engine.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ── MIME type constants ──────────────────────────────────────────────

MIME_PDF = "application/pdf"
MIME_DOCX = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
MIME_TEXT = "text/plain"
MIME_CSV = "text/csv"

ALL_SUPPORTED_MIMES: frozenset[str] = frozenset({
    MIME_PDF,
    MIME_DOCX,
    MIME_TEXT,
    MIME_CSV,
})


# ── PDF extraction ──────────────────────────────────────────────────


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract all text content from a PDF file.

    Reads each page sequentially and concatenates the extracted text
    separated by newlines.

    Args:
        file_bytes: Raw PDF file content.

    Returns:
        Concatenated plain-text content of all pages.

    Raises:
        ValueError: If the PDF is encrypted or unreadable.
    """
    from PyPDF2 import PdfReader

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to read PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(
            "Encrypted PDF files are not supported. "
            "Please provide an unencrypted document."
        )

    pages: list[str] = []
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            pages.append(page_text)
        else:
            logger.warning(
                "No extractable text on page %d", page_num,
            )

    return "\n".join(pages)


# ── DOCX extraction ─────────────────────────────────────────────────


def extract_text_from_docx(file_bytes: bytes) -> str:
    """
    Extract all text content from a DOCX file.

    Extracts text from:

    1. Document paragraphs (body text, headings).
    2. Table cells (row by row, cell by cell).
    3. Headers and footers are excluded to avoid boilerplate noise.

    Args:
        file_bytes: Raw DOCX file content.

    Returns:
        Concatenated plain-text content.

    Raises:
        ValueError: If the file is not a valid DOCX archive.
    """
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "python-docx is required for DOCX support. "
            "Install with: pip install python-docx"
        ) from exc

    try:
        doc = Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to read DOCX file: {exc}") from exc

    parts: list[str] = []

    # Extract paragraphs
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    # Extract table cells
    for table in doc.tables:
        for row in table.rows:
            row_texts: list[str] = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    row_texts.append(cell_text)
            if row_texts:
                parts.append(" | ".join(row_texts))

    return "\n".join(parts)


# ── Plain text extraction ───────────────────────────────────────────


def extract_text_from_plain(file_bytes: bytes) -> str:
    """
    Decode raw bytes as UTF-8 plain text.

    Falls back to latin-1 if UTF-8 decoding fails.

    Args:
        file_bytes: Raw file content.

    Returns:
        Decoded text string.
    """
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("UTF-8 decode failed; falling back to latin-1.")
        return file_bytes.decode("latin-1")


# ── Dispatcher ──────────────────────────────────────────────────────


def extract_text(file_bytes: bytes, content_type: str) -> str:
    """
    Extract plain text from a file based on its MIME type.

    Args:
        file_bytes: Raw file content.
        content_type: MIME type of the file.

    Returns:
        Extracted plain-text string.

    Raises:
        ValueError: If the content type is not supported.
    """
    if content_type == MIME_PDF:
        return extract_text_from_pdf(file_bytes)
    if content_type == MIME_DOCX:
        return extract_text_from_docx(file_bytes)
    if content_type in (MIME_TEXT, MIME_CSV):
        return extract_text_from_plain(file_bytes)

    raise ValueError(
        f"Unsupported content type: '{content_type}'. "
        f"Accepted types: {', '.join(sorted(ALL_SUPPORTED_MIMES))}."
    )


def detect_content_type(filename: str) -> str | None:
    """
    Infer the MIME type from a filename extension.

    Args:
        filename: Original filename with extension.

    Returns:
        The inferred MIME type, or ``None`` if the extension is
        not recognised.
    """
    suffix = Path(filename).suffix.lower()
    mapping: dict[str, str] = {
        ".pdf": MIME_PDF,
        ".docx": MIME_DOCX,
        ".txt": MIME_TEXT,
        ".csv": MIME_CSV,
        ".text": MIME_TEXT,
    }
    return mapping.get(suffix)
