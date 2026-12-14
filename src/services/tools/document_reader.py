"""PDF and text document extraction service with scanned-PDF detection."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from src.services.summarizer.prompts import sanitize_sensitive_text

logger = logging.getLogger(__name__)

_TEXT_EXTENSIONS = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".xml",
        ".log",
        ".py",
        ".js",
        ".ts",
        ".html",
        ".htm",
        ".ini",
        ".cfg",
    }
)
MAX_PDF_EXTRACT_PAGES = 20
MAX_DOC_TEXT_CHARS = 12_000


@dataclass(slots=True)
class DocumentContent:
    """Extracted document representation ready for LLM summary or multimodal PDF fallback."""

    filename: str
    mime_type: str
    page_count: int
    extracted_pages: int
    text: str
    is_scanned_pdf: bool = False
    truncated: bool = False


def _read_pdf_sync(file_path: Path) -> DocumentContent:
    reader = PdfReader(str(file_path))
    total_pages = len(reader.pages)
    pages_to_read = min(total_pages, MAX_PDF_EXTRACT_PAGES)
    parts: list[str] = []
    char_budget = 0

    for idx in range(pages_to_read):
        page_text = (reader.pages[idx].extract_text() or "").strip()
        if not page_text:
            continue
        cleaned = " ".join(page_text.split())
        parts.append(f"[صفحه {idx + 1}]: {cleaned}")
        char_budget += len(cleaned)
        if char_budget >= MAX_DOC_TEXT_CHARS:
            break

    joined = sanitize_sensitive_text("\n\n".join(parts))
    truncated = total_pages > pages_to_read or len(joined) > MAX_DOC_TEXT_CHARS
    if len(joined) > MAX_DOC_TEXT_CHARS:
        joined = joined[: MAX_DOC_TEXT_CHARS - 1].rstrip() + "…"

    is_scanned = len(joined.strip()) < 40
    return DocumentContent(
        filename=file_path.name,
        mime_type="application/pdf",
        page_count=total_pages,
        extracted_pages=pages_to_read,
        text=joined,
        is_scanned_pdf=is_scanned,
        truncated=truncated,
    )


def _read_text_sync(file_path: Path, mime_type: str) -> DocumentContent:
    raw_bytes = file_path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        decoded = raw_bytes.decode("utf-8", errors="replace")

    cleaned = sanitize_sensitive_text(decoded.strip())
    truncated = len(cleaned) > MAX_DOC_TEXT_CHARS
    if truncated:
        cleaned = cleaned[: MAX_DOC_TEXT_CHARS - 1].rstrip() + "…"
    return DocumentContent(
        filename=file_path.name,
        mime_type=mime_type or "text/plain",
        page_count=1,
        extracted_pages=1,
        text=cleaned,
        is_scanned_pdf=False,
        truncated=truncated,
    )


class DocumentReaderService:
    """Extracts text from PDF and plain-text documents in a thread pool."""

    @staticmethod
    def is_supported_document(filename: str | None, mime_type: str | None) -> bool:
        """Return True if filename or mime_type is a supported PDF or text document."""
        ext = Path(filename or "").suffix.lower()
        mime = (mime_type or "").lower()
        if ext == ".pdf" or mime == "application/pdf":
            return True
        if ext in _TEXT_EXTENSIONS or mime.startswith("text/") or mime == "application/json":
            return True
        return False

    async def read_document(
        self,
        file_path: Path,
        *,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> DocumentContent:
        """Extract readable text from a PDF or text file."""
        resolved_name = filename or file_path.name
        ext = Path(resolved_name).suffix.lower() or file_path.suffix.lower()
        mime = (mime_type or "").lower()

        if ext == ".pdf" or mime == "application/pdf":
            doc = await asyncio.to_thread(_read_pdf_sync, file_path)
            doc.filename = resolved_name
            return doc

        doc = await asyncio.to_thread(_read_text_sync, file_path, mime or "text/plain")
        doc.filename = resolved_name
        return doc
