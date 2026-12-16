"""Turn raw document bytes (PDF, DOCX, TXT/MD) into clean text.

PDFs go through ``pdfplumber`` first (layout-aware, keeps reading order for most single- and
two-column resumes) and fall back to ``pypdf`` when pdfplumber fails or extracts almost nothing.
Scanned/image-only PDFs produce a warning: add OCR (e.g. ``ocrmypdf``) upstream for those.
"""

from __future__ import annotations

import io
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MIN_CHARS_PER_PAGE = 40


class UnsupportedDocumentError(ValueError):
    pass


@dataclass
class LoadedDocument:
    text: str
    page_count: int = 0
    warnings: list[str] = field(default_factory=list)


def load_document(filename: str, data: bytes) -> LoadedDocument:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        doc = _load_pdf(data)
    elif ext == ".docx":
        doc = _load_docx(data)
    elif ext in {".txt", ".md"}:
        doc = LoadedDocument(text=data.decode("utf-8", errors="replace"), page_count=1)
    else:
        raise UnsupportedDocumentError(
            f"Unsupported file type '{ext}' for {filename}. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    doc.text = normalize_text(doc.text)
    if not doc.text.strip():
        doc.warnings.append("No extractable text. The file may be a scanned image; run OCR first.")
    return doc


def _load_pdf(data: bytes) -> LoadedDocument:
    warnings: list[str] = []
    text, pages = "", 0
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = len(pdf.pages)
            parts = [(page.extract_text(x_tolerance=1.5, y_tolerance=3) or "") for page in pdf.pages]
            text = "\n\n".join(parts)
    except Exception as exc:  # pdfplumber raises a variety of pdfminer errors
        logger.warning("pdfplumber failed (%s); falling back to pypdf", exc)
        warnings.append(f"pdfplumber failed: {exc}")

    if len(text.strip()) < MIN_CHARS_PER_PAGE * max(pages, 1):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            pages = len(reader.pages)
            fallback = "\n\n".join((p.extract_text() or "") for p in reader.pages)
            if len(fallback.strip()) > len(text.strip()):
                text = fallback
                warnings.append("Used pypdf fallback extractor.")
        except Exception as exc:
            warnings.append(f"pypdf failed: {exc}")

    if pages and len(text.strip()) < MIN_CHARS_PER_PAGE * pages:
        warnings.append("Very little text per page; the PDF may be scanned or image-based.")
    return LoadedDocument(text=text, page_count=pages, warnings=warnings)


def _load_docx(data: bytes) -> LoadedDocument:
    from docx import Document

    document = Document(io.BytesIO(data))
    lines = [p.text for p in document.paragraphs]
    # Resumes often put skills or dates in tables
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" | ".join(dict.fromkeys(cells)))
    return LoadedDocument(text="\n".join(lines), page_count=1)


_BULLETS = re.compile(r"^[ \t]*[•●▪◦‣∙·\-\*–—][ \t]+", re.MULTILINE)
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}


def normalize_text(text: str) -> str:
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    text = _BULLETS.sub("- ", text)
    # Re-join words hyphenated across line breaks: "engi-\nneering" -> "engineering"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[  ]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()
