"""Document-intelligence pipeline: bytes -> ParsedResume (text, sections, chunks, contacts)."""

from __future__ import annotations

import hashlib

from talent_agent.domain.schemas import ParsedResume
from talent_agent.ingestion.chunker import chunk_sections
from talent_agent.ingestion.loaders import load_document
from talent_agent.ingestion.sections import extract_contacts, split_sections


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_resume(filename: str, data: bytes) -> ParsedResume:
    doc = load_document(filename, data)
    sections = split_sections(doc.text)
    warnings = list(doc.warnings)
    if doc.text and len(sections) <= 1:
        warnings.append("No section headings detected; chunks are labelled 'header'.")
    return ParsedResume(
        filename=filename,
        file_hash=file_hash(data),
        text=doc.text,
        page_count=doc.page_count,
        sections=sections,
        chunks=chunk_sections(sections),
        contacts=extract_contacts(doc.text),
        warnings=warnings,
    )
