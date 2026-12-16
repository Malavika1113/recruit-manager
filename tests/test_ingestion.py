from __future__ import annotations

import pytest

from talent_agent.ingestion import parse_resume
from talent_agent.ingestion.chunker import chunk_sections
from talent_agent.ingestion.loaders import UnsupportedDocumentError, normalize_text
from talent_agent.ingestion.sections import extract_contacts, split_sections


def test_normalize_text_fixes_bullets_ligatures_and_hyphenation():
    raw = "Proﬁle\n• Built  APIs\n• Led engi-\nneering\n\n\n\nEnd"
    out = normalize_text(raw)
    assert "Profile" in out
    assert "- Built APIs" in out
    assert "engineering" in out
    assert "\n\n\n" not in out


def test_split_sections_detects_common_headings():
    text = "Jane Doe\njane@x.io\n\nWORK EXPERIENCE\nEngineer at A\n\nTechnical Skills:\nPython, Go\n\nEducation\nBSc"
    sections = split_sections(text)
    assert set(sections) == {"header", "experience", "skills", "education"}
    assert sections["skills"] == "Python, Go"


def test_long_lines_are_not_mistaken_for_headings():
    text = "Experience with skills in many areas of the business\nmore"
    assert set(split_sections(text)) == {"header"}


def test_extract_contacts():
    text = "Jane Doe\njane.doe@example.com | +44 20 7946 0123 | linkedin.com/in/jane-doe | github.com/jdoe"
    contacts = extract_contacts(text)
    assert contacts["emails"] == ["jane.doe@example.com"]
    assert contacts["phones"] and "7946" in contacts["phones"][0]
    assert len(contacts["links"]) == 2


def test_chunks_respect_section_boundaries_and_size():
    sections = {
        "experience": "\n\n".join(f"- bullet {i} " + "x" * 200 for i in range(10)),
        "skills": "Python",
    }
    chunks = chunk_sections(sections, max_chars=500)
    assert all(len(c.content) <= 500 for c in chunks)
    assert chunks[-1].section == "skills"
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_parse_sample_resume(sample_resume_paths):
    path = next(p for p in sample_resume_paths if "priya" in p.name)
    parsed = parse_resume(path.name, path.read_bytes())
    assert {"experience", "skills", "education", "certifications"} <= set(parsed.sections)
    assert parsed.contacts["emails"] == ["priya.raman@example.com"]
    assert parsed.chunks and len(parsed.file_hash) == 64


def test_unsupported_extension():
    with pytest.raises(UnsupportedDocumentError):
        parse_resume("resume.exe", b"MZ")


def test_pdf_roundtrip(sample_resume_paths, tmp_path):
    fpdf = pytest.importorskip("fpdf")
    pdf = fpdf.FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for line in sample_resume_paths[0].read_text(encoding="utf-8").splitlines():
        pdf.multi_cell(
            0, 5, line.encode("latin-1", "replace").decode("latin-1") or " ", new_x="LMARGIN", new_y="NEXT"
        )
    target = tmp_path / "resume.pdf"
    pdf.output(str(target))

    parsed = parse_resume(target.name, target.read_bytes())
    assert parsed.page_count >= 1
    assert "experience" in parsed.sections
    assert parsed.contacts["emails"]
