"""Render the sample .txt resumes as PDFs so the PDF parsing path can be exercised end to end.

Usage: python scripts/make_sample_pdfs.py      (requires the dev extra: fpdf2)
"""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "sample_data" / "resumes"
OUT = ROOT / "sample_data" / "resumes_pdf"


def to_pdf(txt: Path, out: Path) -> None:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    lines = txt.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        text = line.encode("latin-1", "replace").decode("latin-1")
        is_heading = line.isupper() and line.strip()
        if i == 0:
            pdf.set_font("Helvetica", "B", 16)
        elif is_heading:
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
        else:
            pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5.5, text or " ", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(out))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for txt in sorted(SRC.glob("*.txt")):
        target = OUT / f"{txt.stem}.pdf"
        to_pdf(txt, target)
        print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
