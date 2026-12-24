"""Forward for review: builds a PDF candidate review pack and records who it was meant for, when and why.

Test version: nothing is sent anywhere. The pack is saved next to the reports (``<REPORTS_DIR>/_forwards/``)
so HR can download it and share it themselves; every forward is recorded in ``forwards.json``.
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from talent_agent.domain.levels import level_label
from talent_agent.domain.schemas import CandidateAssessment, EvaluationReport, InterviewKit, utcnow
from talent_agent.ingestion.sections import extract_contacts

STATUS_TEXT = {"met": "Met", "partial": "Partial", "not_met": "Not met", "unclear": "Unclear"}
REC_TEXT = {"strong_yes": "Strong yes", "yes": "Yes", "maybe": "Maybe", "no": "No"}
NOT_SENT = "Test version: this pack was not sent to anyone. Download it and share it yourself."
_ID = re.compile(r"^[0-9a-f]{32}$")
INDIGO = (79, 70, 229)
SLATE = (31, 41, 55)
GREY = (100, 116, 139)
AMBER = (180, 83, 9)


class ForwardRecord(BaseModel):
    id: str
    evaluation_id: str
    candidate_id: str
    candidate_name: str
    filename: str
    job_title: str
    reviewer: str
    reason: str = ""
    include_contacts: bool = False
    forwarded_by: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    status: Literal["not_sent"] = "not_sent"  # placeholder until real sending exists


class ForwardError(Exception):
    """The candidate or evaluation does not exist, or the pack cannot be built."""


class ForwardLog:
    def __init__(self, folder: Path | str):
        self.folder = Path(folder)  # created on the first forward, never on start
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ public

    def create(
        self,
        report: EvaluationReport,
        candidate_id: str,
        *,
        reviewer: str,
        reason: str = "",
        include_contacts: bool = False,
        forwarded_by: str = "",
        resume_text: str = "",
    ) -> ForwardRecord:
        candidate = next((a for a in report.comparison.ranking if a.candidate_id == candidate_id), None)
        if candidate is None:
            raise ForwardError("Candidate not found in this evaluation.")
        record = ForwardRecord(
            id=uuid.uuid4().hex,
            evaluation_id=report.evaluation_id,
            candidate_id=candidate.candidate_id,
            candidate_name=candidate.candidate_name,
            filename=candidate.filename,
            job_title=report.job.title,
            reviewer=reviewer.strip(),
            reason=reason.strip(),
            include_contacts=include_contacts,
            forwarded_by=forwarded_by.strip(),
        )
        pdf = build_review_pack(report, candidate, record, resume_text)
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            _write_atomic(self.folder / f"{record.id}.pdf", pdf)
            records = self._read()
            records.append(record)
            _write_atomic(self.folder / "forwards.json", _dump(records).encode())
        return record

    def list(self) -> list[ForwardRecord]:
        with self._lock:
            return sorted(self._read(), key=lambda r: r.created_at, reverse=True)

    def pdf(self, forward_id: str) -> bytes | None:
        if not _ID.match(forward_id):  # only our own ids, never a path
            return None
        path = self.folder / f"{forward_id}.pdf"
        return path.read_bytes() if path.is_file() else None

    # ----------------------------------------------------------------- storage

    def _read(self) -> list[ForwardRecord]:
        path = self.folder / "forwards.json"
        if not path.is_file():
            return []
        try:
            return [ForwardRecord.model_validate(r) for r in json.loads(path.read_text(encoding="utf-8"))]
        except ValueError:
            return []


def _dump(records: list[ForwardRecord]) -> str:
    return json.dumps([r.model_dump(mode="json") for r in records], indent=2)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


# ---------------------------------------------------------------------- PDF


_PUNCTUATION = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
        "\u2022": "-", "\u2026": "...", "\u00a0": " ", "\u2192": "->", "\u2713": "v", "\u2714": "v",
        "\u26a0": "!", "\u00b7": "-",
    }
)  # fmt: skip


def pdf_text(value: object) -> str:
    """The built-in PDF fonts cover Western European characters only; others become close matches or '?'."""
    out = []
    for ch in str(value if value is not None else "").translate(_PUNCTUATION):
        try:
            ch.encode("latin-1")
            out.append(ch)
        except UnicodeEncodeError:
            plain = unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode()
            out.append(plain or "?")
    return "".join(out)


def hide_contacts(text: str, candidate: CandidateAssessment) -> str:
    """Removes email addresses, phone numbers and links from the resume text."""
    contacts = extract_contacts(text)
    values = {*contacts["emails"], *contacts["phones"], *contacts["links"], candidate.email, candidate.phone}
    for value in sorted((v for v in values if v), key=len, reverse=True):
        text = text.replace(value, "[hidden]")
    return text


def _kit_for(report: EvaluationReport, candidate_id: str) -> tuple[str, InterviewKit | None]:
    kits = {k.candidate_id: k for k in report.interview_kits}
    if candidate_id in kits:
        return "Interview questions for this candidate", kits[candidate_id]
    return "Interview questions for the role", kits.get(None)


def build_review_pack(
    report: EvaluationReport, candidate: CandidateAssessment, record: ForwardRecord, resume_text: str
) -> bytes:
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
    except ImportError as exc:  # fpdf2 is part of the dev extra: uv sync --extra dev
        raise ForwardError("The PDF tool (fpdf2) is not installed.") from exc

    class Pack(FPDF):
        def footer(self) -> None:
            self.set_y(-14)
            self.set_font("Helvetica", "", 8)
            self.set_text_color(*GREY)
            self.cell(0, 5, pdf_text(f"Confidential candidate information - {NOT_SENT}"), align="L")
            self.cell(0, 5, f"Page {self.page_no()}", align="R")

    pdf = Pack(format="A4")
    pdf.set_title(pdf_text(f"Review pack - {candidate.candidate_name}"))
    pdf.set_author("Talentenza")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(18, 16, 18)
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin
    nl = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT}

    def heading(text: str, size: int = 13) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", size)
        pdf.set_text_color(*INDIGO)
        pdf.multi_cell(width, 7, pdf_text(text), align="L", **nl)
        pdf.set_draw_color(221, 226, 238)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + width, pdf.get_y())
        pdf.ln(2)
        pdf.set_text_color(*SLATE)

    def text(value: str, bold: bool = False, size: int = 10, color: tuple[int, int, int] = SLATE) -> None:
        pdf.set_font("Helvetica", "B" if bold else "", size)
        pdf.set_text_color(*color)
        pdf.multi_cell(width, 5.2, pdf_text(value), align="L", **nl)

    def field(label: str, value: str) -> None:
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(*GREY)
        pdf.cell(42, 6, pdf_text(label))
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(*SLATE)
        pdf.multi_cell(width - 42, 6, pdf_text(value), align="L", **nl)

    def bullets(label: str, items: list[str]) -> None:
        if not items:
            return
        text(label, bold=True)
        for item in items:
            text(f"  - {item}")
        pdf.ln(1)

    # Title block
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*INDIGO)
    pdf.cell(0, 5, "TALENTENZA  |  CANDIDATE REVIEW PACK", **nl)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*SLATE)
    pdf.multi_cell(width, 10, pdf_text(candidate.candidate_name), align="L", **nl)
    text(
        f"{report.job.title}  -  rank {candidate.rank} of {len(report.comparison.ranking)}",
        color=GREY,
        size=11,
    )
    pdf.ln(2)
    text(NOT_SENT, bold=True, size=9, color=AMBER)

    heading("Forwarded for review")
    field("For", record.reviewer)
    if record.forwarded_by:
        field("From", record.forwarded_by)
    field("Date", record.created_at.strftime("%d %b %Y, %H:%M UTC"))
    field("Reason", record.reason or "-")

    heading("Summary")
    field("Score", f"{candidate.score:.0f} / 100")
    field("Must-have coverage", f"{candidate.must_have_coverage:.0%}")
    field("Recommendation", REC_TEXT.get(candidate.recommendation.value, candidate.recommendation.value))
    field("Experience", f"{candidate.years_experience:g} years" if candidate.years_experience else "-")
    field("Evidence verified", f"{candidate.evidence_verification_rate:.0%}")
    field("Resume file", candidate.filename)
    if record.include_contacts:
        found = extract_contacts(resume_text) if resume_text else {"emails": [], "phones": []}
        field("Email", candidate.email or next(iter(found["emails"]), "-"))
        field("Phone", candidate.phone or next(iter(found["phones"]), "-"))
    else:
        field("Contact details", "Hidden in this pack")
    for d in candidate.possible_duplicates:
        pdf.ln(1)
        text(
            f"Possible duplicate of {d.candidate_name} ({d.filename}): same {', '.join(d.reasons)}.",
            bold=True,
            color=AMBER,
        )

    heading("Assessment")
    bullets("Strengths", candidate.strengths)
    bullets("Gaps", candidate.gaps)
    bullets("To verify in interview", candidate.risks)

    heading("Requirements and evidence")
    requirements = {r.id: r for r in report.job.requirements}
    for ra in candidate.assessments:
        req = requirements.get(ra.requirement_id)
        importance = req.importance.value.replace("_", " ") if req else ""
        status = STATUS_TEXT.get(ra.status.value, ra.status.value)
        level = f", level {level_label(ra.level)}" if ra.level is not None else ""
        text(
            f"{ra.requirement_id}  {status}{level}  ({importance}, confidence {ra.confidence:.0%})", bold=True
        )
        if req:
            text(req.description, color=GREY, size=9)
        for e in ra.evidence:
            mark = "verified" if e.verified else "not verified"
            if e.supports is not None:
                mark += ", supports the requirement" if e.supports else ", does not support the requirement"
            text(f'  "{e.quote}"  [{mark}]', size=9)
        if ra.flag:
            text(f"  {ra.flag}", size=9, color=AMBER)
        if not ra.evidence and ra.reasoning:
            text(f"  {ra.reasoning}", size=9)
        pdf.ln(1.5)

    title, kit = _kit_for(report, candidate.candidate_id)
    if kit and kit.questions:
        heading(title)
        for i, q in enumerate(kit.questions, start=1):
            text(f"{i}. {q.question}", bold=True, size=10)
            if q.strong_answer_signals:
                text("Strong answer: " + "; ".join(q.strong_answer_signals), color=GREY, size=9)
            pdf.ln(1)

    heading("Original resume")
    if resume_text.strip():
        shown = resume_text if record.include_contacts else hide_contacts(resume_text, candidate)
        if not record.include_contacts:
            text("Email addresses, phone numbers and links are hidden.", color=GREY, size=9)
            pdf.ln(1)
        pdf.set_font("Courier", "", 8.5)
        pdf.set_text_color(*SLATE)
        pdf.multi_cell(width, 4.2, pdf_text(shown), align="L", **nl)
    else:
        text(f"The resume text is not available here. File: {candidate.filename}", color=GREY)

    pdf.ln(4)
    text(report.disclaimer, color=GREY, size=8)
    return bytes(pdf.output())
