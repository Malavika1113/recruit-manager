"""Heuristic resume section detection and deterministic contact extraction."""

from __future__ import annotations

import re

# canonical section -> heading variants (lower-case)
SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "professional summary", "profile", "about me", "objective", "career objective"),
    "experience": (
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "work history",
        "career history",
        "relevant experience",
    ),
    "skills": (
        "skills",
        "technical skills",
        "core skills",
        "key skills",
        "core competencies",
        "competencies",
        "technologies",
        "tech stack",
        "tools",
    ),
    "education": ("education", "academic background", "qualifications", "academic qualifications"),
    "certifications": ("certifications", "certificates", "licenses", "licenses & certifications"),
    "projects": ("projects", "personal projects", "key projects", "selected projects", "open source"),
    "publications": ("publications", "papers", "talks"),
    "awards": ("awards", "honors", "achievements", "honours"),
    "languages": ("languages",),
    "volunteering": ("volunteering", "volunteer experience"),
}

_HEADING_LOOKUP = {alias: canon for canon, aliases in SECTION_ALIASES.items() for alias in aliases}
_MAX_HEADING_WORDS = 5


def _heading_of(line: str) -> str | None:
    cleaned = re.sub(r"[#*_:|]+", " ", line).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned.split()) > _MAX_HEADING_WORDS:
        return None
    return _HEADING_LOOKUP.get(cleaned)


def split_sections(text: str) -> dict[str, str]:
    """Split resume text into canonical sections. Text before the first heading is 'header'."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.split("\n"):
        heading = _heading_of(line)
        if heading:
            current = heading
            sections.setdefault(current, [])
            continue
        sections[current].append(line)
    result = {name: "\n".join(lines).strip() for name, lines in sections.items()}
    return {k: v for k, v in result.items() if v}


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# Digits with the usual separators (spaces, dots, dashes, brackets) on one line, in any grouping:
# "+44 20 7946 0106", "+91 98450 00107", "(555) 010-0199", "+33 6 00 00 01 03". Kept if 9-15 digits.
_PHONE = re.compile(r"(?<![\w+])\+?\(?\d[\d \t().\-]{6,22}\d(?!\w)")
PHONE_DIGITS = (9, 15)  # E.164 allows at most 15; fewer than 9 is more likely a date or another number
_URL = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com|gitlab\.com)/[\w\-/.%]+", re.I)


_NAME_LINE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ'’.\-]+(?: [A-Za-zÀ-ÖØ-öø-ÿ'’.\-]+){1,3}$")


def guess_name(text: str, filename: str) -> str:
    """Best-effort candidate name without an LLM: first short 'Firstname Lastname' line, else the filename."""
    for line in text.split("\n")[:8]:
        line = line.strip()
        if line and _NAME_LINE.match(line) and not _heading_of(line):
            return line
    stem = re.sub(r"[_\-.]+", " ", filename.rsplit(".", 1)[0]).strip()
    return stem.title() or "Unknown candidate"


def extract_contacts(text: str) -> dict[str, list[str]]:
    head = text[:2000]  # contact details live at the top of a resume
    low, high = PHONE_DIGITS
    phones = [p.strip() for p in _PHONE.findall(head) if low <= sum(ch.isdigit() for ch in p) <= high]
    return {
        "emails": sorted(set(_EMAIL.findall(text))),
        "phones": list(dict.fromkeys(phones)),
        "links": sorted(set(_URL.findall(text))),
    }
