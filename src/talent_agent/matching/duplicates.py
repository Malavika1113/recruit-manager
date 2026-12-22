"""Flags resumes in one ranking that may belong to the same person (same email, phone or name).

Nothing is merged or removed: two people can share a name, so a person decides. Deterministic, no LLM.
"""

from __future__ import annotations

import re
import unicodedata

from talent_agent.domain.schemas import CandidateAssessment, DuplicateMatch

MIN_PHONE_DIGITS = 9  # shorter numbers are too likely to match by accident
PHONE_TAIL = 9  # compare the last 9 digits, so "+44 20 7946 0106" matches "020 7946 0106"


def normalize_email(email: str | None) -> str:
    return (email or "").strip().lower()


def normalize_phone(phone: str | None) -> str:
    digits = re.sub(r"\D", "", phone or "")
    return digits[-PHONE_TAIL:] if len(digits) >= MIN_PHONE_DIGITS else ""


def normalize_name(name: str | None) -> str:
    """Case, accents, punctuation and word order are ignored: "Rossi, Giulia" == "giulia rossi"."""
    text = unicodedata.normalize("NFKD", name or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    words = re.findall(r"[^\W_]+", text)  # letters and digits in any script
    return " ".join(sorted(words)) if len(words) >= 2 else ""  # a single word is too weak to match on


def _keys(a: CandidateAssessment) -> dict[str, str]:
    return {
        "email": normalize_email(a.email),
        "phone": normalize_phone(a.phone),
        "name": normalize_name(a.candidate_name),
    }


def flag_duplicates(ranking: list[CandidateAssessment]) -> list[CandidateAssessment]:
    """Returns the ranking (same order) with ``possible_duplicates`` filled in for every entry."""
    keys = [_keys(a) for a in ranking]
    flagged = []
    for i, a in enumerate(ranking):
        matches = []
        for j, other in enumerate(ranking):
            if i == j:
                continue
            reasons = [field for field, value in keys[i].items() if value and value == keys[j][field]]
            if reasons:
                matches.append(
                    DuplicateMatch(
                        candidate_id=other.candidate_id,
                        candidate_name=other.candidate_name,
                        filename=other.filename,
                        reasons=reasons,
                    )
                )
        flagged.append(a.model_copy(update={"possible_duplicates": matches}))
    return flagged


def interview_shortlist(ranking: list[CandidateAssessment], n: int) -> list[CandidateAssessment]:
    """The top ``n`` candidates for interview questions, counting possible duplicates once: a resume
    flagged as a possible duplicate of a higher-ranked one gives its place to the next candidate."""
    chosen: list[CandidateAssessment] = []
    for a in ranking:
        if len(chosen) >= n:
            break
        if not {d.candidate_id for d in a.possible_duplicates} & {c.candidate_id for c in chosen}:
            chosen.append(a)
    return chosen
