"""Grounding check: is each quote the LLM cited actually in the resume?

Unverified quotes are kept (flagged ``verified=False``) but a ``met`` status (level 4-5) that rests only on
unverified quotes is downgraded to ``partial`` (level 3) with lower confidence. This is the main guard
against hallucinated evidence. Whether a real quote *supports* the requirement is checked in ``support.py``.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from talent_agent.domain.levels import PARTIAL_LEVEL, lowered, with_level
from talent_agent.domain.schemas import MatchStatus, RequirementAssessment

MATCH_THRESHOLD = 90


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%+#.\s]", " ", text.lower())).strip()


def quote_in_text(quote: str, text_norm: str) -> bool:
    q = _norm(quote)
    if not q:
        return False
    if q in text_norm:
        return True
    return fuzz.partial_ratio(q, text_norm) >= MATCH_THRESHOLD


def verify_evidence(
    assessments: list[RequirementAssessment], resume_text: str
) -> tuple[list[RequirementAssessment], float]:
    """Return assessments with verified flags set, and the share of quotes that were verified."""
    text_norm = _norm(resume_text)
    total = verified = 0
    out: list[RequirementAssessment] = []
    for a in map(with_level, assessments):
        evidence = []
        for ev in a.evidence:
            ok = quote_in_text(ev.quote, text_norm)
            total += 1
            verified += ok
            # Fields set by the system never come from the model's own answer
            evidence.append(ev.model_copy(update={"verified": ok, "supports": None, "support_note": ""}))
        a = a.model_copy(update={"evidence": evidence, "flag": ""})
        if a.status == MatchStatus.met and evidence and not any(e.verified for e in evidence):
            note = " [Downgraded: cited evidence not found verbatim in resume.]"
            a = lowered(a, PARTIAL_LEVEL, reasoning=a.reasoning + note)
        elif a.status == MatchStatus.met and not evidence:
            a = a.model_copy(update={"confidence": min(a.confidence, 0.5)})
        out.append(a)
    return out, (verified / total if total else 0.0)
