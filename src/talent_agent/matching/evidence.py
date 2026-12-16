"""Grounding check: is each quote the LLM cited actually in the resume?

Unverified quotes are kept (flagged ``verified=False``) but a ``met`` status that rests only on
unverified quotes is downgraded to ``partial`` with lower confidence. This is the main guard against
hallucinated evidence.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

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
    for a in assessments:
        evidence = []
        for ev in a.evidence:
            ok = quote_in_text(ev.quote, text_norm)
            total += 1
            verified += ok
            evidence.append(ev.model_copy(update={"verified": ok}))
        update: dict = {"evidence": evidence}
        if a.status == MatchStatus.met and evidence and not any(e.verified for e in evidence):
            update |= {
                "status": MatchStatus.partial,
                "confidence": min(a.confidence, 0.4),
                "reasoning": a.reasoning + " [Downgraded: cited evidence not found verbatim in resume.]",
            }
        elif a.status == MatchStatus.met and not evidence:
            update |= {"confidence": min(a.confidence, 0.5)}
        out.append(a.model_copy(update=update))
    return out, (verified / total if total else 0.0)
