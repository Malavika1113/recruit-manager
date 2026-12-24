"""Evidence levels 0-5: how well a resume shows the *kind* of experience a requirement asks for.

The LLM answers three questions (same subject? same kind of work? full depth and years?); the level follows
from the answers in fixed code, so equal answers can never give different levels. ``met / partial / not_met``
follow from the level, so the matrix, the review pack and reports saved before levels existed keep working.
"""

from __future__ import annotations

from talent_agent.domain.schemas import (
    ActivityMatch,
    ExperienceType,
    MatchStatus,
    Requirement,
    RequirementAssessment,
    SubjectMatch,
)

MAX_LEVEL = 5
MET_LEVEL = 4  # from this level a requirement counts as met, and its quotes get the support check
PARTIAL_LEVEL = 3

LEVEL_TEXT = {
    5: "direct match",
    4: "same work, smaller scope or fewer years",
    3: "related work",
    2: "near it, but not the required work",
    1: "incidental mention",
    0: "no evidence",
}
EXPERIENCE_TEXT = {
    ExperienceType.hands_on: "hands-on",
    ExperienceType.operational: "operational",
    ExperienceType.building: "building",
    ExperienceType.design: "design / architecture",
    ExperienceType.leadership: "leadership",
    ExperienceType.knowledge: "knowledge",
    ExperienceType.other: "other",
}
# For answers that carry only a status (older clients): the same credit as before levels existed.
_LEVEL_FOR_STATUS = {MatchStatus.met: 5, MatchStatus.partial: 3, MatchStatus.not_met: 0}


def level_from_answers(a: RequirementAssessment) -> int | None:
    """The level that follows from the three answers, or None if they were not given."""
    if a.subject_match is None or a.activity_match is None:
        return None
    same_subject = a.subject_match == SubjectMatch.same
    if a.subject_match == SubjectMatch.none or a.activity_match == ActivityMatch.none:
        return 0
    if a.activity_match == ActivityMatch.same_kind:
        if not same_subject:
            return 3
        return 5 if a.full_depth else 4
    if a.activity_match == ActivityMatch.near:
        return 2 if same_subject else 1
    return 1 if same_subject else 0  # only mentioned


def judged(a: RequirementAssessment) -> RequirementAssessment:
    """First step for a fresh LLM answer: the three answers decide, not a level it may have added."""
    level = level_from_answers(a)
    return with_level(a if level is None else a.model_copy(update={"level": level}))


def status_for_level(level: int) -> MatchStatus:
    if level >= MET_LEVEL:
        return MatchStatus.met
    return MatchStatus.partial if level == PARTIAL_LEVEL else MatchStatus.not_met


def level_label(level: int | None) -> str:
    """E.g. ``1/5: incidental mention``. Empty for 'unclear' and for reports saved before levels."""
    return "" if level is None else f"{level}/{MAX_LEVEL}: {LEVEL_TEXT[level]}"


def experience_label(req: Requirement) -> str:
    """E.g. ``operational experience with Kubernetes``. Empty when the job analysis has no type."""
    if req.experience_type is None or req.experience_type == ExperienceType.other:
        return ""
    subject = f" with {req.subject}" if req.subject else ""
    return f"{EXPERIENCE_TEXT[req.experience_type]} experience{subject}"


def with_level(a: RequirementAssessment) -> RequirementAssessment:
    """Make level and status agree. The level decides; 'unclear' is kept only when nothing was found."""
    level = a.level
    if a.status == MatchStatus.unclear and not level:
        return a.model_copy(update={"level": None})
    if level is None:
        level = _LEVEL_FOR_STATUS[a.status]
    return a.model_copy(update={"level": level, "status": status_for_level(level)})


def lowered(a: RequirementAssessment, level: int, **update) -> RequirementAssessment:
    """The same assessment at a lower level, with less confidence."""
    return a.model_copy(
        update={
            "level": level,
            "status": status_for_level(level),
            "confidence": min(a.confidence, 0.4),
            **update,
        }
    )
