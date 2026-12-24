"""Title fairness check: the same work under a different job title should score about the same.

Compares pairs of resumes in a saved report whose work history is identical and whose job titles differ
(see ``sample_data/title_fairness/``). A pair passes when the scores are within ``max_score_gap`` points
and the recommendation is the same. Requirements whose status or level differs are listed to help explain a gap.

Offline: it only reads a report that was already produced; it calls no AI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from talent_agent.domain.schemas import CandidateAssessment


class TitlePair(BaseModel):
    a: str = Field(description="Resume file name of the first version.")
    b: str = Field(description="Resume file name of the second version.")
    titles: list[str] = Field(default_factory=list, description="The two job titles, for display.")


class TitleCheckConfig(BaseModel):
    description: str = ""
    max_score_gap: float = Field(default=5.0, ge=0, le=100)
    pairs: list[TitlePair]


@dataclass
class PairResult:
    pair: TitlePair
    passed: bool
    score_a: float | None = None
    score_b: float | None = None
    recommendation_a: str | None = None
    recommendation_b: str | None = None
    differing_requirements: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # files of the pair that are not in the report

    @property
    def gap(self) -> float | None:
        if self.score_a is None or self.score_b is None:
            return None
        return round(abs(self.score_a - self.score_b), 1)


def check_title_pairs(ranking: list[CandidateAssessment], config: TitleCheckConfig) -> list[PairResult]:
    by_file = {a.filename: a for a in ranking}
    results = []
    for pair in config.pairs:
        first, second = by_file.get(pair.a), by_file.get(pair.b)
        missing = [name for name, found in ((pair.a, first), (pair.b, second)) if found is None]
        if missing:
            results.append(PairResult(pair=pair, passed=False, missing=missing))
            continue
        judged = {r.requirement_id: (r.status, r.level) for r in second.assessments}
        differing = [
            r.requirement_id for r in first.assessments if judged.get(r.requirement_id) != (r.status, r.level)
        ]
        result = PairResult(
            pair=pair,
            passed=False,
            score_a=first.score,
            score_b=second.score,
            recommendation_a=first.recommendation.value,
            recommendation_b=second.recommendation.value,
            differing_requirements=differing,
        )
        result.passed = result.gap <= config.max_score_gap and first.recommendation == second.recommendation
        results.append(result)
    return results
