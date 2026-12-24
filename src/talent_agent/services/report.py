"""Render an EvaluationReport as Markdown (used by the API, MCP tools, CLI and UI downloads)."""

from __future__ import annotations

from talent_agent.domain.levels import EXPERIENCE_TEXT, level_label
from talent_agent.domain.schemas import EvaluationReport, EvidenceQuote, MatchStatus

STATUS_ICON = {
    MatchStatus.met: "✅",
    MatchStatus.partial: "🟡",
    MatchStatus.not_met: "❌",
    MatchStatus.unclear: "❔",
}
REC_LABEL = {"strong_yes": "Strong yes", "yes": "Yes", "maybe": "Maybe", "no": "No"}


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _quote(e: EvidenceQuote) -> str:
    if not e.verified:
        mark = "⚠ unverified"
    elif e.supports is None:
        mark = "✔"
    else:
        mark = "✅ supports" if e.supports else "⚠ does not support"
    note = f" ({_cell(e.support_note)})" if e.supports is False and e.support_note else ""
    return f"{mark} “{_cell(e.quote)}”{note}"


def render_markdown(report: EvaluationReport, include_questions: bool = True) -> str:
    job, comp = report.job, report.comparison
    req_by_id = {r.id: r for r in job.requirements}
    out: list[str] = [f"# Candidate evaluation: {job.title}", ""]
    out += [f"_Evaluation `{report.evaluation_id}` · {report.created_at:%Y-%m-%d %H:%M} UTC_", ""]
    out += [f"> {report.disclaimer}", ""]

    # Ranking
    out += [
        "## Ranking",
        "",
        "| # | Candidate | Score | Must-have | Recommendation | Years | Evidence verified |",
    ]
    out += ["|---|---|---|---|---|---|---|"]
    for a in comp.ranking:
        out.append(
            f"| {a.rank} | {_cell(a.candidate_name)} | {a.score:.0f} | {a.must_have_coverage:.0%} | "
            f"{REC_LABEL[a.recommendation.value]} | {a.years_experience if a.years_experience is not None else '-'} | "
            f"{a.evidence_verification_rate:.0%} |"
        )
    out.append("")

    pairs, seen = [], set()
    for a in comp.ranking:
        for d in a.possible_duplicates:
            key = frozenset((a.candidate_id, d.candidate_id))
            if key not in seen:
                seen.add(key)
                pairs.append(
                    f"- {a.candidate_name} ({a.filename}) and {d.candidate_name} ({d.filename}): "
                    f"same {', '.join(d.reasons)}"
                )
    if pairs:
        out += [
            "## ⚠ Possible duplicates",
            "",
            "These resumes share an email, phone or name and may be the same person. Nothing was merged; "
            "please check and keep one resume per person.",
            "",
            *pairs,
            "",
        ]

    if comp.narrative:
        out += ["## Summary", "", comp.narrative.executive_summary, ""]
        if comp.narrative.differentiators:
            out += ["**Differentiators**", ""] + [f"- {d}" for d in comp.narrative.differentiators] + [""]
        if comp.narrative.hiring_considerations:
            out += (
                ["**Considerations**", ""] + [f"- {d}" for d in comp.narrative.hiring_considerations] + [""]
            )

    if any(r.experience_type for r in job.requirements):
        out += ["## How the job was understood", ""]
        out += [
            "| Requirement | Experience asked for | Counts, e.g. | Does not count, e.g. |",
            "|---|---|---|---|",
        ]
        for r in job.requirements:
            kind = EXPERIENCE_TEXT[r.experience_type] if r.experience_type else "-"
            out.append(
                f"| {r.id}: {_cell(r.description)} | {kind}{f': {_cell(r.subject)}' if r.subject else ''} | "
                f"{_cell('; '.join(r.accepted_activities)) or '-'} | "
                f"{_cell('; '.join(r.excluded_activities)) or '-'} |"
            )
        out.append("")

    # Requirement matrix
    if comp.ranking:
        all_names = [a.candidate_name for a in comp.ranking]
        names = [
            _cell(
                a.candidate_name
                if all_names.count(a.candidate_name) == 1
                else f"{a.candidate_name} ({a.filename})"
            )
            for a in comp.ranking
        ]
        out += ["## Requirement matrix", "", "| Requirement | Importance | " + " | ".join(names) + " |"]
        out += ["|---|---|" + "---|" * len(names)]
        for rid, row in comp.matrix.items():
            req = req_by_id[rid]
            levels = {
                a.candidate_id: next((x.level for x in a.assessments if x.requirement_id == rid), None)
                for a in comp.ranking
            }
            cells = " | ".join(
                STATUS_ICON[row[cid]] + (f" {level}/5" if level is not None else "")
                for cid, level in levels.items()
            )
            out.append(
                f"| {rid}: {_cell(req.description)} | {req.importance.value.replace('_', ' ')} | {cells} |"
            )
        out += ["", "✅ met · 🟡 partial · ❌ not met · ❔ unclear", ""]

    # Per-candidate detail
    out += ["## Candidate detail", ""]
    for a in comp.ranking:
        out += [f"### {a.rank}. {a.candidate_name} ({a.filename})", ""]
        for d in a.possible_duplicates:
            out += [
                f"> ⚠ Possible duplicate of {d.candidate_name} ({d.filename}): same {', '.join(d.reasons)}.",
                "",
            ]
        for label, items in (("Strengths", a.strengths), ("Gaps", a.gaps), ("To verify", a.risks)):
            if items:
                out += [f"**{label}:** " + "; ".join(items), ""]
        out += ["| Req | Status | Level | Confidence | Evidence |", "|---|---|---|---|---|"]
        for ra in a.assessments:
            parts = [f"⚠ {_cell(ra.flag)}"] if ra.flag else []
            parts += [_quote(e) for e in ra.evidence]
            if not ra.evidence or (ra.level is not None and ra.level < 5):
                parts.append(_cell(ra.reasoning))  # say why it is not a full match
            level = level_label(ra.level) or "-"
            if ra.involvement:
                level += f" ({_cell(ra.involvement)})"
            out.append(
                f"| {ra.requirement_id} | {STATUS_ICON[ra.status]} {ra.status.value} | {level} | "
                f"{ra.confidence:.0%} | {'<br>'.join(parts)} |"
            )
        out.append("")

    if include_questions and report.interview_kits:
        out += ["## Interview kits", ""]
        for kit in report.interview_kits:
            out += [f"### {kit.candidate_name or 'Role-level questions (all candidates)'}", ""]
            for i, q in enumerate(kit.questions, start=1):
                reqs = f" · tests {', '.join(q.requirement_ids)}" if q.requirement_ids else ""
                out += [
                    f"{i}. **{q.question}**  ",
                    f"   _{q.category.value}, {q.difficulty}{reqs}_ — {q.rationale}",
                ]
                if q.strong_answer_signals:
                    out.append("   - Strong answer: " + "; ".join(q.strong_answer_signals))
            out.append("")

    if report.errors:
        out += ["## Processing warnings", ""] + [f"- {e}" for e in report.errors] + [""]
    return "\n".join(out)
