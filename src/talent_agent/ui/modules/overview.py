"""Hiring Operations landing page: what the module does, a live summary of each roles page, and links."""

from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st

from talent_agent.ui.common import api, safe

OPEN_PAGE = "views/open_roles.py"
CLOSED_PAGE = "views/closed_roles.py"
UPCOMING_PAGE = "views/upcoming_roles.py"
BUSY = {"queued", "evaluating"}
NEEDS_INPUT = {"failed", "missing_job", "no_resumes", "needs_llm"}

STEPS = [
    (":material/event:", "Plan", "Save upcoming roles with a planned start date."),
    (
        ":material/fact_check:",
        "Screen",
        "Activate a role. Its resumes are scored against the job description, with evidence.",
    ),
    (
        ":material/groups:",
        "Review",
        "Compare candidates, check possible duplicates and forward a review pack.",
    ),
    (":material/inventory_2:", "Close", "Archive the role when it is filled. Reopen it at any time."),
]


@dataclass
class Summary:
    open: list[dict] = field(default_factory=list)
    upcoming: list[dict] = field(default_factory=list)
    closed: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def render() -> None:
    st.title("Hiring Operations", anchor=False)
    st.markdown(
        "Screen resumes against your job descriptions with evidence for every score, compare candidates "
        "side by side, and manage each role from planning to closing."
    )
    st.caption("Scores are decision support. A human makes every hiring decision.")

    data = _load()
    if data.errors:
        st.warning("Some figures could not be loaded: " + "; ".join(safe(e) for e in data.errors))

    left, middle, right = st.columns(3, gap="medium")
    with left:
        _open_card(data.open)
    with middle:
        _upcoming_card(data.upcoming)
    with right:
        _closed_card(data.closed)

    _attention(data)

    st.subheader("How it works", anchor=False)
    for column, (icon, title, text) in zip(st.columns(len(STEPS), gap="medium"), STEPS, strict=True):
        with column:
            st.markdown(f"**{icon} {title}**")
            st.caption(text)


def _load() -> Summary:
    data = Summary()
    for name, path in (
        ("open", "/api/v1/roles"),
        ("upcoming", "/api/v1/upcoming-roles"),
        ("closed", "/api/v1/closed-roles"),
    ):
        try:
            setattr(data, name, api("GET", path).json())
        except Exception as exc:
            data.errors.append(f"{name} roles ({exc})")
    return data


# ------------------------------------------------------------------------------------ cards


def _card(icon: str, title: str, count: int, detail: str, text: str, page: str, link: str) -> None:
    with st.container(border=True, height="stretch"):
        st.metric(title, count, icon=icon)
        st.caption(detail)
        st.markdown(text)
        st.page_link(page, label=link, icon=":material/arrow_forward:")


def _open_card(roles: list[dict]) -> None:
    resumes = sum(r["resume_count"] for r in roles)
    busy = sum(r["status"] in BUSY for r in roles)
    detail = f"{resumes} resume{'s' if resumes != 1 else ''}"
    detail += f" · {busy} being evaluated" if busy else " · all up to date" if roles else ""
    _card(
        ":material/work:",
        "Open roles",
        len(roles),
        detail,
        "Active roles with rankings, reports, review packs and semantic search.",
        OPEN_PAGE,
        "Go to Open roles",
    )


def _upcoming_card(roles: list[dict]) -> None:
    due = sum(r["due"] for r in roles)
    dated = [r for r in roles if r["planned_start"] and not r["due"]]
    if due:
        detail = f"{due} due to start"
    elif dated:
        nxt = min(dated, key=lambda r: r["planned_start"])
        detail = f"Next: {safe(nxt['title'])} on {nxt['planned_start']}"
    else:
        detail = "Nothing planned yet"
    _card(
        ":material/event:",
        "Upcoming roles",
        len(roles),
        detail,
        "Roles planned for later, with a start date. Activate them when you need them.",
        UPCOMING_PAGE,
        "Go to Upcoming roles",
    )


def _closed_card(roles: list[dict]) -> None:
    past = sum(r["past_retention"] for r in roles)
    detail = f"{past} past retention: review" if past else ("All within retention" if roles else "None yet")
    _card(
        ":material/inventory_2:",
        "Closed roles",
        len(roles),
        detail,
        "Filled, cancelled or on-hold roles. Archived, not deleted, and can be reopened.",
        CLOSED_PAGE,
        "Go to Closed roles",
    )


# -------------------------------------------------------------------------------- attention


def _attention(data: Summary) -> None:
    items = []
    for r in data.upcoming:
        if r["due"]:
            items.append(
                (
                    f"**{safe(r['title'])}** reached its planned start date. Activate it when ready.",
                    UPCOMING_PAGE,
                )
            )
    for r in data.open:
        if r["status"] in NEEDS_INPUT:
            reason = {
                "failed": "could not be evaluated",
                "missing_job": "has no job description",
                "no_resumes": "has no resumes yet",
                "needs_llm": "is waiting for an AI model",
            }[r["status"]]
            items.append((f"**{safe(r['title'])}** {reason}.", OPEN_PAGE))
    for r in data.closed:
        if r["past_retention"]:
            items.append(
                (
                    f"**{safe(r['title'])}** is past its retention period. Review whether its data is still needed.",
                    CLOSED_PAGE,
                )
            )

    st.subheader("Needs your attention", anchor=False)
    if not items:
        st.caption("Nothing needs your attention right now.")
        return
    with st.container(border=True):
        for text, _ in items:
            st.markdown(f"• {text}")
        pages = dict.fromkeys(page for _, page in items)
        for column, page in zip(st.columns(len(pages)), pages, strict=True):
            with column:
                st.page_link(page, label=_LINKS[page], icon=":material/arrow_forward:")


_LINKS = {OPEN_PAGE: "Open roles", UPCOMING_PAGE: "Upcoming roles", CLOSED_PAGE: "Closed roles"}
