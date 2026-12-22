"""Upcoming roles: job descriptions saved ahead of time, with a planned start date on a calendar.

They are not evaluated. Nothing starts by itself: when a role is needed, Activate moves it to Open roles.
"""

from __future__ import annotations

from datetime import date, timedelta
from urllib.parse import quote

import pandas as pd
import streamlit as st

from talent_agent.ui import login
from talent_agent.ui.common import api, safe


def render() -> None:
    st.caption(
        "Roles you plan to hire for. They are saved but not evaluated. Pick a planned start date on the "
        "calendar; nothing starts by itself. When you need the role, click Activate and it moves to Open roles."
    )
    if message := st.session_state.pop("ta-up-msg", None):
        st.success(message)
    try:
        roles = api("GET", "/api/v1/upcoming-roles").json()
    except Exception as exc:
        st.error(f"Could not load upcoming roles: {safe(exc)}")
        return
    due = [r for r in roles if r["due"]]
    if due:
        st.warning(
            f"**{len(due)} role(s) reached their planned start date:** "
            + ", ".join(safe(r["title"]) for r in due)
            + ". Activate them when you are ready."
        )
    _add_form()
    if not roles:
        st.info("No upcoming roles yet. Add one above.")
        return
    _roles_table(roles)
    _role_details(roles)


def starts_label(planned: str | None, today: date | None = None) -> str:
    if not planned:
        return "No date yet"
    days = (date.fromisoformat(planned) - (today or date.today())).days
    if days > 1:
        return f"In {days} days"
    if days == 1:
        return "Tomorrow"
    if days == 0:
        return "⏰ Today: due"
    return f"⏰ Due ({-days} day{'s' if days < -1 else ''} ago)"


# --------------------------------------------------------------------------------- add


def _add_form() -> None:
    with st.expander("➕ Add upcoming role"):
        with st.form("ta-up-add", border=False, clear_on_submit=False):
            name = st.text_input(
                "Folder name",
                placeholder="data-engineer",
                max_chars=100,
                key="ta-up-name",
                help="Short name for the role's folder: letters, numbers, spaces, '-', '_' or '.'.",
            )
            planned = st.date_input(
                "Planned start date",
                value=date.today() + timedelta(days=30),
                min_value=date.today(),
                format="YYYY-MM-DD",
                key="ta-up-new-date",
            )
            jd = st.text_area(
                "Job description",
                height=220,
                placeholder="Paste the full job description ...",
                max_chars=50_000,
                key="ta-up-jd",
            )
            note = st.text_input(
                "Note (optional)", max_chars=500, placeholder="Budget approved for Q2", key="ta-up-note"
            )
            submitted = st.form_submit_button("Save upcoming role", type="primary")
        if submitted:
            try:
                saved = api(
                    "POST",
                    "/api/v1/upcoming-roles",
                    json={
                        "role": name.strip(),
                        "job_description": jd,
                        "planned_start": planned.isoformat() if planned else None,
                        "note": note,
                        "created_by": login.current_user() or "",
                    },
                ).json()
            except Exception as exc:
                st.error(f"Could not save the role: {safe(exc)}")
            else:
                st.session_state["ta-up-msg"] = f"**{saved['title']}** was saved as an upcoming role" + (
                    f" (planned start {saved['planned_start']})." if saved["planned_start"] else "."
                )
                st.rerun()


# ------------------------------------------------------------------------------- list


def _roles_table(roles: list[dict]) -> None:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Role": r["title"],
                    "Folder": r["role"],
                    "Planned start": r["planned_start"] or "",
                    "Starts": starts_label(r["planned_start"]),
                    "Resumes": r["resume_count"],
                    "Note": r["note"],
                }
                for r in roles
            ]
        ),
        hide_index=True,
        width="stretch",
    )


def _role_details(roles: list[dict]) -> None:
    by_folder = {r["role"]: r for r in roles}
    role = by_folder[
        st.selectbox(
            "Upcoming role",
            list(by_folder),
            format_func=lambda f: f"{by_folder[f]['title']}  ({f})",
            key="ta-up-pick",
        )
    ]
    path = quote(role["role"], safe="")
    st.subheader(safe(role["title"]))
    if role["created_by"] or role["created_at"]:
        st.caption(
            "Added"
            + (f" by {safe(role['created_by'])}" if role["created_by"] else "")
            + (f" on {role['created_at'][:10]}" if role["created_at"] else "")
        )
    with st.expander("Job description"):
        try:
            st.text(api("GET", f"/api/v1/upcoming-roles/{path}/job").text)
        except Exception as exc:
            st.error(safe(exc))

    with st.form(f"ta-up-plan-{role['role']}", border=False):
        current = date.fromisoformat(role["planned_start"]) if role["planned_start"] else None
        planned = st.date_input(
            "Planned start date", value=current, format="YYYY-MM-DD", key=f"ta-up-date-{role['role']}"
        )
        note = st.text_input("Note", value=role["note"], max_chars=500, key=f"ta-up-note-{role['role']}")
        if st.form_submit_button("Save date and note"):
            try:
                api(
                    "PATCH",
                    f"/api/v1/upcoming-roles/{path}",
                    json={"planned_start": planned.isoformat() if planned else None, "note": note},
                )
            except Exception as exc:
                st.error(f"Could not save: {safe(exc)}")
            else:
                st.session_state["ta-up-msg"] = f"Plan for **{role['title']}** saved."
                st.rerun()

    # Folder names only allow letters, numbers, spaces, "-", "_" and ".", so they are safe in a code span
    st.caption(
        "To add resumes before activating, put them in this role's folder: "
        f"`_upcoming/{role['role']}/resumes/` inside the inbox folder."
    )
    if role["resume_count"]:
        st.caption(
            f"This role has {role['resume_count']} resume(s): activating it starts their evaluation with the AI model."
        )
    if st.button(
        "▶ Activate role",
        key="ta-up-activate",
        type="primary",
        disabled=not role["has_job"],
        help="Moves the role to Open roles.",
    ):
        try:
            api("POST", f"/api/v1/upcoming-roles/{path}/activate")
        except Exception as exc:
            st.error(f"Could not activate the role: {safe(exc)}")
        else:
            st.session_state["ta-up-msg"] = f"**{role['title']}** is now an open role (see Open roles)."
            st.rerun()
