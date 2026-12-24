"""Hiring Operations module: evidence-based resume screening against job descriptions."""

from __future__ import annotations

import json
import time
from urllib.parse import quote

import pandas as pd
import streamlit as st

from talent_agent.domain.levels import EXPERIENCE_TEXT, level_label
from talent_agent.ui import login
from talent_agent.ui.common import api, safe

STATUS_ICON = {"met": "✅", "partial": "🟡", "not_met": "❌", "unclear": "❔"}
REC_LABEL = {"strong_yes": "🟢 Strong yes", "yes": "🟢 Yes", "maybe": "🟠 Maybe", "no": "🔴 No"}
ROLE_STATUS = {
    "up_to_date": "✅ Up to date",
    "queued": "🕒 Queued",
    "evaluating": "⏳ Evaluating…",
    "failed": "❌ Failed",
    "missing_job": "⚠ No job.md or job.txt",
    "no_resumes": "⚠ No resumes",
    "needs_llm": "⚠ No AI model configured",
}
BUSY = {"queued", "evaluating"}
CLOSE_REASON = {"filled": "Filled", "cancelled": "Cancelled", "on_hold": "On hold"}
POLL_SECONDS = 5
UPCOMING_PAGE = "views/upcoming_roles.py"


def render() -> None:
    st.caption("Evidence-based resume screening. Scores are decision support; a human decides.")
    roles_tab, upload_tab, reports_tab, forwarded_tab, search_tab = st.tabs(
        ["Roles", "Upload & evaluate", "Reports", "Forwarded", "Semantic search"]
    )
    with roles_tab:
        _roles_view()
    with upload_tab:
        _upload_view()
    with reports_tab:
        _reports_view()
    with forwarded_tab:
        _forwarded_view()
    with search_tab:
        _search_view()


# ------------------------------------------------------------------------------------- roles


def _roles_view() -> None:
    if message := st.session_state.pop("ta-role-msg", None):
        st.success(message)
    _due_upcoming_notice()
    _, button = st.columns([5, 1])
    refresh_help = "Load new or changed job descriptions and resumes from the role folders."
    if button.button("🔄 Refresh", key="ta-refresh", width="stretch", help=refresh_help):
        try:
            api("POST", "/api/v1/roles/refresh")
        except Exception as exc:
            st.error(safe(exc))
    busy = st.session_state.get("ta_roles_busy", False)
    # While a role is being evaluated the panel updates itself every few seconds.
    st.fragment(_roles_panel, run_every=POLL_SECONDS if busy else None)()


def _due_upcoming_notice() -> None:
    """Planned roles do not start by themselves, so remind here when one has reached its start date."""
    try:
        due = [r for r in api("GET", "/api/v1/upcoming-roles").json() if r["due"]]
    except Exception:
        return
    if due:
        names = ", ".join(safe(r["title"]) for r in due)
        st.info(f"**{len(due)} upcoming role(s) reached their planned start date:** {names}.")
        st.page_link(UPCOMING_PAGE, label="Go to Upcoming roles to activate them", icon=":material/event:")


def _roles_panel() -> None:
    try:
        roles = api("GET", "/api/v1/roles").json()
    except Exception as exc:
        st.error(f"Could not load roles: {safe(exc)}")
        return

    busy = any(r["status"] in BUSY for r in roles)
    if busy != st.session_state.get("ta_roles_busy", False):
        st.session_state["ta_roles_busy"] = busy
        st.rerun()  # switch automatic updates on or off

    if not roles:
        st.info("No roles found yet. Add a role folder to the inbox, then click Refresh.")
        return

    from_s3 = any(r.get("source") == "s3" for r in roles)  # the Source column only when S3 is used
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Role": r["title"],
                    "Folder": r["role"],
                    **({"Source": "S3" if r.get("source") == "s3" else "Local"} if from_s3 else {}),
                    "Resumes": r["resume_count"],
                    "Status": ROLE_STATUS.get(r["status"], r["status"])
                    + (" (showing previous results)" if r["stale"] else ""),
                    "Last evaluated": (r["updated_at"] or "")[:16].replace("T", " "),
                }
                for r in roles
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    by_folder = {r["role"]: r for r in roles}
    selected = st.selectbox(
        "Role",
        list(by_folder),
        format_func=lambda folder: f"{by_folder[folder]['title']}  ({folder})",
        key="ta-role",
    )
    role = by_folder[selected]

    st.subheader(safe(role["title"]))
    if role["error"]:
        st.error(safe(role["error"]))
    _close_role_form(role)
    with st.expander("Job description"):
        try:
            st.text(api("GET", f"/api/v1/roles/{quote(role['role'], safe='')}/job").text)
        except Exception as exc:
            st.error(safe(exc))

    if role["evaluation_id"]:
        if role["stale"]:
            st.warning("Showing the previous results. The updated files are being evaluated.")
        render_report(role["evaluation_id"], key="roles")
    elif role["status"] in BUSY:
        st.info("Evaluating. Results appear here when ready; with a local model this can take a while.")


# ---------------------------------------------------------------------------- close & reopen


def _load_closed() -> list[dict]:
    try:
        return api("GET", "/api/v1/closed-roles").json()
    except Exception:
        return []


def _close_role_form(role: dict) -> None:
    with st.expander("🔒 Close role"):
        if role["status"] in BUSY:
            st.info("This role is being evaluated. You can close it when the evaluation has finished.")
            return
        if role.get("source") == "s3":
            st.caption(
                "Use this when the role is filled or no longer needed. Its reports move to an archive and the "
                "role is no longer evaluated. Its files stay in the S3 bucket (Talentenza only reads it). "
                "You can reopen it."
            )
        else:
            st.caption(
                "Use this when the role is filled or no longer needed. The job description, resumes and "
                "reports move to an archive: nothing is deleted, it is not evaluated again, and you can reopen it."
            )
        ranking = []
        if role["evaluation_id"]:
            try:
                data = api("GET", f"/api/v1/evaluations/{role['evaluation_id']}").json()
                ranking = (data.get("report") or {}).get("comparison", {}).get("ranking", [])
            except Exception:
                ranking = []
        names = {a["candidate_id"]: a["candidate_name"] for a in ranking}
        form_key = f"ta-close-{role['role']}"
        with st.form(form_key, border=False):
            reason = st.selectbox(
                "Why is it closing?",
                list(CLOSE_REASON),
                format_func=CLOSE_REASON.get,
                key=f"{form_key}-reason",
            )
            hired = st.selectbox(
                "Who was hired? (if filled)",
                ["", *names],
                format_func=lambda cid: names.get(cid, "Not recorded"),
                key=f"{form_key}-hired",
            )
            note = st.text_area(
                "Note (optional)",
                placeholder="Offer accepted on 20 Dec",
                max_chars=500,
                key=f"{form_key}-note",
            )
            submitted = st.form_submit_button("Close role", type="primary")
        if submitted:
            try:
                closed = api(
                    "POST",
                    f"/api/v1/roles/{quote(role['role'], safe='')}/close",
                    json={
                        "reason": reason,
                        "hired_candidate_id": hired or None,
                        "note": note,
                        "closed_by": login.current_user() or "",
                    },
                ).json()
            except Exception as exc:
                st.error(f"Could not close the role: {safe(exc)}")
            else:
                st.session_state["ta-role-msg"] = (
                    f"**{closed['title']}** was closed and archived. It is kept until "
                    f"{closed['keep_until'][:10]} and can be reopened under Closed roles."
                )
                st.rerun()


def render_closed_roles() -> None:
    st.caption(
        "Roles that were filled, cancelled or put on hold. Their job description, resumes and reports are "
        "archived (nothing is deleted) and can be reopened."
    )
    if message := st.session_state.pop("ta-closed-msg", None):
        st.success(message)
    closed = _load_closed()
    past = [c for c in closed if c["past_retention"]]
    if past:
        st.warning(
            f"**{len(past)} closed role(s) are past their retention period:** "
            + ", ".join(f"{safe(c['title'])} (kept until {c['keep_until'][:10]})" for c in past)
            + ". Please review whether this candidate data is still needed. Deleting will come in a later version."
        )
    if not closed:
        st.info("No closed roles. Close a role from Open roles when it is filled or no longer needed.")
        return
    _closed_roles_view(closed)


def _closed_roles_view(closed: list[dict]) -> None:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Role": c["title"],
                    "Reason": CLOSE_REASON.get(c["reason"], c["reason"]),
                    "Hired": c["hired_candidate_name"] or "",
                    "Closed on": c["closed_at"][:10],
                    "Closed by": c["closed_by"],
                    "Keep until": c["keep_until"][:10],
                    "Retention": "⚠ Past retention: review" if c["past_retention"] else "Within retention",
                }
                for c in closed
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    by_id = {c["archive_id"]: c for c in closed}
    picked = by_id[
        st.selectbox(
            "Closed role",
            list(by_id),
            format_func=lambda i: f"{by_id[i]['title']} · closed {by_id[i]['closed_at'][:10]}",
            key="ta-closed-pick",
        )
    ]
    if picked["note"]:
        st.caption(f"Note: {safe(picked['note'])}")
    if st.button("↩ Reopen role", key="ta-reopen", help="Moves the role back to Open roles."):
        try:
            api("POST", f"/api/v1/closed-roles/{quote(picked['archive_id'], safe='')}/reopen")
        except Exception as exc:
            st.error(f"Could not reopen the role: {safe(exc)}")
        else:
            st.session_state["ta-closed-msg"] = (
                f"**{picked['title']}** was reopened. It is under Open roles again."
            )
            st.rerun()
    if picked["evaluation_id"] and st.toggle("Show its report (read-only)", key="ta-closed-show"):
        render_report(picked["evaluation_id"], key="closed", read_only=True)


# ------------------------------------------------------------------------------- manual run


def _upload_view() -> None:
    jd = st.text_area("Job description", height=260, placeholder="Paste the full job description ...")
    files = st.file_uploader(
        "Resumes (PDF, DOCX, TXT, MD)", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Run evaluation", type="primary", disabled=not (jd and files), key="ta-run"):
        multipart = [("files", (f.name, f.getvalue())) for f in files]
        try:
            accepted = api(
                "POST", "/api/v1/evaluations", data={"job_description": jd, "wait": "false"}, files=multipart
            ).json()
        except Exception as exc:
            st.error(safe(exc))
            st.stop()
        eid = accepted["evaluation_id"]
        with st.status(
            "Running the workflow: parse job → ingest resumes → match evidence → rank → interview kits"
        ):
            while True:
                summary = api("GET", f"/api/v1/evaluations/{eid}").json()["summary"]
                st.write(f"Status: **{summary['status']}**")
                if summary["status"] in {"completed", "failed"}:
                    break
                time.sleep(3)
        if summary["status"] == "failed":
            st.error(safe(summary.get("error")))
        else:
            st.session_state["ta_report_eid"] = eid
            st.success("Done. Open the Reports tab.")


# ---------------------------------------------------------------------------------- reports


def _reports_view() -> None:
    try:
        history = api("GET", "/api/v1/evaluations", params={"limit": 50}).json()
    except Exception as exc:
        st.error(safe(exc))
        return
    if not history:
        st.info("No evaluations yet.")
        return
    ids = [ev["evaluation_id"] for ev in history]
    labels = {
        ev["evaluation_id"]: f"{ev.get('job_title') or 'Untitled'} · {ev['status']} · "
        f"{str(ev['created_at'])[:16].replace('T', ' ')}"
        for ev in history
    }
    preferred = st.session_state.get("ta_report_eid")
    eid = st.selectbox(
        "Evaluation",
        ids,
        index=ids.index(preferred) if preferred in ids else 0,
        format_func=labels.get,
        key="ta-report-pick",
    )
    render_report(eid, key="reports")


def _column_labels(ranking: list[dict]) -> dict[str, str]:
    """Candidate name per id; the file name is added when two candidates share a name."""
    names = [a["candidate_name"] for a in ranking]
    return {
        a["candidate_id"]: a["candidate_name"]
        if names.count(a["candidate_name"]) == 1
        else f"{a['candidate_name']} ({a['filename']})"
        for a in ranking
    }


def _duplicate_pairs(ranking: list[dict]) -> list[tuple[tuple[str, str], tuple[str, str], list[str]]]:
    """Each flagged pair once: ((name, file), (name, file), reasons)."""
    pairs, seen = [], set()
    for a in ranking:
        for d in a.get("possible_duplicates", []):
            key = frozenset((a["candidate_id"], d["candidate_id"]))
            if key not in seen:
                seen.add(key)
                pairs.append(
                    ((a["candidate_name"], a["filename"]), (d["candidate_name"], d["filename"]), d["reasons"])
                )
    return pairs


def _quote_badge(e: dict) -> str:
    if not e["verified"]:
        return "⚠ unverified"
    if e.get("supports") is None:  # not checked, or a report from before the support check
        return "✔ verified"
    note = f": {safe(e['support_note'])}" if e.get("support_note") else ""
    return ("✔ verified · ✅ supports" if e["supports"] else "✔ verified · ⚠ does not support") + note


def _job_understanding(requirements: list[dict]) -> None:
    """What kind of experience the AI thinks the job asks for, so a person can check it."""
    if not any(r.get("experience_type") for r in requirements):
        return  # saved before this existed
    with st.expander("How the job was understood"):
        st.caption("Check this first: every rating below is judged against it.")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Requirement": f"{r['id']}: {r['description']}",
                        "Experience asked for": EXPERIENCE_TEXT.get(r.get("experience_type"), "-"),
                        "Subject": r.get("subject", ""),
                        "Counts, e.g.": "; ".join(r.get("accepted_activities", [])),
                        "Does not count, e.g.": "; ".join(r.get("excluded_activities", [])),
                    }
                    for r in requirements
                ]
            ),
            hide_index=True,
            width="stretch",
        )


def render_report(eid: str, key: str, read_only: bool = False) -> None:
    """Full report for one evaluation. ``key`` keeps widget ids unique when shown in several tabs."""
    data = api("GET", f"/api/v1/evaluations/{eid}").json()
    report = data.get("report")
    if not report:
        st.warning(f"Evaluation is {data['summary']['status']}. {safe(data['summary'].get('error'))}")
        return

    job, comp = report["job"], report["comparison"]
    st.header(safe(job["title"]))
    st.caption(report["disclaimer"])

    ranking = comp["ranking"]
    reqs = {r["id"]: r for r in job["requirements"]}
    labels = _column_labels(ranking)
    pairs = _duplicate_pairs(ranking)
    if pairs:
        st.warning(
            "**Possible duplicates.** These resumes share an email, phone or name and may be the same "
            "person. Nothing was merged; please check and keep one resume per person.\n\n"
            + "\n".join(
                f"- {safe(a)} ({safe(fa)}) and {safe(b)} ({safe(fb)}): same {', '.join(reasons)}"
                for (a, fa), (b, fb), reasons in pairs
            )
        )
    if ranking:
        cols = st.columns(min(len(ranking), 4))
        for col, a in zip(cols, ranking[:4], strict=False):
            col.metric(
                f"#{a['rank']} {safe(a['candidate_name'])}",
                f"{a['score']:.0f}/100",
                f"must-have {a['must_have_coverage']:.0%}",
            )
            col.caption(
                REC_LABEL[a["recommendation"]]
                + (" · ⚠ possible duplicate" if a.get("possible_duplicates") else "")
            )

        st.subheader("Ranking")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Rank": a["rank"],
                        "Candidate": a["candidate_name"],
                        "Score": a["score"],
                        "Must-have": f"{a['must_have_coverage']:.0%}",
                        "Recommendation": REC_LABEL[a["recommendation"]],
                        "Years": a["years_experience"],
                        "Evidence verified": f"{a['evidence_verification_rate']:.0%}",
                        "Possible duplicate": ", ".join(
                            f"⚠ {d['candidate_name']} ({d['filename']})"
                            for d in a.get("possible_duplicates", [])
                        ),
                    }
                    for a in ranking
                ]
            ),
            hide_index=True,
            width="stretch",
        )

        if comp.get("narrative"):
            st.subheader("Summary")
            st.markdown(safe(comp["narrative"]["executive_summary"]))
            c1, c2 = st.columns(2)
            c1.markdown(
                "**Differentiators**\n"
                + "\n".join(f"- {safe(d)}" for d in comp["narrative"]["differentiators"])
            )
            c2.markdown(
                "**Considerations**\n"
                + "\n".join(f"- {safe(d)}" for d in comp["narrative"]["hiring_considerations"])
            )

        _job_understanding(job["requirements"])

        st.subheader("Requirement matrix")
        matrix_rows = []
        for rid, row in comp["matrix"].items():
            entry = {
                "Requirement": f"{rid}: {reqs[rid]['description']}",
                "Importance": reqs[rid]["importance"].replace("_", " "),
            }
            for a in ranking:
                level = next((x.get("level") for x in a["assessments"] if x["requirement_id"] == rid), None)
                entry[labels[a["candidate_id"]]] = STATUS_ICON[row[a["candidate_id"]]] + (
                    f" {level}/5" if level is not None else ""
                )
            matrix_rows.append(entry)
        st.dataframe(pd.DataFrame(matrix_rows), hide_index=True, width="stretch")

        st.subheader("Evidence by candidate")
        forwards = _load_forwards()
        for a in ranking:
            flag = " · ⚠ possible duplicate" if a.get("possible_duplicates") else ""
            with st.expander(f"#{a['rank']} {safe(a['candidate_name'])} · {a['score']:.0f}{flag}"):
                for d in a.get("possible_duplicates", []):
                    st.warning(
                        f"Possible duplicate of **{safe(d['candidate_name'])}** ({safe(d['filename'])}): "
                        f"same {', '.join(d['reasons'])}."
                    )
                st.markdown("**Strengths:** " + "; ".join(safe(s) for s in a["strengths"]))
                st.markdown("**Gaps:** " + "; ".join(safe(g) for g in a["gaps"]))
                st.markdown("**To verify:** " + "; ".join(safe(r) for r in a["risks"]))
                for ra in a["assessments"]:
                    level = level_label(ra.get("level"))
                    did = f" ({safe(ra['involvement'])})" if ra.get("involvement") else ""
                    st.markdown(
                        f"{STATUS_ICON[ra['status']]} **{safe(ra['requirement_id'])}** "
                        f"{safe(reqs[ra['requirement_id']]['description'])} · "
                        + (f"**{level}**{did} · " if level else "")
                        + f"confidence {ra['confidence']:.0%}  \n"
                        f"_{safe(ra['reasoning'])}_"
                    )
                    if ra.get("flag"):
                        st.warning(safe(ra["flag"]))
                    for e in ra["evidence"]:
                        st.markdown(f"> {safe(e['quote'])}  \n> _{_quote_badge(e)}_")
                if not read_only:
                    _forward_panel(eid, key, job["title"], a, forwards)

    st.subheader("Interview kits")
    for kit in report["interview_kits"]:
        with st.expander(safe(kit.get("candidate_name") or "Role-level questions")):
            for i, q in enumerate(kit["questions"], start=1):
                st.markdown(
                    f"**{i}. {safe(q['question'])}**  \n"
                    f"`{q['category']}` `{q['difficulty']}` "
                    f"{safe(' '.join(q['requirement_ids']))}  \n"
                    f"{safe(q['rationale'])}"
                )
                if q["strong_answer_signals"]:
                    st.caption("Strong answer: " + "; ".join(safe(s) for s in q["strong_answer_signals"]))

    for err in report.get("errors", []):
        st.warning(safe(err))

    md = api("GET", f"/api/v1/evaluations/{eid}/report.md").text
    st.download_button(
        "Download report (Markdown)", md, file_name=f"evaluation-{eid}.md", key=f"{key}-md-{eid}"
    )
    st.download_button(
        "Download report (JSON)",
        json.dumps(report, indent=2),
        file_name=f"evaluation-{eid}.json",
        key=f"{key}-json-{eid}",
    )


# --------------------------------------------------------------------------- forward for review

NOT_SENT = "Test version: nothing is sent. Download the PDF and share it yourself."


def _load_forwards() -> list[dict]:
    try:
        return api("GET", "/api/v1/forwards").json()
    except Exception:
        return []


def _forward_label(f: dict) -> str:
    return f"{f['created_at'][:16].replace('T', ' ')} · {f['candidate_name']} → {f['reviewer']}"


def _forward_panel(eid: str, key: str, job_title: str, a: dict, forwards: list[dict]) -> None:
    """Forward for review, inside a candidate's details: who it is for, why, and the PDF pack."""
    cid = a["candidate_id"]
    earlier = [
        f
        for f in forwards
        if f["candidate_id"] == cid or (f["filename"] == a["filename"] and f["job_title"] == job_title)
    ]
    st.divider()
    st.markdown("**📤 Forward for review**")
    for f in earlier:
        st.caption(
            f"Forwarded to **{safe(f['reviewer'])}** on {f['created_at'][:10]} · not sent (test version)"
        )
    if a.get("possible_duplicates"):
        st.caption("⚠ This candidate may have another resume here. Make sure you forward the right version.")
    form_key = f"{key}-fwd-{cid}"
    with st.form(form_key, clear_on_submit=True, border=False):
        reviewer = st.text_input(
            "For (name and role)",
            placeholder="Priya Shah, Engineering Manager",
            max_chars=100,
            key=f"{form_key}-reviewer",
        )
        reason = st.text_area(
            "Reason",
            placeholder="Strong Kafka background. Worth a call?",
            max_chars=1000,
            height=80,
            key=f"{form_key}-reason",
        )
        contacts = st.checkbox(
            "Include contact details (email, phone, links)", value=False, key=f"{form_key}-contacts"
        )
        submitted = st.form_submit_button("Create review pack (PDF)", type="primary")
    st.caption(NOT_SENT)
    if submitted:
        if not reviewer.strip():
            st.error("Please enter who the review pack is for.")
        else:
            try:
                record = api(
                    "POST",
                    f"/api/v1/evaluations/{eid}/candidates/{cid}/forward",
                    json={
                        "reviewer": reviewer,
                        "reason": reason,
                        "include_contacts": contacts,
                        "forwarded_by": login.current_user() or "",
                    },
                ).json()
            except Exception as exc:
                st.error(f"Could not create the review pack: {safe(exc)}")
            else:
                st.session_state[f"{form_key}-last"] = record
                st.rerun()  # show the new "Forwarded to" note and the Forwarded tab entry straight away
    record = st.session_state.get(f"{form_key}-last")
    if record:
        st.success(f"Review pack for **{safe(record['reviewer'])}** is ready. {NOT_SENT}")
        _pack_download(record, f"{form_key}-dl")


def _pack_download(record: dict, key: str) -> None:
    try:
        pdf = api("GET", f"/api/v1/forwards/{record['id']}/pack.pdf").content
    except Exception as exc:
        st.error(f"Could not load the review pack: {safe(exc)}")
        return
    name = "".join(ch if ch.isalnum() else "-" for ch in record["candidate_name"]).strip("-").lower()
    st.download_button(
        "⬇ Download review pack (PDF)",
        pdf,
        file_name=f"review-pack-{name or 'candidate'}.pdf",
        mime="application/pdf",
        key=key,
    )


def _forwarded_view() -> None:
    forwards = _load_forwards()
    if not forwards:
        st.info(
            "Nothing forwarded yet. Open a candidate's details in a report and use 📤 Forward for review."
        )
        return
    st.caption(NOT_SENT)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Date": f["created_at"][:16].replace("T", " "),
                    "Candidate": f["candidate_name"],
                    "Role": f["job_title"],
                    "For": f["reviewer"],
                    "Reason": f["reason"],
                    "Contact details": "Included" if f["include_contacts"] else "Hidden",
                    "Forwarded by": f["forwarded_by"],
                    "Status": "Not sent (test version)",
                }
                for f in forwards
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    by_id = {f["id"]: f for f in forwards}
    chosen = st.selectbox(
        "Review pack", list(by_id), format_func=lambda i: _forward_label(by_id[i]), key="ta-forward-pick"
    )
    if chosen:
        _pack_download(by_id[chosen], "ta-forward-dl")


# ----------------------------------------------------------------------------------- search


def _search_view() -> None:
    st.write("Hybrid semantic + keyword search across every resume indexed since the agent started.")
    query = st.text_input("Query", placeholder="e.g. built event-driven systems with Kafka", key="ta-search")
    k = st.slider("Results", 1, 30, 8, key="ta-search-k")
    if query:
        hits = api("POST", "/api/v1/search", json={"query": query, "k": k}).json()
        for h in hits:
            st.markdown(f"**{safe(h['candidate_name'])}** · _{safe(h['section'])}_ · score {h['score']:.4f}")
            st.text(h["content"])
            st.divider()
