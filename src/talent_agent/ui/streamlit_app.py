"""Streamlit UI. A thin client over the REST API, so the UI and API can be deployed separately.

Run: streamlit run src/talent_agent/ui/streamlit_app.py   (or `talent-agent ui`)
"""

from __future__ import annotations

import json
import os
import time

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
AUTH_TOKEN = os.getenv("AUTH_TOKEN", "")
HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"} if AUTH_TOKEN else {}
STATUS_ICON = {"met": "✅", "partial": "🟡", "not_met": "❌", "unclear": "❔"}
REC_LABEL = {"strong_yes": "🟢 Strong yes", "yes": "🟢 Yes", "maybe": "🟠 Maybe", "no": "🔴 No"}

st.set_page_config(page_title="Talent Agent", page_icon="🧭", layout="wide")


def api(method: str, path: str, **kwargs):
    r = httpx.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=600, **kwargs)
    if r.status_code >= 400:
        raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
    return r


# ------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧭 Talent Agent")
    st.caption("Evidence-based resume screening")
    try:
        api("GET", "/health")
        st.success(f"API connected · {API_URL}")
    except Exception as exc:
        st.error(f"API unreachable at {API_URL}: {exc}")
    st.divider()
    st.subheader("Past evaluations")
    try:
        history = api("GET", "/api/v1/evaluations", params={"limit": 20}).json()
    except Exception:
        history = []
    for ev in history:
        label = f"{ev.get('job_title') or 'Untitled'} · {ev['status']}"
        if st.button(label, key=ev["evaluation_id"], use_container_width=True):
            st.session_state["evaluation_id"] = ev["evaluation_id"]

tab_new, tab_report, tab_search = st.tabs(["New evaluation", "Report", "Semantic search"])

# ---------------------------------------------------------------------------------- new run
with tab_new:
    jd = st.text_area("Job description", height=260, placeholder="Paste the full job description ...")
    files = st.file_uploader(
        "Resumes (PDF, DOCX, TXT, MD)", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Run evaluation", type="primary", disabled=not (jd and files)):
        multipart = [("files", (f.name, f.getvalue())) for f in files]
        try:
            accepted = api(
                "POST", "/api/v1/evaluations", data={"job_description": jd, "wait": "false"}, files=multipart
            ).json()
        except Exception as exc:
            st.error(str(exc))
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
            st.error(summary.get("error"))
        else:
            st.session_state["evaluation_id"] = eid
            st.success("Done. Open the Report tab.")

# ------------------------------------------------------------------------------------ report
with tab_report:
    eid = st.session_state.get("evaluation_id")
    if not eid:
        st.info("Run an evaluation or pick one from the sidebar.")
    else:
        data = api("GET", f"/api/v1/evaluations/{eid}").json()
        report = data.get("report")
        if not report:
            st.warning(f"Evaluation is {data['summary']['status']}. {data['summary'].get('error') or ''}")
        else:
            job, comp = report["job"], report["comparison"]
            st.header(job["title"])
            st.caption(report["disclaimer"])

            ranking = comp["ranking"]
            if ranking:
                cols = st.columns(min(len(ranking), 4))
                for col, a in zip(cols, ranking[:4], strict=False):
                    col.metric(
                        f"#{a['rank']} {a['candidate_name']}",
                        f"{a['score']:.0f}/100",
                        f"must-have {a['must_have_coverage']:.0%}",
                    )
                    col.caption(REC_LABEL[a["recommendation"]])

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
                            }
                            for a in ranking
                        ]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

                if comp.get("narrative"):
                    st.subheader("Summary")
                    st.write(comp["narrative"]["executive_summary"])
                    c1, c2 = st.columns(2)
                    c1.markdown(
                        "**Differentiators**\n"
                        + "\n".join(f"- {d}" for d in comp["narrative"]["differentiators"])
                    )
                    c2.markdown(
                        "**Considerations**\n"
                        + "\n".join(f"- {d}" for d in comp["narrative"]["hiring_considerations"])
                    )

                st.subheader("Requirement matrix")
                reqs = {r["id"]: r for r in job["requirements"]}
                matrix_rows = []
                for rid, row in comp["matrix"].items():
                    entry = {
                        "Requirement": f"{rid}: {reqs[rid]['description']}",
                        "Importance": reqs[rid]["importance"].replace("_", " "),
                    }
                    for a in ranking:
                        entry[a["candidate_name"]] = STATUS_ICON[row[a["candidate_id"]]]
                    matrix_rows.append(entry)
                st.dataframe(pd.DataFrame(matrix_rows), hide_index=True, use_container_width=True)

                st.subheader("Evidence by candidate")
                for a in ranking:
                    with st.expander(f"#{a['rank']} {a['candidate_name']} · {a['score']:.0f}"):
                        st.markdown("**Strengths:** " + "; ".join(a["strengths"]))
                        st.markdown("**Gaps:** " + "; ".join(a["gaps"]))
                        st.markdown("**To verify:** " + "; ".join(a["risks"]))
                        for ra in a["assessments"]:
                            st.markdown(
                                f"{STATUS_ICON[ra['status']]} **{ra['requirement_id']}** "
                                f"{reqs[ra['requirement_id']]['description']} · confidence {ra['confidence']:.0%}  \n"
                                f"_{ra['reasoning']}_"
                            )
                            for e in ra["evidence"]:
                                badge = "✔ verified" if e["verified"] else "⚠ unverified"
                                st.markdown(f"> {e['quote']}  \n> <sub>{badge}</sub>", unsafe_allow_html=True)

            st.subheader("Interview kits")
            for kit in report["interview_kits"]:
                with st.expander(kit.get("candidate_name") or "Role-level questions"):
                    for i, q in enumerate(kit["questions"], start=1):
                        st.markdown(
                            f"**{i}. {q['question']}**  \n"
                            f"`{q['category']}` `{q['difficulty']}` {' '.join(q['requirement_ids'])}  \n"
                            f"{q['rationale']}"
                        )
                        if q["strong_answer_signals"]:
                            st.caption("Strong answer: " + "; ".join(q["strong_answer_signals"]))

            for err in report.get("errors", []):
                st.warning(err)

            md = api("GET", f"/api/v1/evaluations/{eid}/report.md").text
            st.download_button("Download report (Markdown)", md, file_name=f"evaluation-{eid}.md")
            st.download_button(
                "Download report (JSON)", json.dumps(report, indent=2), file_name=f"evaluation-{eid}.json"
            )

# ------------------------------------------------------------------------------------ search
with tab_search:
    st.write("Hybrid semantic + keyword search across every indexed resume.")
    query = st.text_input("Query", placeholder="e.g. built event-driven systems with Kafka")
    k = st.slider("Results", 1, 30, 8)
    if query:
        hits = api("POST", "/api/v1/search", json={"query": query, "k": k}).json()
        for h in hits:
            st.markdown(f"**{h['candidate_name']}** · _{h['section']}_ · score {h['score']:.4f}")
            st.text(h["content"])
            st.divider()
