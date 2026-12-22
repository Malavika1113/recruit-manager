"""About page: connection status, privacy notice for the current AI mode, log out and Stop."""

import streamlit as st

from talent_agent.ui import common, login

st.title("About", anchor=False)
st.caption(f"Logged in as **{common.safe(login.current_user())}**")
try:
    health = common.api("GET", "/health").json()
    st.success(f"API connected · {common.API_URL}")
    if health.get("llm_mode") == "claude_code":
        st.warning(
            "**Claude test mode: not private.** Job descriptions and resumes are sent to Anthropic. "
            "Use made-up resumes only."
        )
except Exception as exc:
    st.error(f"API unreachable at {common.API_URL}: {exc}")

if st.button("Log out", key="talentenza-logout"):
    login.logout()
    st.rerun()

st.divider()
st.caption("Closing this tab stops Talentenza after about 2 minutes (a running evaluation finishes first).")
if st.button("⏹ Stop Talentenza", key="talentenza-stop"):
    try:
        common.api("POST", "/api/v1/session/stop")
        st.info("Stopping. You can close this tab.")
    except Exception as exc:
        st.error(f"Could not stop: {exc}")
