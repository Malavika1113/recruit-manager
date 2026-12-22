"""Hiring Operations · Closed roles: archived roles, retention, reopen and read-only reports."""

import streamlit as st

from talent_agent.ui.modules import screening

st.title("Closed roles", anchor=False)
screening.render_closed_roles()
