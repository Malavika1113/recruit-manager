"""Hiring Operations · Open roles: screening of active roles, uploads, reports, forwards and search."""

import streamlit as st

from talent_agent.ui.modules import screening

st.title("Open roles", anchor=False)
screening.render()
