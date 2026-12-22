"""Hiring Operations · Upcoming roles: roles planned for later, activated when needed."""

import streamlit as st

from talent_agent.ui.modules import upcoming

st.title("Upcoming roles", anchor=False)
upcoming.render()
