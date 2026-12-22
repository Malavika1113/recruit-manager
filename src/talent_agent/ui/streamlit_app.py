"""Streamlit UI shell. A thin client over the REST API, so the UI and API can be deployed separately.

Nothing is shown until the user logs in (``ui/login.py``). The left-hand menu lists one page per
HR module, grouped in sections (Hiring Operations: overview, open, closed and upcoming roles), plus About.
To add a module: create ``ui/modules/<name>.py`` with ``render()``, a page file ``ui/views/<name>.py``
that calls it, and add the page to ``PAGES`` below.

Run: streamlit run src/talent_agent/ui/streamlit_app.py   (or `talent-agent ui`)
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from talent_agent.ui import common, login

ASSETS = Path(__file__).parent / "assets"
LOGO = str(ASSETS / "logo.svg")
ICON = str(ASSETS / "icon.svg")

st.set_page_config(page_title="Talentenza", page_icon=ICON, layout="wide")

PAGES = {
    "Hiring Operations": [
        st.Page("views/hiring_overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("views/open_roles.py", title="Open roles", icon=":material/work:"),
        st.Page("views/closed_roles.py", title="Closed roles", icon=":material/inventory_2:"),
        st.Page("views/upcoming_roles.py", title="Upcoming roles", icon=":material/event:"),
    ],
    "General": [st.Page("views/about.py", title="About", icon=":material/info:")],
}


@st.fragment(run_every=10)
def _heartbeat() -> None:
    """Tells the API this page is open. The browser drives the timer, so it stops when the tab closes."""
    try:
        common.api("POST", "/api/v1/session/heartbeat")
    except Exception:
        pass  # shown on the About page


if login.current_user() is None:
    login.render_login(LOGO)
    _heartbeat()  # the login page counts as an open page too; shows nothing
    st.stop()

st.logo(LOGO, size="large", icon_image=ICON)
page = st.navigation(PAGES, position="sidebar")
page.run()
_heartbeat()  # runs on every page; shows nothing (kept out of the sidebar so the menu stays clean)
