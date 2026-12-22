"""Login for the web page.

The username and a salted PBKDF2-SHA256 hash of the password are read from .env (UI_USERNAME and
UI_PASSWORD_HASH, written by ``ta_ui_login`` in scripts/env.sh). The password itself is never stored.
If no login is set up, the page stays locked.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time

import streamlit as st

from talent_agent.config import Settings

SCHEME = "pbkdf2_sha256"
ITERATIONS = 600_000
FAIL_DELAY_SECONDS = 1.0  # slows down guessing
STATE_KEY = "talentenza_user"


def hash_password(password: str, *, salt: bytes | None = None, iterations: int = ITERATIONS) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"{SCHEME}:{iterations}:{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, digest_hex = stored.split(":")
        if scheme != SCHEME:
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations))
    except ValueError:
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)


def _credentials() -> tuple[str, str]:
    """(username, password hash) from .env; empty strings when not set up."""
    s = Settings()
    stored = s.ui_password_hash.get_secret_value().strip() if s.ui_password_hash else ""
    return s.ui_username.strip(), stored


def check(username: str, password: str) -> bool:
    expected_user, stored = _credentials()
    if not expected_user or not stored:
        return False
    user_ok = hmac.compare_digest(username.strip().encode(), expected_user.encode())
    password_ok = verify_password(password, stored)  # always checked, so timing does not reveal the username
    return user_ok and password_ok


def current_user() -> str | None:
    return st.session_state.get(STATE_KEY)


def logout() -> None:
    st.session_state.pop(STATE_KEY, None)


def render_login(logo: str | None = None) -> None:
    """Shows the login form. On success the page reruns with the user logged in."""
    _, middle, _ = st.columns([1, 1.1, 1])
    with middle:
        st.write("")
        if logo:
            st.image(logo, width=236)
        st.title("Talentenza", anchor=False)
        st.caption("Sign in to continue.")
        expected_user, stored = _credentials()
        if not expected_user or not stored:
            st.error("Login is not set up. In a terminal: `source scripts/env.sh`, then `ta_ui_login`.")
            return
        with st.form("login", clear_on_submit=True, border=True):
            username = st.text_input("Username", key="login-username")
            password = st.text_input("Password", type="password", key="login-password")
            submitted = st.form_submit_button("Log in", type="primary", width="stretch")
        if submitted:
            if check(username, password):
                st.session_state[STATE_KEY] = username.strip()
                st.rerun()
            time.sleep(FAIL_DELAY_SECONDS)
            st.error("Incorrect username or password.")
