"""Helpers shared by every UI module: API access and safe display of untrusted text."""

from __future__ import annotations

import os
import string

import httpx

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
AUTH_TOKEN = os.getenv("AUTH_TOKEN", "")
HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"} if AUTH_TOKEN else {}


def api(method: str, path: str, **kwargs) -> httpx.Response:
    r = httpx.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=600, **kwargs)
    if r.status_code >= 400:
        raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
    return r


# Text that comes from resumes or the LLM is untrusted. Escaping every punctuation character makes
# Streamlit show it literally, so it can never become HTML, a link, or an image loaded from the internet.
_MD_ESCAPE = str.maketrans({c: "\\" + c for c in string.punctuation})


def safe(value) -> str:
    return str(value if value is not None else "").translate(_MD_ESCAPE)
