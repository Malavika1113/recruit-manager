"""Tracks whether the web page is still open, for the Talentenza launcher (scripts/launcher.sh).

The page sends a heartbeat every few seconds while it is open in a browser tab. The launcher asks for
the state and stops the agent once no tab has been seen for a while, or when the Stop button is used.
"""

from __future__ import annotations

import threading
import time


class PageSession:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._started = clock()
        self._last_seen: float | None = None
        self._stop_requested = False

    def heartbeat(self) -> None:
        with self._lock:
            self._last_seen = self._clock()

    def request_stop(self) -> None:
        with self._lock:
            self._stop_requested = True

    def state(self, busy: bool) -> dict:
        with self._lock:
            now = self._clock()
            return {
                "page_seen": self._last_seen is not None,
                "seconds_since_page": None if self._last_seen is None else round(now - self._last_seen, 1),
                "seconds_since_start": round(now - self._started, 1),
                "stop_requested": self._stop_requested,
                "busy": busy,
            }
