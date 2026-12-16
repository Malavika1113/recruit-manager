"""Logging setup shared by every entry point (API, UI, MCP, CLI)."""

from __future__ import annotations

import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    # MCP stdio transport uses stdout for protocol messages, so logs always go to stderr.
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    for noisy in ("httpx", "httpcore", "pdfminer", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
