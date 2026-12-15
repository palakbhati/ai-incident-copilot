"""Logging for the copilot package: stdout, timestamps, a per-request id.

uvicorn configures only its own loggers, so without this the copilot.* INFO lines
would be dropped. Cloud Run collects stdout, one entry per line.

LOG_LEVEL sets the level of the copilot.* loggers (default INFO).
"""

from __future__ import annotations

import contextvars
import logging
import os
import sys

# Set per /diagnose request so concurrent requests' lines can be told apart.
request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_FORMAT = "%(asctime)s %(levelname)s %(name)s [req=%(request_id)s] %(message)s"


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


def configure_logging() -> None:
    """Send copilot.* records to stdout. Safe to call more than once."""
    logger = logging.getLogger("copilot")
    if any(getattr(h, "_copilot", False) for h in logger.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler._copilot = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler.addFilter(_RequestIdFilter())
    logger.addHandler(handler)
    logger.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    # uvicorn may attach a handler to the root logger; avoid printing every line twice.
    logger.propagate = False
