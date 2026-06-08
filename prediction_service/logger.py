"""
Prediction Service — Structured JSON Logger.

Emits one JSON object per log line with standard fields.
No print() calls anywhere in the service.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class _JsonFormatter(logging.Formatter):
    """Format every log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        payload: dict[str, Any] = {
            "timestamp": now,
            "level": record.levelname,
            "event": record.getMessage(),
        }
        # Structured extra fields injected via logger.xxx(..., extra={...})
        for key in ("request_id", "model_id", "latency_ms", "error_code", "action"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val

        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str) -> logging.Logger:
    """Return a logger that emits structured JSON to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log(
    logger: logging.Logger,
    level: str,
    event: str,
    *,
    request_id: str | None = None,
    model_id: str | None = None,
    latency_ms: float | None = None,
    error_code: str | None = None,
    action: str | None = None,
    exc_info: bool = False,
) -> None:
    """Convenience wrapper for structured logging with standard fields."""
    extra: dict[str, Any] = {}
    if request_id is not None:
        extra["request_id"] = request_id
    if model_id is not None:
        extra["model_id"] = model_id
    if latency_ms is not None:
        extra["latency_ms"] = round(latency_ms, 1)
    if error_code is not None:
        extra["error_code"] = error_code
    if action is not None:
        extra["action"] = action
    getattr(logger, level.lower())(event, extra=extra, exc_info=exc_info)
