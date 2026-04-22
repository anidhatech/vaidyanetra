"""
Structured JSON logging setup for VaidyaNetra.

Configures ``structlog`` to produce JSON-formatted log entries with
consistent fields across all microservices.  Falls back to coloured
console output in development when ``LOG_FORMAT="console"``.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from vaidyanetra.common.config import get_settings


def setup_logging(
    log_level: str | None = None,
    log_format: str | None = None,
    service_name: str | None = None,
) -> None:
    """
    Configure ``structlog`` and the stdlib ``logging`` module.

    Should be called once at application startup.

    Args:
        log_level: Override log level (e.g. ``"DEBUG"``).  Defaults
            to the value from :class:`~vaidyanetra.common.config.Settings`.
        log_format: ``"json"`` or ``"console"``.  Defaults to the value
            from settings.
        service_name: Service identifier injected into every log entry.
            Defaults to ``Settings.APP_NAME``.
    """
    settings = get_settings()
    level = (log_level or settings.LOG_LEVEL.value).upper()
    fmt = log_format or settings.LOG_FORMAT
    svc = service_name or settings.APP_NAME

    # Shared processors applied to every log event
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
        _add_service_name(svc),
    ]

    if fmt == "json":
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    # Quieten noisy third-party loggers
    for noisy in ("uvicorn.access", "sqlalchemy.engine", "httpcore", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str | None = None, **initial_context: Any) -> structlog.stdlib.BoundLogger:
    """
    Return a ``structlog`` bound logger.

    Args:
        name: Logger name (typically ``__name__``).
        **initial_context: Key-value pairs bound to every entry
            produced by this logger.

    Returns:
        A :class:`structlog.stdlib.BoundLogger` instance.
    """
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    if initial_context:
        logger = logger.bind(**initial_context)
    return logger


# ── Internal helpers ─────────────────────────────────────────────────


def _add_service_name(
    service_name: str,
) -> structlog.types.Processor:
    """Return a processor that injects ``service`` into every event."""

    def _processor(
        logger: Any,
        method_name: str,
        event_dict: dict[str, Any],
    ) -> dict[str, Any]:
        event_dict.setdefault("service", service_name)
        return event_dict

    return _processor
