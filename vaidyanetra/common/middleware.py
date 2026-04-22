"""
ASGI middleware for VaidyaNetra FastAPI services.

Provides:
* **RequestIDMiddleware** -- Generates or propagates a unique request ID
  via the ``X-Request-ID`` header and binds it to ``structlog``
  context variables for correlation across log entries.
* **CorrelationIDMiddleware** -- Propagates an upstream correlation ID
  (``X-Correlation-ID``) for distributed tracing across services.
* **RequestLoggingMiddleware** -- Logs every incoming request and its
  response status, duration, and associated IDs.
* **AuthContextMiddleware** -- Extracts user identity from JWT tokens
  and binds user_id + role to structlog context for all downstream
  logs.  Handles auth failures gracefully (logs but does not block;
  endpoint-level dependencies perform actual enforcement).
* **SecurityHeadersMiddleware** -- Adds hardening headers to every
  response (X-Content-Type-Options, X-Frame-Options, etc.).
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)

# Header names (canonical lowercase for comparison)
REQUEST_ID_HEADER = "X-Request-ID"
CORRELATION_ID_HEADER = "X-Correlation-ID"


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Middleware that ensures every request has a unique ``X-Request-ID``.

    If the incoming request already carries an ``X-Request-ID`` header
    the value is reused; otherwise a new UUID-4 is generated. The ID is:

    * Added to the response headers.
    * Bound to ``structlog`` context variables so that all log entries
      produced while handling the request carry the same ``request_id``.
    """

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """Process the request, injecting a request ID."""
        request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())

        # Store on request state for access in route handlers
        request.state.request_id = request_id

        # Bind to structlog context so downstream logs include it
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request_id
        return response


class CorrelationIDMiddleware(BaseHTTPMiddleware):
    """
    Middleware that propagates ``X-Correlation-ID`` across services.

    The correlation ID represents the top-level user action that
    triggered the chain of service calls.  If no header is present a
    new UUID-4 is generated.

    The value is bound to ``structlog`` context and echoed in the
    response headers.
    """

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """Process the request, injecting a correlation ID."""
        correlation_id = request.headers.get(CORRELATION_ID_HEADER) or str(
            uuid.uuid4()
        )

        request.state.correlation_id = correlation_id
        structlog.contextvars.bind_contextvars(correlation_id=correlation_id)

        response = await call_next(request)
        response.headers[CORRELATION_ID_HEADER] = correlation_id
        return response


class AuthContextMiddleware(BaseHTTPMiddleware):
    """
    Middleware that extracts user identity from the JWT ``Authorization``
    header and binds it to the structlog context.

    This does **not** enforce authentication — that is the responsibility
    of endpoint-level dependencies (``get_current_user``,
    ``require_permission``).  This middleware only enriches logs so that
    every log entry produced while handling an authenticated request
    carries ``user_id`` and ``user_role`` fields.

    Unauthenticated requests (missing or invalid token) are passed
    through silently — the middleware sets ``request.state.auth_user_id``
    and ``request.state.auth_user_role`` to ``None``.
    """

    # Paths where token extraction is pointless
    _skip_paths: set[str] = {
        "/health", "/healthz", "/readiness", "/metrics",
        "/docs", "/redoc", "/openapi.json",
    }

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        user_id: str | None = None
        user_role: str | None = None

        path = request.url.path
        if path not in self._skip_paths:
            auth_header = request.headers.get("authorization", "")
            if auth_header.lower().startswith("bearer "):
                token = auth_header[7:]
                try:
                    from vaidyanetra.common.auth.jwt import verify_token
                    payload = verify_token(token, expected_type="access")
                    user_id = payload.sub
                    user_role = payload.role
                except Exception:
                    # Token is invalid — fine, endpoint deps will catch it
                    pass

        request.state.auth_user_id = user_id
        request.state.auth_user_role = user_role

        if user_id:
            structlog.contextvars.bind_contextvars(
                user_id=user_id,
                user_role=user_role,
            )

        response = await call_next(request)
        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that logs every HTTP request and response.

    Emits a structured log entry containing:

    * HTTP method and path.
    * Response status code.
    * Request duration in milliseconds.
    * Client IP address.
    * Authenticated user_id (if present from AuthContextMiddleware).
    * Associated request and correlation IDs (if bound).

    Health-check endpoints (``/health``, ``/readiness``) are logged at
    DEBUG level to reduce noise.
    """

    # Paths to log at DEBUG instead of INFO
    _quiet_paths: set[str] = {"/health", "/healthz", "/readiness", "/metrics"}

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """Process the request, logging timing and status."""
        start = time.perf_counter()
        method = request.method
        path = request.url.path
        client_host = request.client.host if request.client else "unknown"

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - start) * 1000
            logger.error(
                "request_failed",
                method=method,
                path=path,
                client=client_host,
                duration_ms=round(duration_ms, 2),
            )
            raise

        duration_ms = (time.perf_counter() - start) * 1000

        # Pull user_id from request state (set by AuthContextMiddleware)
        user_id = getattr(request.state, "auth_user_id", None)

        log_data: dict[str, Any] = {
            "method": method,
            "path": path,
            "status_code": response.status_code,
            "duration_ms": round(duration_ms, 2),
            "client": client_host,
        }
        if user_id:
            log_data["user_id"] = user_id

        if path in self._quiet_paths:
            logger.debug("request_completed", **log_data)
        else:
            logger.info("request_completed", **log_data)

        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Middleware that adds security-hardening headers to every response.

    Headers applied:
    * ``X-Content-Type-Options: nosniff``
    * ``X-Frame-Options: DENY``
    * ``X-XSS-Protection: 1; mode=block``
    * ``Referrer-Policy: strict-origin-when-cross-origin``
    * ``Cache-Control: no-store`` (for API responses only)
    * ``Permissions-Policy: camera=(), microphone=(), geolocation=()``
    """

    _api_prefixes = ("/api/", "/auth/")

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )

        # Prevent caching of API responses
        path = request.url.path
        if any(path.startswith(p) for p in self._api_prefixes):
            response.headers["Cache-Control"] = "no-store"

        return response


def register_middleware(app: Any) -> None:
    """
    Register all VaidyaNetra middleware on a FastAPI/Starlette application.

    The order of registration matters -- middleware added last is
    executed first (outermost).  The intended execution order is:

    1. ``RequestIDMiddleware`` (outermost -- runs first)
    2. ``CorrelationIDMiddleware``
    3. ``AuthContextMiddleware``
    4. ``SecurityHeadersMiddleware``
    5. ``RequestLoggingMiddleware`` (innermost -- runs last, closest
       to the route handler)

    Args:
        app: A FastAPI or Starlette application instance.
    """
    # Added in reverse order because Starlette wraps inside-out
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(AuthContextMiddleware)
    app.add_middleware(CorrelationIDMiddleware)
    app.add_middleware(RequestIDMiddleware)
