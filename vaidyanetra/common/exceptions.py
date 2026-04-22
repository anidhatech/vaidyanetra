"""
Shared exception handlers for VaidyaNetra FastAPI services.

Provides a single ``register_exception_handlers(app)`` function that
installs consistent, auth-aware error handling across all services.

Error types returned for common HTTP status codes:

* **401** → ``authentication_error``
* **403** → ``authorization_error``
* **409** → ``conflict_error``
* **429** → ``rate_limit_error``
* **422** → ``validation_error``
* **5xx** → ``internal_server_error``
* other  → ``http_error``
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from vaidyanetra.common.schemas import ErrorDetail, ErrorResponse
from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)

# Map status codes to machine-readable error type identifiers
_ERROR_TYPE_MAP: dict[int, str] = {
    status.HTTP_401_UNAUTHORIZED: "authentication_error",
    status.HTTP_403_FORBIDDEN: "authorization_error",
    status.HTTP_404_NOT_FOUND: "not_found",
    status.HTTP_409_CONFLICT: "conflict_error",
    status.HTTP_429_TOO_MANY_REQUESTS: "rate_limit_error",
}


def register_exception_handlers(app: FastAPI) -> None:
    """
    Install standardised exception handlers on a FastAPI application.

    Handles:

    * ``HTTPException`` — returns typed error responses with
      ``WWW-Authenticate`` headers preserved for 401/403 responses.
    * ``RequestValidationError`` — returns a 422 with per-field detail.
    * ``Exception`` (catch-all) — returns a generic 500 with request-ID
      for correlation, and logs the full traceback.

    Args:
        app: The FastAPI application instance.
    """

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        error_type = _ERROR_TYPE_MAP.get(exc.status_code, "http_error")

        # Log auth failures at warning level for security monitoring
        if exc.status_code in (401, 403):
            user_id = getattr(request.state, "auth_user_id", None)
            logger.warning(
                "auth_error_response",
                status_code=exc.status_code,
                error_type=error_type,
                path=request.url.path,
                method=request.method,
                user_id=user_id,
                detail=str(exc.detail),
            )

        body = ErrorResponse(
            error=error_type,
            message=str(exc.detail),
            request_id=request_id,
        )

        # Preserve auth headers (WWW-Authenticate, Retry-After)
        response_headers: dict[str, str] = {}
        if hasattr(exc, "headers") and exc.headers:
            response_headers.update(exc.headers)

        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(mode="json"),
            headers=response_headers or None,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        details = [
            ErrorDetail(
                field=" -> ".join(str(loc) for loc in err.get("loc", [])),
                message=err.get("msg", "Validation error"),
                code=err.get("type"),
            )
            for err in exc.errors()
        ]
        body = ErrorResponse(
            error="validation_error",
            message="Request validation failed.",
            details=details,
            request_id=request_id,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=body.model_dump(mode="json"),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.error(
            "unhandled_exception",
            request_id=request_id,
            path=request.url.path,
            method=request.method,
            error=str(exc),
            exc_info=True,
        )
        body = ErrorResponse(
            error="internal_server_error",
            message="An unexpected error occurred. Contact support if this persists.",
            request_id=request_id,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(mode="json"),
        )
