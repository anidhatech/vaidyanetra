"""
FastAPI application entry point for the VaidyaNetra Auth service.

Provides user authentication, JWT token issuance/refresh,
and admin-controlled user registration.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from vaidyanetra.common.db import dispose_engine, init_engine
from vaidyanetra.common.exceptions import register_exception_handlers
from vaidyanetra.common.middleware import register_middleware
from vaidyanetra.common.utils.logging import get_logger, setup_logging
from vaidyanetra.common.utils.redis import close_redis, get_redis
from vaidyanetra.services.auth.config import get_auth_settings
from vaidyanetra.services.auth.routers.audit import router as audit_router
from vaidyanetra.services.auth.routers.auth import router as auth_router
from vaidyanetra.services.auth.routers.health import router as health_router
from vaidyanetra.services.auth.routers.mfa import router as mfa_router
from vaidyanetra.services.auth.routers.sso import router as sso_router

logger = get_logger(__name__)


# ── Lifespan ────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup: DB engine + Redis. Shutdown: dispose connections."""
    settings = get_auth_settings()

    setup_logging(log_level=settings.LOG_LEVEL.value, log_format=settings.LOG_FORMAT)
    logger.info(
        "auth_starting",
        environment=settings.ENVIRONMENT.value,
        version=settings.APP_VERSION,
    )

    try:
        init_engine(settings)
        logger.info("database_engine_initialised")
    except Exception as exc:
        logger.warning("database_engine_init_failed", error=str(exc))

    try:
        await get_redis()
        logger.info("redis_connected")
    except Exception as exc:
        logger.warning("redis_connection_failed", error=str(exc))

    yield

    logger.info("auth_shutting_down")
    try:
        await close_redis()
    except Exception:
        pass
    try:
        await dispose_engine()
    except Exception:
        pass
    logger.info("auth_stopped")


# ── Application factory ─────────────────────────────────────────────


def create_app() -> FastAPI:
    """Build and configure the Auth FastAPI application."""
    settings = get_auth_settings()

    app = FastAPI(
        title="VaidyaNetra Auth Service",
        description=(
            "Authentication and authorisation service for the VaidyaNetra "
            "platform. Provides JWT-based login, token refresh, user profile "
            "retrieval, and admin-controlled user registration."
        ),
        version=settings.APP_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ── CORS ─────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Common middleware ────────────────────────────────────────────
    register_middleware(app)

    # ── Routers ──────────────────────────────────────────────────────
    app.include_router(auth_router)
    app.include_router(mfa_router)
    app.include_router(sso_router)
    app.include_router(audit_router)
    app.include_router(health_router)

    # ── Exception handlers ───────────────────────────────────────────
    register_exception_handlers(app)

    return app


# Module-level application instance for ``uvicorn main:app``
app = create_app()
