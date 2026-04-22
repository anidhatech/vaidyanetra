"""
FastAPI application entry point for the VaidyaNetra Summariser service.

Configures the ASGI application with:

* **Lifespan** -- async startup (database engine, Redis connection) and
  shutdown (connection pool disposal) hooks.
* **CORS** -- origins loaded from configuration.
* **Middleware** -- request-ID, correlation-ID, and request-logging
  middleware from the shared ``common.middleware`` package.
* **Routers** -- summarisation and health-check endpoints.
* **Exception handlers** -- global handlers for ``HTTPException``,
  ``RequestValidationError``, and unhandled exceptions that return
  the standardised :class:`ErrorResponse` envelope.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from vaidyanetra.common.db import dispose_engine, init_engine
from vaidyanetra.common.exceptions import register_exception_handlers
from vaidyanetra.common.middleware import register_middleware
from vaidyanetra.common.utils.logging import get_logger, setup_logging
from vaidyanetra.common.utils.redis import close_redis, get_redis
from vaidyanetra.common.utils.storage import get_storage
from vaidyanetra.services.summariser.config import get_summariser_settings
from vaidyanetra.services.summariser.routers.summarise import (
    router as summarise_router,
)
from vaidyanetra.services.summariser.routers.health import (
    router as health_router,
)
from vaidyanetra.services.summariser.services.ml_summariser import (
    load_bigbird_model,
    load_llama_model,
    load_nli_model,
    unload_all_models,
)

logger = get_logger(__name__)


# ── Lifespan ────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan context manager.

    **Startup**:

    1. Load and validate service configuration.
    2. Configure structured logging.
    3. Initialise the SQLAlchemy async engine and connection pool.
    4. Connect to Redis.
    5. Ensure the MinIO bucket exists.

    **Shutdown**:

    1. Close the Redis connection pool.
    2. Dispose the SQLAlchemy engine and release database connections.

    Yields:
        Control to the running application.
    """
    settings = get_summariser_settings()

    # Startup
    setup_logging(log_level=settings.LOG_LEVEL.value, log_format=settings.LOG_FORMAT)
    logger.info(
        "summariser_starting",
        environment=settings.ENVIRONMENT.value,
        version=settings.APP_VERSION,
    )

    try:
        init_engine(settings)
        logger.info("database_engine_initialised")
    except Exception as exc:
        logger.warning("database_engine_init_failed", error=str(exc))

    try:
        redis = await get_redis()
        logger.info("redis_connected")
    except Exception as exc:
        logger.warning("redis_connection_failed; running in degraded mode", error=str(exc))

    try:
        storage = get_storage()
        logger.info("minio_storage_ready", bucket=settings.MINIO_BUCKET_NAME)
    except Exception as exc:
        logger.warning("minio_connection_failed; running in degraded mode", error=str(exc))

    # Load ML models (BigBird-PEGASUS, optional LLaMA 3, NLI)
    try:
        load_bigbird_model(
            model_name=settings.SUMMARISER_BIGBIRD_MODEL_NAME,
            device=settings.SUMMARISER_BIGBIRD_DEVICE,
        )
        logger.info("bigbird_pegasus_ready")
    except Exception as exc:
        logger.warning(
            "bigbird_model_load_failed; ML summarisation unavailable",
            error=str(exc),
        )

    if settings.SUMMARISER_LLAMA_ENABLED:
        try:
            load_llama_model(
                model_name=settings.SUMMARISER_LLAMA_MODEL_NAME,
                device=settings.SUMMARISER_LLAMA_DEVICE,
            )
            logger.info("llama3_refinement_ready")
        except Exception as exc:
            logger.warning(
                "llama_model_load_failed; refinement unavailable",
                error=str(exc),
            )

    if settings.SUMMARISER_CONSISTENCY_CHECK_ENABLED:
        try:
            load_nli_model(
                model_name=settings.SUMMARISER_NLI_MODEL_NAME,
            )
            logger.info("nli_consistency_model_ready")
        except Exception as exc:
            logger.warning(
                "nli_model_load_failed; consistency scoring unavailable",
                error=str(exc),
            )

    yield

    # Shutdown
    logger.info("summariser_shutting_down")
    try:
        unload_all_models()
    except Exception:
        pass
    try:
        await close_redis()
    except Exception:
        pass
    try:
        await dispose_engine()
    except Exception:
        pass
    logger.info("summariser_stopped")


# ── Application factory ─────────────────────────────────────────────


def create_app() -> FastAPI:
    """
    Build and configure the FastAPI application.

    Returns:
        A fully-configured :class:`FastAPI` instance ready to be
        served by an ASGI server such as Uvicorn.
    """
    settings = get_summariser_settings()

    app = FastAPI(
        title="VaidyaNetra Summariser Service",
        description=(
            "Document summarisation service for Indian medical and "
            "regulatory documents. Supports long-context abstractive "
            "summarisation via BigBird-PEGASUS (10K+ tokens), optional "
            "LLaMA 3 refinement, section-wise summaries, factual "
            "consistency scoring, and TF-IDF extractive fallback."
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

    # ── Common middleware (request-ID, correlation-ID, logging) ──────
    register_middleware(app)

    # ── Routers ──────────────────────────────────────────────────────
    app.include_router(summarise_router)
    app.include_router(health_router)

    # ── Exception handlers ───────────────────────────────────────────
    register_exception_handlers(app)

    return app


# Module-level application instance for ``uvicorn main:app``
app = create_app()
