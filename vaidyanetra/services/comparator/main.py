"""
FastAPI application entry point for the VaidyaNetra Comparator service.

Configures the ASGI application with:

* **Lifespan** -- async startup (database engine, Redis connection) and
  shutdown (connection pool disposal) hooks.
* **CORS** -- origins loaded from configuration.
* **Middleware** -- request-ID, correlation-ID, and request-logging
  middleware from the shared ``common.middleware`` package.
* **Routers** -- comparison and health-check endpoints.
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
from vaidyanetra.services.comparator.config import get_comparator_settings
from vaidyanetra.services.comparator.routers.compare import (
    router as compare_router,
)
from vaidyanetra.services.comparator.routers.health import (
    router as health_router,
)
from vaidyanetra.services.comparator.services.ml_comparator import (
    load_embedding_model,
    load_cross_encoder,
    unload_all_models as unload_comparator_models,
)

logger = get_logger(__name__)


# -- Lifespan -----------------------------------------------------------------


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
    settings = get_comparator_settings()

    # Startup
    setup_logging(log_level=settings.LOG_LEVEL.value, log_format=settings.LOG_FORMAT)
    logger.info(
        "comparator_starting",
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

    # Load ML models for deep comparison
    try:
        load_embedding_model(
            model_name=settings.COMPARATOR_EMBEDDING_MODEL_NAME,
            device=settings.COMPARATOR_EMBEDDING_DEVICE,
        )
        logger.info("comparator_embedding_model_ready")
    except Exception as exc:
        logger.warning(
            "embedding_model_load_failed; deep comparison unavailable",
            error=str(exc),
        )

    if settings.COMPARATOR_CROSS_ENCODER_ENABLED:
        try:
            load_cross_encoder(
                model_name=settings.COMPARATOR_CROSS_ENCODER_MODEL_NAME,
            )
            logger.info("cross_encoder_ready")
        except Exception as exc:
            logger.warning(
                "cross_encoder_load_failed; high-accuracy scoring unavailable",
                error=str(exc),
            )

    yield

    # Shutdown
    logger.info("comparator_shutting_down")
    try:
        unload_comparator_models()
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
    logger.info("comparator_stopped")


# -- Application factory ------------------------------------------------------


def create_app() -> FastAPI:
    """
    Build and configure the FastAPI application.

    Returns:
        A fully-configured :class:`FastAPI` instance ready to be
        served by an ASGI server such as Uvicorn.
    """
    settings = get_comparator_settings()

    app = FastAPI(
        title="VaidyaNetra Comparator Service",
        description=(
            "Document comparison service for Indian medical and regulatory "
            "documents. Features semantic sentence alignment via Sentence "
            "Transformers (MPNet/MiniLM), cross-encoder high-accuracy "
            "similarity, token-level Levenshtein diff, change significance "
            "scoring, and structured diff with highlighted changes."
        ),
        version=settings.APP_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # -- CORS -----------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -- Common middleware (request-ID, correlation-ID, logging) ---------------
    register_middleware(app)

    # -- Routers --------------------------------------------------------------
    app.include_router(compare_router)
    app.include_router(health_router)

    # -- Exception handlers ---------------------------------------------------
    register_exception_handlers(app)

    return app


# Module-level application instance for ``uvicorn main:app``
app = create_app()
