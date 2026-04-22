"""
FastAPI application entry point for the VaidyaNetra Report Generator service.

Configures the ASGI application with:

* **Lifespan** -- async startup (database engine, Redis connection, LLM
  model loading) and shutdown (connection pool disposal, model unloading)
  hooks.
* **CORS** -- origins loaded from configuration.
* **Middleware** -- request-ID, correlation-ID, and request-logging
  middleware from the shared ``common.middleware`` package.
* **Routers** -- report generation and health-check endpoints.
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
from vaidyanetra.services.report_generator.config import get_report_generator_settings
from vaidyanetra.services.report_generator.routers.report import (
    router as report_router,
)
from vaidyanetra.services.report_generator.routers.health import (
    router as health_router,
)
from vaidyanetra.services.report_generator.services.report_engine import (
    load_llama_model,
    load_flan_model,
    unload_all_models as unload_report_models,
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
    6. Load LLM models (LLaMA 3 primary, Flan-T5 fallback).

    **Shutdown**:

    1. Unload LLM models.
    2. Close the Redis connection pool.
    3. Dispose the SQLAlchemy engine and release database connections.

    Yields:
        Control to the running application.
    """
    settings = get_report_generator_settings()

    # Startup
    setup_logging(log_level=settings.LOG_LEVEL.value, log_format=settings.LOG_FORMAT)
    logger.info(
        "report_generator_starting",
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

    # Load LLM models
    if settings.REPORT_LLAMA_ENABLED:
        try:
            load_llama_model(
                model_name=settings.REPORT_LLAMA_MODEL_NAME,
                device=settings.REPORT_LLAMA_DEVICE,
            )
            logger.info("llama_model_ready")
        except Exception as exc:
            logger.warning(
                "llama_model_load_failed; will use flan-t5 fallback",
                error=str(exc),
            )

    # Always try to load Flan-T5 as fallback
    try:
        load_flan_model(
            model_name=settings.REPORT_FLAN_T5_MODEL_NAME,
            device=settings.REPORT_FLAN_T5_DEVICE,
        )
        logger.info("flan_t5_model_ready")
    except Exception as exc:
        logger.warning(
            "flan_t5_model_load_failed; report generation may be unavailable",
            error=str(exc),
        )

    yield

    # Shutdown
    logger.info("report_generator_shutting_down")
    try:
        unload_report_models()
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
    logger.info("report_generator_stopped")


# -- Application factory ------------------------------------------------------


def create_app() -> FastAPI:
    """
    Build and configure the FastAPI application.

    Returns:
        A fully-configured :class:`FastAPI` instance ready to be
        served by an ASGI server such as Uvicorn.
    """
    settings = get_report_generator_settings()

    app = FastAPI(
        title="VaidyaNetra Report Generator Service",
        description=(
            "Report generation service for Indian healthcare regulatory "
            "inspections. Transforms unstructured inspection notes into "
            "structured regulatory reports using LLM-based generation "
            "(LLaMA 3 / Flan-T5) with template-based formatting and "
            "JSON + PDF output. Reports include Summary, Observations, "
            "Non-compliance findings, and Recommendations."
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
    app.include_router(report_router)
    app.include_router(health_router)

    # -- Exception handlers ---------------------------------------------------
    register_exception_handlers(app)

    return app


# Module-level application instance for ``uvicorn main:app``
app = create_app()
