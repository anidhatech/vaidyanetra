"""
FastAPI application entry point for the VaidyaNetra Validator service.

Configures the ASGI application with:

* **Lifespan** -- async startup (database engine, Redis connection) and
  shutdown (connection pool disposal) hooks.
* **CORS** -- origins loaded from configuration.
* **Middleware** -- request-ID, correlation-ID, and request-logging
  middleware from the shared ``common.middleware`` package.
* **Routers** -- validation and health-check endpoints.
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
from vaidyanetra.services.validator.config import get_validator_settings
from vaidyanetra.services.validator.routers.validate import (
    router as validate_router,
)
from vaidyanetra.services.validator.routers.health import (
    router as health_router,
)
from vaidyanetra.services.validator.services.sae_classifier import (
    load_sae_model,
    unload_sae_model,
)
from vaidyanetra.services.validator.services.duplicate_detector import (
    load_embedding_model,
    unload_embedding_model,
)
from vaidyanetra.services.validator.services.validation_scorer import (
    load_xgboost_model,
    unload_xgboost_model,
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
    settings = get_validator_settings()

    # Startup
    setup_logging(log_level=settings.LOG_LEVEL.value, log_format=settings.LOG_FORMAT)
    logger.info(
        "validator_starting",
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

    # Load ML models for validation pipeline
    try:
        load_sae_model(
            model_name=settings.VALIDATOR_SAE_MODEL_NAME,
            device=settings.VALIDATOR_SAE_DEVICE,
        )
        logger.info("sae_classifier_ready")
    except Exception as exc:
        logger.warning(
            "sae_model_load_failed; SAE classification unavailable",
            error=str(exc),
        )

    try:
        load_embedding_model(
            model_name=settings.VALIDATOR_EMBEDDING_MODEL_NAME,
        )
        logger.info("embedding_model_ready")
    except Exception as exc:
        logger.warning(
            "embedding_model_load_failed; duplicate detection unavailable",
            error=str(exc),
        )

    try:
        load_xgboost_model(
            model_path=settings.VALIDATOR_XGBOOST_MODEL_PATH,
        )
        logger.info("xgboost_scorer_ready")
    except Exception as exc:
        logger.warning(
            "xgboost_model_load_failed; validation scoring unavailable",
            error=str(exc),
        )

    yield

    # Shutdown
    logger.info("validator_shutting_down")
    try:
        unload_sae_model()
        unload_embedding_model()
        unload_xgboost_model()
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
    logger.info("validator_stopped")


# -- Application factory ------------------------------------------------------


def create_app() -> FastAPI:
    """
    Build and configure the FastAPI application.

    Returns:
        A fully-configured :class:`FastAPI` instance ready to be
        served by an ASGI server such as Uvicorn.
    """
    settings = get_validator_settings()

    app = FastAPI(
        title="VaidyaNetra Validator Service",
        description=(
            "Compliance validation service for Indian medical and regulatory "
            "documents. Features rule-based compliance checks, DeBERTa SAE "
            "severity classification, sentence-embedding duplicate detection, "
            "XGBoost completeness scoring with SHAP explainability, and "
            "schema-driven field validation."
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
    app.include_router(validate_router)
    app.include_router(health_router)

    # -- Exception handlers ---------------------------------------------------
    register_exception_handlers(app)

    return app


# Module-level application instance for ``uvicorn main:app``
app = create_app()
