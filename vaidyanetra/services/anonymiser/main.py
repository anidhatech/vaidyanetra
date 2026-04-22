"""
FastAPI application entry point for the VaidyaNetra Anonymiser service.

Configures the ASGI application with:

* **Lifespan** -- async startup (database engine, Redis connection,
  NER model loading) and shutdown (connection pool disposal) hooks.
* **CORS** -- origins loaded from configuration.
* **Middleware** -- request-ID, correlation-ID, and request-logging
  middleware from the shared ``common.middleware`` package.
* **Routers** -- anonymisation and health-check endpoints.
* **Exception handlers** -- global handlers for ``HTTPException``,
  ``RequestValidationError``, and unhandled exceptions that return
  the standardised :class:`ErrorResponse` envelope.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from vaidyanetra.common.db import dispose_engine, init_engine
from vaidyanetra.common.exceptions import register_exception_handlers
from vaidyanetra.common.middleware import register_middleware
from vaidyanetra.common.utils.logging import get_logger, setup_logging
from vaidyanetra.common.utils.redis import close_redis, get_redis
from vaidyanetra.common.utils.storage import get_storage
from vaidyanetra.services.anonymiser.config import get_anonymiser_settings
from vaidyanetra.services.anonymiser.routers.anonymise import (
    router as anonymise_router,
)
from vaidyanetra.services.anonymiser.routers.health import (
    router as health_router,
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
    6. Optionally load the ClinicalBERT NER model.
    7. Wire up the hybrid detection engine and anonymisation service.

    **Shutdown**:

    1. Close the Redis connection pool.
    2. Dispose the SQLAlchemy engine and release database connections.

    Yields:
        Control to the running application.
    """
    settings = get_anonymiser_settings()

    # Startup
    setup_logging(log_level=settings.LOG_LEVEL.value, log_format=settings.LOG_FORMAT)
    logger.info(
        "anonymiser_starting",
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

    # ── Initialise detection engines ──────────────────────────────
    from vaidyanetra.services.anonymiser.services.anonymisation_service import (
        AnonymisationService,
    )
    from vaidyanetra.services.anonymiser.services.hybrid_engine import (
        HybridDetectionEngine,
    )
    from vaidyanetra.services.anonymiser.services.ner_engine import (
        NERDetectionEngine,
    )

    ner_engine: NERDetectionEngine | None = None
    if settings.ANONYMISER_NER_ENABLED:
        try:
            ner_engine = NERDetectionEngine(
                checkpoint_path=settings.ANONYMISER_NER_CHECKPOINT,
                device=settings.ANONYMISER_NER_DEVICE,
                batch_size=settings.ANONYMISER_NER_BATCH_SIZE,
                min_confidence=settings.ANONYMISER_NER_MIN_CONFIDENCE,
            )
            ner_engine.load()
            logger.info(
                "ner_engine_loaded",
                checkpoint=settings.ANONYMISER_NER_CHECKPOINT,
                device=settings.ANONYMISER_NER_DEVICE,
            )
        except Exception:
            logger.exception(
                "ner_engine_load_failed; falling back to regex-only mode."
            )
            ner_engine = None
    else:
        logger.info(
            "ner_engine_disabled; using regex-only detection. "
            "Set VAIDYANETRA_ANONYMISER_NER_ENABLED=true to enable."
        )

    hybrid_engine = HybridDetectionEngine(
        ner_engine=ner_engine,
        overlap_threshold=settings.ANONYMISER_OVERLAP_THRESHOLD,
    )
    anonymisation_service = AnonymisationService(hybrid_engine)

    # Store service on app state for access in endpoints
    app.state.anonymisation_service = anonymisation_service
    app.state.ner_engine = ner_engine

    logger.info(
        "anonymisation_service_ready",
        ner_available=hybrid_engine.has_ner,
    )

    yield

    # Shutdown
    logger.info("anonymiser_shutting_down")
    try:
        await close_redis()
    except Exception:
        pass
    try:
        await dispose_engine()
    except Exception:
        pass
    logger.info("anonymiser_stopped")


# ── Application factory ─────────────────────────────────────────────


def create_app() -> FastAPI:
    """
    Build and configure the FastAPI application.

    Returns:
        A fully-configured :class:`FastAPI` instance ready to be
        served by an ASGI server such as Uvicorn.
    """
    settings = get_anonymiser_settings()

    app = FastAPI(
        title="VaidyaNetra Anonymiser Service",
        description=(
            "PII/PHI de-identification service for Indian medical documents. "
            "Detects and redacts Aadhaar numbers, PAN, phone numbers, email "
            "addresses, names, dates of birth, addresses, diagnoses, "
            "medications, procedures, and hospital IDs.  Supports hybrid "
            "detection (regex + ClinicalBERT NER) and pseudonymisation."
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
    app.include_router(anonymise_router)
    app.include_router(health_router)

    # ── Exception handlers ───────────────────────────────────────────
    register_exception_handlers(app)

    return app


# Module-level application instance for ``uvicorn main:app``
app = create_app()
