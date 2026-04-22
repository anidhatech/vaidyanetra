"""
Health-check endpoint for the Report Generator service.

Returns the service status along with connectivity checks for
PostgreSQL and Redis dependencies.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.db import get_db
from vaidyanetra.common.schemas import HealthResponse
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient, get_redis
from vaidyanetra.services.report_generator.config import (
    ReportGeneratorSettings,
    get_report_generator_settings,
)

logger = get_logger(__name__)

router = APIRouter(tags=["health"])


# -- Private helpers ----------------------------------------------------------


async def _get_redis_dep() -> RedisClient:
    """Return the Redis client singleton."""
    return await get_redis()


def _get_settings_dep() -> ReportGeneratorSettings:
    """Return the report generator settings."""
    return get_report_generator_settings()


async def _check_database(db: AsyncSession) -> str:
    """
    Verify database connectivity by executing a lightweight query.

    Args:
        db: Async database session.

    Returns:
        ``"connected"`` on success, or an error description.
    """
    try:
        await db.execute(text("SELECT 1"))
        return "connected"
    except Exception as exc:
        logger.warning("health_db_check_failed", error=str(exc))
        return f"error: {exc}"


async def _check_redis(redis: RedisClient) -> str:
    """
    Verify Redis connectivity via PING.

    Args:
        redis: Connected Redis client wrapper.

    Returns:
        ``"connected"`` on success, or an error description.
    """
    try:
        pong = await redis.ping()
        return "connected" if pong else "error: no PONG"
    except Exception as exc:
        logger.warning("health_redis_check_failed", error=str(exc))
        return f"error: {exc}"


# -- Endpoint ----------------------------------------------------------------


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description=(
        "Returns the overall health of the Report Generator service, "
        "including database and Redis connectivity status."
    ),
)
async def health(
    db: AsyncSession = Depends(get_db),
    redis: RedisClient = Depends(_get_redis_dep),
    settings: ReportGeneratorSettings = Depends(_get_settings_dep),
) -> HealthResponse:
    """
    Perform health checks against all backend dependencies.

    The overall status is ``"healthy"`` only if every sub-system check
    passes. Otherwise the status is ``"degraded"``.

    Args:
        db: Injected database session.
        redis: Injected Redis client.
        settings: Injected report generator settings.

    Returns:
        A :class:`HealthResponse` with per-sub-system details.
    """
    db_status = await _check_database(db)
    redis_status = await _check_redis(redis)

    all_healthy = db_status == "connected" and redis_status == "connected"

    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        service="report-generator",
        version=settings.APP_VERSION,
        timestamp=datetime.utcnow(),
        details={
            "database": db_status,
            "redis": redis_status,
        },
    )
