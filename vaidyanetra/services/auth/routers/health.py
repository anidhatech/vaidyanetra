"""
Health-check endpoint for the Auth service.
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

logger = get_logger(__name__)

router = APIRouter(tags=["health"])


async def _get_redis_dep() -> RedisClient:
    return await get_redis()


async def _check_database(db: AsyncSession) -> str:
    try:
        await db.execute(text("SELECT 1"))
        return "connected"
    except Exception as exc:
        logger.warning("health_db_check_failed", error=str(exc))
        return f"error: {exc}"


async def _check_redis(redis: RedisClient) -> str:
    try:
        pong = await redis.ping()
        return "connected" if pong else "error: no PONG"
    except Exception as exc:
        logger.warning("health_redis_check_failed", error=str(exc))
        return f"error: {exc}"


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
)
async def health(
    db: AsyncSession = Depends(get_db),
    redis: RedisClient = Depends(_get_redis_dep),
) -> HealthResponse:
    """Check Auth service health including database and Redis."""
    db_status = await _check_database(db)
    redis_status = await _check_redis(redis)

    all_healthy = db_status == "connected" and redis_status == "connected"

    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        service="auth",
        version="0.1.0",
        timestamp=datetime.utcnow(),
        details={
            "database": db_status,
            "redis": redis_status,
        },
    )
