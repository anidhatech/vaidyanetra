"""
Async SQLAlchemy session factory for VaidyaNetra.

Provides a configured :class:`AsyncSession` maker and a FastAPI
dependency (``get_db``) that yields a session per request and
handles commit/rollback automatically.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from vaidyanetra.common.config import Settings, get_settings

# ---------------------------------------------------------------------------
# Module-level singletons (lazily initialised)
# ---------------------------------------------------------------------------

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _get_engine(settings: Settings | None = None) -> AsyncEngine:
    """
    Return (and cache) the global :class:`AsyncEngine`.

    Args:
        settings: Optional settings override; uses ``get_settings()``
                  when *None*.

    Returns:
        A configured :class:`AsyncEngine` backed by asyncpg.
    """
    global _engine
    if _engine is None:
        if settings is None:
            settings = get_settings()
        _engine = create_async_engine(
            settings.DATABASE_URL,
            pool_size=settings.DATABASE_POOL_SIZE,
            max_overflow=settings.DATABASE_MAX_OVERFLOW,
            pool_timeout=settings.DATABASE_POOL_TIMEOUT,
            echo=settings.DATABASE_ECHO,
            pool_pre_ping=True,
            future=True,
        )
    return _engine


def _get_session_factory(
    settings: Settings | None = None,
) -> async_sessionmaker[AsyncSession]:
    """
    Return (and cache) the global session factory.

    Args:
        settings: Optional settings override.

    Returns:
        An ``async_sessionmaker`` bound to the global engine.
    """
    global _session_factory
    if _session_factory is None:
        engine = _get_engine(settings)
        _session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return _session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that yields an async database session.

    Usage::

        @router.get("/items")
        async def list_items(db: AsyncSession = Depends(get_db)):
            ...

    The session is committed if the request handler returns without
    error, and rolled back otherwise.  The session is always closed
    at the end.

    Yields:
        An :class:`AsyncSession` instance.
    """
    factory = _get_session_factory()
    session = factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def dispose_engine() -> None:
    """
    Dispose the global engine and release all pooled connections.

    Should be called during application shutdown.
    """
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None


def init_engine(settings: Settings) -> AsyncEngine:
    """
    Explicitly initialise the global engine with the given settings.

    This is useful in application startup hooks where you want to
    control exactly when the engine is created.

    Args:
        settings: Application settings.

    Returns:
        The newly created :class:`AsyncEngine`.
    """
    global _engine, _session_factory
    _engine = None
    _session_factory = None
    return _get_engine(settings)
