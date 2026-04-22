"""
Async Redis client wrapper for VaidyaNetra.

Provides a connection-pooled async Redis client with typed
convenience methods for common cache operations (get / set / delete).
"""

from __future__ import annotations

import json
from typing import Any, Optional

import redis.asyncio as aioredis

from vaidyanetra.common.config import Settings, get_settings
from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)

# Module-level singleton
_redis_client: RedisClient | None = None


class RedisClient:
    """
    Async Redis wrapper with a managed connection pool.

    Args:
        settings: Application settings. Uses ``get_settings()`` when
            omitted.

    Example::

        client = RedisClient()
        await client.connect()
        await client.set("key", {"data": 1}, ttl=300)
        value = await client.get("key")
        await client.close()
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._pool: aioredis.ConnectionPool | None = None
        self._redis: aioredis.Redis | None = None

    # ── Lifecycle ────────────────────────────────────────────────────

    async def connect(self) -> None:
        """
        Initialise the connection pool and create the Redis client.

        Safe to call multiple times; subsequent calls are no-ops.
        """
        if self._redis is not None:
            return

        self._pool = aioredis.ConnectionPool.from_url(
            self._settings.REDIS_URL,
            max_connections=20,
            decode_responses=True,
        )
        self._redis = aioredis.Redis(connection_pool=self._pool)
        logger.info("redis_connected", url=self._settings.REDIS_URL)

    async def close(self) -> None:
        """
        Close the Redis client and release all pooled connections.
        """
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
        if self._pool is not None:
            await self._pool.disconnect()
            self._pool = None
            logger.info("redis_disconnected")

    @property
    def client(self) -> aioredis.Redis:
        """
        Return the underlying ``aioredis.Redis`` instance.

        Raises:
            RuntimeError: If :meth:`connect` has not been called.
        """
        if self._redis is None:
            raise RuntimeError(
                "Redis client is not connected. Call 'await connect()' first."
            )
        return self._redis

    # ── Cache operations ─────────────────────────────────────────────

    async def get(self, key: str) -> Any | None:
        """
        Retrieve a cached value by key.

        The stored JSON string is automatically deserialised.

        Args:
            key: Cache key.

        Returns:
            The deserialised value, or ``None`` if the key does not
            exist or has expired.
        """
        raw: str | None = await self.client.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw

    async def set(
        self,
        key: str,
        value: Any,
        ttl: int | None = None,
    ) -> None:
        """
        Store a value in the cache.

        The value is serialised to JSON before storage.

        Args:
            key: Cache key.
            value: Any JSON-serialisable value.
            ttl: Time-to-live in seconds.  Falls back to
                ``Settings.REDIS_DEFAULT_TTL`` when ``None``.
        """
        if ttl is None:
            ttl = self._settings.REDIS_DEFAULT_TTL
        serialised = json.dumps(value, default=str)
        await self.client.set(key, serialised, ex=ttl)

    async def delete(self, key: str) -> bool:
        """
        Delete a key from the cache.

        Args:
            key: Cache key to remove.

        Returns:
            ``True`` if the key existed and was deleted.
        """
        result = await self.client.delete(key)
        return bool(result)

    async def exists(self, key: str) -> bool:
        """
        Check whether a key exists in the cache.

        Args:
            key: Cache key.

        Returns:
            ``True`` if the key exists.
        """
        result = await self.client.exists(key)
        return bool(result)

    async def set_many(
        self,
        mapping: dict[str, Any],
        ttl: int | None = None,
    ) -> None:
        """
        Store multiple key-value pairs atomically.

        Args:
            mapping: Dictionary of key-value pairs.
            ttl: Shared TTL in seconds for all keys.
        """
        if ttl is None:
            ttl = self._settings.REDIS_DEFAULT_TTL
        pipe = self.client.pipeline(transaction=True)
        for key, value in mapping.items():
            serialised = json.dumps(value, default=str)
            pipe.set(key, serialised, ex=ttl)
        await pipe.execute()

    async def delete_pattern(self, pattern: str) -> int:
        """
        Delete all keys matching a glob pattern.

        Uses ``SCAN`` internally to avoid blocking the server.

        Args:
            pattern: Redis glob pattern (e.g. ``"cache:user:*"``).

        Returns:
            Number of keys deleted.
        """
        deleted = 0
        async for key in self.client.scan_iter(match=pattern, count=100):
            await self.client.delete(key)
            deleted += 1
        return deleted

    async def incr(self, key: str, amount: int = 1) -> int:
        """
        Increment an integer value atomically.

        Args:
            key: Cache key.
            amount: Increment step (may be negative).

        Returns:
            The new value after incrementing.
        """
        return await self.client.incrby(key, amount)

    # ── Health ───────────────────────────────────────────────────────

    async def ping(self) -> bool:
        """
        Ping the Redis server to verify connectivity.

        Returns:
            ``True`` if the server responded with ``PONG``.
        """
        try:
            return await self.client.ping()
        except Exception:
            return False


async def get_redis() -> RedisClient:
    """
    Return (and lazily connect) a module-level :class:`RedisClient`.

    Intended for use as a FastAPI dependency or during app startup.

    Returns:
        A connected :class:`RedisClient` singleton.
    """
    global _redis_client
    if _redis_client is None:
        _redis_client = RedisClient()
    if _redis_client._redis is None:
        await _redis_client.connect()
    return _redis_client


async def close_redis() -> None:
    """
    Close the module-level Redis client.

    Should be called during application shutdown.
    """
    global _redis_client
    if _redis_client is not None:
        await _redis_client.close()
        _redis_client = None
