"""
Shared pytest fixtures for the VaidyaNetra test suite.

Provides reusable fixtures for configuration, HTTP clients, Redis
mocks, and MinIO storage mocks used across unit and integration tests.
"""

from __future__ import annotations

from typing import Any, AsyncGenerator, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from vaidyanetra.common.config import Environment, LogLevel, Settings


# -- Configuration fixtures ---------------------------------------------------


@pytest.fixture()
def mock_settings() -> Settings:
    """
    Return a ``Settings`` instance pre-configured with test defaults.

    Uses an in-memory SQLite URL (via aiosqlite), a dummy Redis URL,
    and localhost MinIO credentials so that tests never touch real
    infrastructure.

    Returns:
        A fully-validated ``Settings`` object suitable for testing.
    """
    return Settings(
        ENVIRONMENT=Environment.TESTING,
        DEBUG=True,
        APP_NAME="VaidyaNetra-Test",
        APP_VERSION="0.0.1-test",
        DATABASE_URL="sqlite+aiosqlite:///file::memory:?cache=shared",
        DATABASE_POOL_SIZE=2,
        DATABASE_MAX_OVERFLOW=0,
        DATABASE_POOL_TIMEOUT=5,
        DATABASE_ECHO=False,
        REDIS_URL="redis://localhost:6379/15",
        REDIS_DEFAULT_TTL=60,
        MINIO_URL="localhost:9000",
        MINIO_ACCESS_KEY="testaccesskey",
        MINIO_SECRET_KEY="testsecretkey",
        MINIO_SECURE=False,
        MINIO_BUCKET_NAME="test-bucket",
        JWT_SECRET="test-secret-key-do-not-use-in-production",
        JWT_ALGORITHM="HS256",
        JWT_ACCESS_TOKEN_EXPIRE_MINUTES=5,
        JWT_REFRESH_TOKEN_EXPIRE_DAYS=1,
        LOG_LEVEL=LogLevel.DEBUG,
        LOG_FORMAT="console",
        CORS_ORIGINS="http://localhost:3000",
    )


# -- HTTP client fixtures ----------------------------------------------------


@pytest.fixture()
def async_client_factory() -> Callable:
    """
    Return a factory callable that creates an ``httpx.AsyncClient``
    bound to a given FastAPI application.

    The factory accepts a FastAPI ``app`` instance and returns an
    async context manager yielding an ``AsyncClient``. The client
    uses ``ASGITransport`` so no real network I/O occurs.

    Usage in tests::

        async with async_client_factory(app) as client:
            response = await client.get("/health")

    Returns:
        A callable ``(app) -> AsyncContextManager[AsyncClient]``.
    """

    class _ClientFactory:
        """Callable wrapper that produces async HTTP test clients."""

        def __call__(self, app: Any) -> AsyncClient:
            """
            Create an ``AsyncClient`` for the given ASGI application.

            Args:
                app: A FastAPI (or any ASGI) application instance.

            Returns:
                An ``httpx.AsyncClient`` configured to communicate
                with the application via in-process transport.
            """
            transport = ASGITransport(app=app)
            return AsyncClient(
                transport=transport,
                base_url="http://testserver",
            )

    return _ClientFactory()


# -- Redis mock fixtures -----------------------------------------------------


@pytest.fixture()
def mock_redis_client() -> AsyncMock:
    """
    Return a fully-mocked async Redis client.

    The mock simulates an in-memory key-value store so that tests
    can call ``get``, ``set``, ``delete``, ``exists``, ``ping``,
    and ``incr`` without a running Redis instance.

    Supported operations:

    * ``get(key)`` -- returns the stored value or ``None``.
    * ``set(key, value, ex=...)`` -- stores a value (TTL ignored).
    * ``delete(key)`` -- removes a key, returns ``1`` if found.
    * ``exists(key)`` -- returns ``1`` if the key is present.
    * ``ping()`` -- always returns ``True``.
    * ``incr(key, amount)`` -- atomically increments an integer key.

    Returns:
        An ``AsyncMock`` that behaves like ``redis.asyncio.Redis``.
    """
    store: dict[str, Any] = {}
    mock = AsyncMock()

    async def _get(key: str) -> Any | None:
        return store.get(key)

    async def _set(key: str, value: Any, ex: int | None = None) -> None:
        store[key] = value

    async def _delete(key: str) -> int:
        if key in store:
            del store[key]
            return 1
        return 0

    async def _exists(key: str) -> int:
        return 1 if key in store else 0

    async def _ping() -> bool:
        return True

    async def _incrby(key: str, amount: int = 1) -> int:
        current = int(store.get(key, 0))
        store[key] = str(current + amount)
        return current + amount

    mock.get = AsyncMock(side_effect=_get)
    mock.set = AsyncMock(side_effect=_set)
    mock.delete = AsyncMock(side_effect=_delete)
    mock.exists = AsyncMock(side_effect=_exists)
    mock.ping = AsyncMock(side_effect=_ping)
    mock.incrby = AsyncMock(side_effect=_incrby)
    mock.aclose = AsyncMock()
    mock.pipeline = MagicMock()
    mock._store = store  # expose for assertions

    return mock


# -- MinIO storage mock fixtures ---------------------------------------------


@pytest.fixture()
def mock_minio_storage() -> MagicMock:
    """
    Return a mocked ``MinIOStorage`` instance.

    The mock simulates an in-memory object store so that tests can
    call ``upload_bytes``, ``download_bytes``, ``exists``, ``delete``,
    ``presigned_url``, and ``ensure_bucket`` without a running MinIO
    server.

    Supported operations:

    * ``upload_bytes(data, object_name, content_type)`` -- stores bytes.
    * ``upload_file(file_path, object_name, content_type)`` -- records call.
    * ``download_bytes(object_name)`` -- returns stored bytes.
    * ``exists(object_name)`` -- returns ``True`` if the object is stored.
    * ``delete(object_name)`` -- removes an object from the store.
    * ``presigned_url(object_name, expires)`` -- returns a dummy URL.
    * ``ensure_bucket()`` -- no-op.

    Returns:
        A ``MagicMock`` that behaves like ``MinIOStorage``.
    """
    objects: dict[str, bytes] = {}
    mock = MagicMock()

    def _upload_bytes(
        data: bytes,
        object_name: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        objects[object_name] = data
        return object_name

    def _upload_file(
        file_path: str,
        object_name: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        objects[object_name] = b"<file-content-placeholder>"
        return object_name

    def _download_bytes(object_name: str) -> bytes:
        if object_name not in objects:
            raise KeyError(f"Object '{object_name}' not found in mock store.")
        return objects[object_name]

    def _exists(object_name: str) -> bool:
        return object_name in objects

    def _delete(object_name: str) -> None:
        objects.pop(object_name, None)

    def _presigned_url(
        object_name: str,
        expires: Any = None,
    ) -> str:
        return f"http://localhost:9000/test-bucket/{object_name}?presigned=true"

    mock.upload_bytes = MagicMock(side_effect=_upload_bytes)
    mock.upload_file = MagicMock(side_effect=_upload_file)
    mock.download_bytes = MagicMock(side_effect=_download_bytes)
    mock.exists = MagicMock(side_effect=_exists)
    mock.delete = MagicMock(side_effect=_delete)
    mock.presigned_url = MagicMock(side_effect=_presigned_url)
    mock.ensure_bucket = MagicMock()
    mock._objects = objects  # expose for assertions

    return mock
