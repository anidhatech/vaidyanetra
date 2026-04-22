"""
Integration tests for health-check endpoints across all VaidyaNetra services.

Each test creates a minimal FastAPI application using the service's
``create_app`` factory and issues a GET request to ``/health``.  Tests
are skipped if required dependencies (database, Redis, MinIO) are not
available, since integration tests assume infrastructure may not be
running in CI.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient


# -- Helpers -----------------------------------------------------------------


def _can_import(module_path: str) -> bool:
    """
    Check whether a dotted module path can be imported.

    Args:
        module_path: Fully qualified module path (e.g.
            ``"vaidyanetra.services.anonymiser.main"``).

    Returns:
        ``True`` if the module is importable, ``False`` otherwise.
    """
    try:
        __import__(module_path)
        return True
    except ImportError:
        return False


# -- Shared patching context -------------------------------------------------


def _lifespan_patches():
    """
    Return a list of mock patches that neutralise infrastructure
    dependencies (database engine, Redis, MinIO) so that the FastAPI
    application can start without a live backend.

    Returns:
        A list of ``unittest.mock.patch`` context managers.
    """
    return [
        patch(
            "vaidyanetra.common.db.session.init_engine",
            return_value=MagicMock(),
        ),
        patch(
            "vaidyanetra.common.db.session.dispose_engine",
            new_callable=AsyncMock,
        ),
        patch(
            "vaidyanetra.common.db.init_engine",
            return_value=MagicMock(),
        ),
        patch(
            "vaidyanetra.common.db.dispose_engine",
            new_callable=AsyncMock,
        ),
        patch(
            "vaidyanetra.common.utils.redis.get_redis",
            new_callable=AsyncMock,
            return_value=MagicMock(),
        ),
        patch(
            "vaidyanetra.common.utils.redis.close_redis",
            new_callable=AsyncMock,
        ),
        patch(
            "vaidyanetra.common.utils.storage.get_storage",
            return_value=MagicMock(),
        ),
    ]


# -- Anonymiser health endpoint ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _can_import("vaidyanetra.services.anonymiser.main"),
    reason="Anonymiser service not importable",
)
async def test_anonymiser_health_endpoint() -> None:
    """GET /health on the anonymiser service returns HTTP 200."""
    patches = _lifespan_patches()
    for p in patches:
        p.start()

    try:
        from vaidyanetra.services.anonymiser.main import create_app

        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data.get("status") in ("healthy", "degraded", "ok")
    finally:
        for p in patches:
            p.stop()


# -- Summariser health endpoint ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _can_import("vaidyanetra.services.summariser.main"),
    reason="Summariser service not importable",
)
async def test_summariser_health_endpoint() -> None:
    """GET /health on the summariser service returns HTTP 200."""
    patches = _lifespan_patches()
    for p in patches:
        p.start()

    try:
        from vaidyanetra.services.summariser.main import create_app

        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data.get("status") in ("healthy", "degraded", "ok")
    finally:
        for p in patches:
            p.stop()


# -- Validator health endpoint -----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _can_import("vaidyanetra.services.validator.main"),
    reason="Validator service not importable",
)
async def test_validator_health_endpoint() -> None:
    """GET /health on the validator service returns HTTP 200."""
    patches = _lifespan_patches()
    for p in patches:
        p.start()

    try:
        from vaidyanetra.services.validator.main import create_app

        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data.get("status") in ("healthy", "degraded", "ok")
    finally:
        for p in patches:
            p.stop()


# -- Comparator health endpoint ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _can_import("vaidyanetra.services.comparator.main"),
    reason="Comparator service not importable",
)
async def test_comparator_health_endpoint() -> None:
    """GET /health on the comparator service returns HTTP 200."""
    patches = _lifespan_patches()
    for p in patches:
        p.start()

    try:
        from vaidyanetra.services.comparator.main import create_app

        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data.get("status") in ("healthy", "degraded", "ok")
    finally:
        for p in patches:
            p.stop()
