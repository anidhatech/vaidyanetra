"""
VaidyaNetra shared common library.

This package provides foundational components shared across all
VaidyaNetra microservices:

* **config** -- Centralised Pydantic Settings configuration.
* **db** -- SQLAlchemy 2.0 async session factory and ORM models.
* **auth** -- JWT token management and FastAPI auth dependencies.
* **utils** -- Structured logging, MinIO storage, Redis cache, hashing.
* **schemas** -- Shared Pydantic v2 request/response schemas.
* **middleware** -- Request ID, correlation ID, and request logging.

Typical usage from a microservice::

    from vaidyanetra.common.config import get_settings
    from vaidyanetra.common.db import get_db, User, Document
    from vaidyanetra.common.auth import get_current_user, require_role
    from vaidyanetra.common.schemas import HealthResponse, DocumentStatus
    from vaidyanetra.common.middleware import register_middleware
    from vaidyanetra.common.utils import setup_logging, get_logger
"""

from vaidyanetra.common.config import Settings, get_settings
from vaidyanetra.common.schemas import (
    DocumentStatus,
    ErrorResponse,
    HealthResponse,
    PaginatedResponse,
    PaginationParams,
    UserRole,
)

__all__ = [
    "Settings",
    "get_settings",
    "DocumentStatus",
    "UserRole",
    "HealthResponse",
    "ErrorResponse",
    "PaginatedResponse",
    "PaginationParams",
]

__version__ = "0.1.0"
