"""
Shared Pydantic v2 schemas for the VaidyaNetra platform.

These schemas are used across multiple microservices to ensure
consistent request/response structures and validation rules.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field


# ── Enums ────────────────────────────────────────────────────────────


class DocumentStatus(str, enum.Enum):
    """
    Lifecycle status of a document within the processing pipeline.

    Attributes:
        PENDING: Document uploaded but not yet queued for processing.
        QUEUED: Document is queued and waiting for a worker.
        PROCESSING: Document is actively being processed.
        COMPLETED: Processing finished successfully.
        FAILED: Processing failed; see associated error details.
        ARCHIVED: Document has been archived and is no longer active.
    """

    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    ARCHIVED = "archived"


class UserRole(str, enum.Enum):
    """
    User roles for role-based access control.

    Attributes:
        ADMIN: Full platform administration privileges.
        REGULATORY_OFFICER: Regulatory officer — can review and approve.
        REVIEWER: Analyst — can upload and analyze documents.
        AUDITOR: Auditor — read-only access to reports and audit logs.
    """

    ADMIN = "admin"
    REGULATORY_OFFICER = "regulatory_officer"
    REVIEWER = "reviewer"
    AUDITOR = "auditor"


# ── Response Schemas ─────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """
    Standard health-check response returned by every microservice.

    Attributes:
        status: ``"healthy"`` or ``"degraded"``.
        service: Name of the responding service.
        version: Semantic version of the deployed service.
        timestamp: Server time when the check was executed.
        details: Optional mapping of sub-system health info.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "healthy",
                "service": "document-processor",
                "version": "0.1.0",
                "timestamp": "2025-01-15T10:30:00Z",
                "details": {"database": "connected", "redis": "connected"},
            }
        }
    )

    status: str = Field(
        ...,
        description="Overall health status.",
        examples=["healthy", "degraded"],
    )
    service: str = Field(..., description="Name of the service.")
    version: str = Field(..., description="Deployed version.")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp of the health check.",
    )
    details: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional sub-system status details.",
    )


class ErrorDetail(BaseModel):
    """
    Single error entry in an :class:`ErrorResponse`.

    Attributes:
        field: The request field that caused the error, if applicable.
        message: Human-readable error description.
        code: Machine-readable error code for client-side handling.
    """

    model_config = ConfigDict(populate_by_name=True)

    field: Optional[str] = Field(default=None, description="Affected field name.")
    message: str = Field(..., description="Error description.")
    code: Optional[str] = Field(default=None, description="Machine-readable error code.")


class ErrorResponse(BaseModel):
    """
    Standardised error response envelope.

    Attributes:
        error: Short error type identifier (e.g. ``"validation_error"``).
        message: Human-readable summary.
        details: List of individual error entries.
        request_id: Correlation ID for tracing.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error": "validation_error",
                "message": "Request validation failed.",
                "details": [
                    {
                        "field": "email",
                        "message": "Not a valid email address.",
                        "code": "invalid_email",
                    }
                ],
                "request_id": "req-abc123",
            }
        }
    )

    error: str = Field(..., description="Error type identifier.")
    message: str = Field(..., description="Human-readable summary.")
    details: list[ErrorDetail] = Field(
        default_factory=list,
        description="Individual error entries.",
    )
    request_id: Optional[str] = Field(
        default=None,
        description="Request correlation ID for tracing.",
    )


# ── Pagination ───────────────────────────────────────────────────────


class PaginationParams(BaseModel):
    """
    Query parameters for paginated list endpoints.

    Attributes:
        page: 1-based page number.
        page_size: Number of items per page (max 100).
        sort_by: Column name to sort by.
        sort_order: ``"asc"`` or ``"desc"``.
    """

    model_config = ConfigDict(populate_by_name=True)

    page: int = Field(default=1, ge=1, description="Page number (1-based).")
    page_size: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Items per page (max 100).",
    )
    sort_by: Optional[str] = Field(
        default=None,
        description="Column name to sort results by.",
    )
    sort_order: str = Field(
        default="asc",
        pattern="^(asc|desc)$",
        description="Sort direction: 'asc' or 'desc'.",
    )

    @property
    def offset(self) -> int:
        """Compute the SQL ``OFFSET`` value from page and page_size."""
        return (self.page - 1) * self.page_size

    @property
    def limit(self) -> int:
        """Alias for ``page_size`` to use directly in SQL ``LIMIT``."""
        return self.page_size


DataT = TypeVar("DataT")


class PaginatedResponse(BaseModel, Generic[DataT]):
    """
    Generic paginated response wrapper.

    Attributes:
        items: List of result items for the current page.
        total: Total number of matching items across all pages.
        page: Current page number.
        page_size: Number of items per page.
        total_pages: Total number of pages.
    """

    model_config = ConfigDict(populate_by_name=True)

    items: list[DataT] = Field(..., description="Items on this page.")
    total: int = Field(..., ge=0, description="Total matching items.")
    page: int = Field(..., ge=1, description="Current page number.")
    page_size: int = Field(..., ge=1, description="Items per page.")
    total_pages: int = Field(..., ge=0, description="Total pages.")
