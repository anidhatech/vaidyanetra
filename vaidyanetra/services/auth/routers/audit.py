"""
Audit log endpoints — query logs and verify chain integrity.

Both endpoints require ``AUDIT_READ`` permission (admin + auditor only).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.auth import require_permission, Permission
from vaidyanetra.common.audit import verify_chain
from vaidyanetra.common.db import get_db
from vaidyanetra.common.db.models import AuditLog, User
from vaidyanetra.common.schemas import PaginatedResponse
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.auth.schemas import (
    AuditLogResponse,
    ChainVerificationResponse,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/audit", tags=["audit"])


# ── GET /audit/logs ─────────────────────────────────────────────────


@router.get(
    "/logs",
    response_model=PaginatedResponse[AuditLogResponse],
    summary="Query audit log entries",
    responses={
        403: {"description": "Insufficient privileges"},
    },
)
async def list_audit_logs(
    _user: User = Depends(require_permission(Permission.AUDIT_READ)),
    db: AsyncSession = Depends(get_db),
    action: Optional[str] = Query(None, description="Filter by action verb."),
    entity_type: Optional[str] = Query(None, description="Filter by entity type."),
    user_id: Optional[uuid.UUID] = Query(None, description="Filter by acting user UUID."),
    date_from: Optional[datetime] = Query(None, description="Start of date range (inclusive)."),
    date_to: Optional[datetime] = Query(None, description="End of date range (inclusive)."),
    page: int = Query(1, ge=1, description="Page number (1-based)."),
    page_size: int = Query(20, ge=1, le=100, description="Items per page (max 100)."),
) -> PaginatedResponse[AuditLogResponse]:
    """
    Return paginated, filterable audit log entries.

    Results are ordered by timestamp descending (most recent first).
    Restricted to users with ``AUDIT_READ`` permission.
    """
    # Build base query with filters
    conditions = []
    if action:
        conditions.append(AuditLog.action == action)
    if entity_type:
        conditions.append(AuditLog.entity_type == entity_type)
    if user_id:
        conditions.append(AuditLog.user_id == user_id)
    if date_from:
        conditions.append(AuditLog.timestamp >= date_from)
    if date_to:
        conditions.append(AuditLog.timestamp <= date_to)

    # Count total matching entries
    count_stmt = select(func.count(AuditLog.id))
    if conditions:
        count_stmt = count_stmt.where(*conditions)
    total = (await db.execute(count_stmt)).scalar_one()

    # Fetch page
    offset = (page - 1) * page_size
    query = (
        select(AuditLog)
        .order_by(AuditLog.timestamp.desc(), AuditLog.created_at.desc())
    )
    if conditions:
        query = query.where(*conditions)
    query = query.offset(offset).limit(page_size)

    result = await db.execute(query)
    entries = result.scalars().all()

    total_pages = (total + page_size - 1) // page_size if total > 0 else 0

    logger.info(
        "audit_logs_queried",
        total=total,
        page=page,
        page_size=page_size,
        filters={
            k: str(v) for k, v in {
                "action": action,
                "entity_type": entity_type,
                "user_id": user_id,
                "date_from": date_from,
                "date_to": date_to,
            }.items() if v is not None
        },
    )

    return PaginatedResponse[AuditLogResponse](
        items=[AuditLogResponse.model_validate(e) for e in entries],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


# ── GET /audit/verify ───────────────────────────────────────────────


@router.get(
    "/verify",
    response_model=ChainVerificationResponse,
    summary="Verify audit log hash chain integrity",
    responses={
        403: {"description": "Insufficient privileges"},
    },
)
async def verify_audit_chain(
    _user: User = Depends(require_permission(Permission.AUDIT_READ)),
    db: AsyncSession = Depends(get_db),
    limit: int = Query(10_000, ge=1, le=100_000, description="Max entries to verify."),
) -> ChainVerificationResponse:
    """
    Walk the audit log hash chain and verify every link.

    Returns whether the chain is intact, how many entries were
    checked, and the first error found (if any).
    """
    is_valid, entries_checked, error_detail = await verify_chain(db, limit=limit)

    logger.info(
        "audit_chain_verified",
        is_valid=is_valid,
        entries_checked=entries_checked,
        error_detail=error_detail,
    )

    return ChainVerificationResponse(
        is_valid=is_valid,
        entries_checked=entries_checked,
        error_detail=error_detail,
    )
