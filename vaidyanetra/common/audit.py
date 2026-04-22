"""Hash-chained audit log.

Each row's ``entry_hash`` = SHA-256 of a canonical string that includes
the previous row's hash. That makes tampering detectable: mutate any
column and ``verify_chain`` will flag the break.

Canonical string layout (order matters — changing it invalidates every
existing chain):

    {previous_hash}|{iso_ts}|{action}|{entity_type}|{entity_id}|{user_id}|{ip}|{details_json}

The first row chains off the literal string "genesis".
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.db.models import AuditLog
from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)

GENESIS_HASH = "genesis"


def _canonical_string(
    previous_hash: str,
    timestamp: datetime,
    action: str,
    entity_type: str,
    entity_id: uuid.UUID | None,
    user_id: uuid.UUID | None,
    ip_address: str | None,
    details: dict[str, Any] | None,
) -> str:
    # Stable JSON serialisation so the same details dict always hashes the same.
    details_blob = json.dumps(details, sort_keys=True, default=str) if details else ""
    return "|".join([
        previous_hash,
        timestamp.isoformat(),
        action,
        entity_type,
        str(entity_id) if entity_id else "",
        str(user_id) if user_id else "",
        ip_address or "",
        details_blob,
    ])


def compute_entry_hash(
    previous_hash: str,
    timestamp: datetime,
    action: str,
    entity_type: str,
    entity_id: uuid.UUID | None = None,
    user_id: uuid.UUID | None = None,
    ip_address: str | None = None,
    details: dict[str, Any] | None = None,
) -> str:
    """SHA-256 hex digest for a new or existing audit entry."""
    canonical = _canonical_string(
        previous_hash, timestamp, action, entity_type,
        entity_id, user_id, ip_address, details,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def recompute_hash(entry: AuditLog) -> str:
    """Recompute the hash for an existing row (used during verification)."""
    return compute_entry_hash(
        previous_hash=entry.previous_hash,
        timestamp=entry.timestamp,
        action=entry.action,
        entity_type=entry.entity_type,
        entity_id=entry.entity_id,
        user_id=entry.user_id,
        ip_address=entry.ip_address,
        details=entry.details,
    )


async def _get_previous_hash(db: AsyncSession) -> str:
    """Fetch the most recent entry's hash, or GENESIS_HASH if the log is empty."""
    row = (
        await db.execute(
            select(AuditLog.entry_hash)
            .order_by(AuditLog.timestamp.desc(), AuditLog.created_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    return row if row is not None else GENESIS_HASH


async def record_audit(
    db: AsyncSession,
    *,
    action: str,
    entity_type: str,
    entity_id: Optional[uuid.UUID] = None,
    user_id: Optional[uuid.UUID] = None,
    ip_address: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
) -> AuditLog:
    """Append an immutable entry to the audit log.

    The row is added to the session but NOT committed — the surrounding
    request handler (or ``get_db`` dependency) is responsible for that.
    This keeps audit writes atomic with whatever business action they
    describe.
    """
    now = datetime.now(tz=timezone.utc)
    previous_hash = await _get_previous_hash(db)

    entry_hash = compute_entry_hash(
        previous_hash=previous_hash,
        timestamp=now,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        user_id=user_id,
        ip_address=ip_address,
        details=details,
    )

    entry = AuditLog(
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        user_id=user_id,
        ip_address=ip_address,
        details=details,
        timestamp=now,
        entry_hash=entry_hash,
        previous_hash=previous_hash,
    )
    db.add(entry)

    logger.info(
        "audit_recorded",
        action=action,
        entity_type=entity_type,
        entity_id=str(entity_id) if entity_id else None,
        user_id=str(user_id) if user_id else None,
        ip_address=ip_address,
        entry_hash=entry_hash[:16],  # short prefix only — full hash stays in DB
    )

    return entry


async def verify_chain(
    db: AsyncSession,
    *,
    limit: int = 10_000,
) -> tuple[bool, int, str | None]:
    """Walk the chain and confirm every link.

    Returns ``(is_valid, entries_checked, error_detail)``. ``error_detail``
    is ``None`` when the chain is intact.
    """
    entries = (
        await db.execute(
            select(AuditLog)
            .order_by(AuditLog.timestamp.asc(), AuditLog.created_at.asc())
            .limit(limit)
        )
    ).scalars().all()

    if not entries:
        return True, 0, None

    if entries[0].previous_hash != GENESIS_HASH:
        return False, 0, f"First entry {entries[0].id} does not chain from genesis."

    expected_prev = GENESIS_HASH
    for i, entry in enumerate(entries):
        if entry.previous_hash != expected_prev:
            return (
                False,
                i,
                f"Entry {entry.id} (position {i}): previous_hash mismatch — "
                f"expected {expected_prev[:16]}..., got {entry.previous_hash[:16]}...",
            )

        recomputed = recompute_hash(entry)
        if entry.entry_hash != recomputed:
            return (
                False,
                i,
                f"Entry {entry.id} (position {i}): entry_hash mismatch — "
                f"content appears tampered. Expected {recomputed[:16]}..., "
                f"got {entry.entry_hash[:16]}...",
            )

        expected_prev = entry.entry_hash

    return True, len(entries), None
