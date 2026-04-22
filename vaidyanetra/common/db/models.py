"""
Shared ORM models for the VaidyaNetra platform.

All models inherit from :class:`~vaidyanetra.common.db.base.Base`
which provides ``id``, ``created_at``, and ``updated_at`` columns.
Models use SQLAlchemy 2.0 ``Mapped`` / ``mapped_column`` style.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Index,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from vaidyanetra.common.db.base import Base
from vaidyanetra.common.schemas import DocumentStatus, UserRole


# -- User --


class User(Base):
    """
    Platform user account.

    Attributes:
        email: Unique email address (used as login identifier).
        full_name: Display name.
        hashed_password: bcrypt-hashed password.
        role: Access-control role.
        is_active: Soft-delete / deactivation flag.
    """

    __tablename__ = "users"

    email: Mapped[str] = mapped_column(
        String(320),
        unique=True,
        nullable=False,
        index=True,
        comment="User email address (login identifier).",
    )
    full_name: Mapped[str] = mapped_column(
        String(256),
        nullable=False,
        comment="Full display name.",
    )
    hashed_password: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        comment="bcrypt password hash.",
    )
    role: Mapped[UserRole] = mapped_column(
        SAEnum(UserRole, name="user_role", create_constraint=True, native_enum=False),
        nullable=False,
        default=UserRole.AUDITOR,
        server_default=UserRole.AUDITOR.value,
        comment="RBAC role.",
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default="true",
        comment="Whether the account is active.",
    )

    # ── MFA fields ───────────────────────────────────────────────────
    mfa_enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="false",
        comment="Whether TOTP MFA is enabled for this account.",
    )
    mfa_secret: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        default=None,
        comment="TOTP secret (base32-encoded, encrypted at rest).",
    )
    mfa_backup_codes: Mapped[Optional[list]] = mapped_column(
        JSONB,
        nullable=True,
        default=None,
        comment="Hashed single-use backup codes for MFA recovery.",
    )

    # ── SSO / OAuth2 fields ──────────────────────────────────────────
    sso_provider: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        default=None,
        comment="SSO identity provider name (e.g. 'azure_ad', 'google').",
    )
    sso_subject_id: Mapped[Optional[str]] = mapped_column(
        String(512),
        nullable=True,
        default=None,
        comment="External subject identifier from the SSO provider.",
    )

    # Relationships
    audit_logs: Mapped[list[AuditLog]] = relationship(
        "AuditLog",
        back_populates="user",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id!r}, email={self.email!r}, role={self.role!r})>"


# -- Document --


class Document(Base):
    """
    Uploaded document metadata record.

    Attributes:
        filename: Original filename as uploaded by the user.
        content_hash: SHA-256 hex digest of file contents for dedup.
        status: Current processing pipeline status.
        storage_path: Object-storage key (MinIO path).
        file_size: File size in bytes.
        mime_type: MIME type of the uploaded file.
        uploaded_by: UUID of the user who uploaded the document.
    """

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_status", "status"),
        Index("ix_documents_content_hash", "content_hash"),
        Index("ix_documents_uploaded_by", "uploaded_by"),
    )

    filename: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        comment="Original upload filename.",
    )
    content_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        comment="SHA-256 hex digest of file contents.",
    )
    status: Mapped[DocumentStatus] = mapped_column(
        SAEnum(
            DocumentStatus,
            name="document_status",
            create_constraint=True,
            native_enum=False,
        ),
        nullable=False,
        default=DocumentStatus.PENDING,
        server_default=DocumentStatus.PENDING.value,
        comment="Pipeline processing status.",
    )
    storage_path: Mapped[str] = mapped_column(
        String(1024),
        nullable=False,
        comment="Object-storage key (MinIO path).",
    )
    file_size: Mapped[Optional[int]] = mapped_column(
        nullable=True,
        comment="File size in bytes.",
    )
    mime_type: Mapped[Optional[str]] = mapped_column(
        String(256),
        nullable=True,
        comment="MIME type of the uploaded file.",
    )
    uploaded_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        comment="FK to the uploading user.",
    )

    def __repr__(self) -> str:
        return (
            f"<Document(id={self.id!r}, filename={self.filename!r}, "
            f"status={self.status!r})>"
        )


# -- AuditLog --


class AuditLog(Base):
    """
    Immutable, hash-chained audit trail entry.

    Records every significant action performed on the platform for
    regulatory compliance.  Each entry is cryptographically linked
    to the previous one via a SHA-256 hash chain, making any
    retroactive tampering detectable.

    Attributes:
        action: Short verb describing what happened.
        entity_type: Type of entity affected (e.g. ``"document"``).
        entity_id: UUID of the affected entity.
        user_id: UUID of the acting user (nullable for system actions).
        ip_address: Client IP address that triggered the action.
        details: Arbitrary JSON payload with additional context.
        timestamp: When the action occurred.
        entry_hash: SHA-256 hex digest of this entry's canonical content.
        previous_hash: SHA-256 hex digest of the preceding entry
            (``"genesis"`` for the very first row in the chain).
    """

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_entity", "entity_type", "entity_id"),
        Index("ix_audit_logs_user_id", "user_id"),
        Index("ix_audit_logs_timestamp", "timestamp"),
        Index("ix_audit_logs_action", "action"),
    )

    action: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        comment="Action verb (upload, approve, edit, delete, ...).",
    )
    entity_type: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        comment="Affected entity type.",
    )
    entity_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
        comment="UUID of the affected entity (resource ID).",
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        comment="Acting user FK (null for system actions).",
    )
    ip_address: Mapped[Optional[str]] = mapped_column(
        String(45),
        nullable=True,
        comment="Client IP address (IPv4 or IPv6).",
    )
    details: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=True,
        default=None,
        comment="Arbitrary JSON context.",
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
        server_default=func.now(),
        comment="When the action occurred.",
    )

    # ── Hash chain for tamper detection ───────────────────────────────
    entry_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        comment="SHA-256 hex digest of this entry's canonical fields.",
    )
    previous_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="genesis",
        comment="SHA-256 hash of the preceding entry ('genesis' for first row).",
    )

    # Relationships
    user: Mapped[Optional[User]] = relationship(
        "User",
        back_populates="audit_logs",
        lazy="joined",
    )

    def __repr__(self) -> str:
        return (
            f"<AuditLog(id={self.id!r}, action={self.action!r}, "
            f"entity_type={self.entity_type!r})>"
        )
