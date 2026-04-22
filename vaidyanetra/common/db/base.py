"""
SQLAlchemy 2.0 declarative base with common column mixins.

Every ORM model in VaidyaNetra inherits from :class:`Base`, which
provides ``id``, ``created_at``, and ``updated_at`` columns
automatically.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
)


class Base(DeclarativeBase):
    """
    Abstract declarative base for all VaidyaNetra ORM models.

    Provides the following columns on every table:

    * **id** -- UUID v4 primary key, generated server-side.
    * **created_at** -- Timestamp set automatically on INSERT.
    * **updated_at** -- Timestamp set automatically on INSERT and UPDATE.

    Subclasses must define ``__tablename__`` and any additional columns.
    """

    __abstract__ = True

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=func.gen_random_uuid(),
        nullable=False,
        comment="Primary key (UUID v4).",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=func.now(),
        server_default=func.now(),
        nullable=False,
        comment="Row creation timestamp.",
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=func.now(),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
        comment="Row last-update timestamp.",
    )

    def __repr__(self) -> str:
        """Return a developer-friendly string representation."""
        return f"<{self.__class__.__name__}(id={self.id!r})>"
