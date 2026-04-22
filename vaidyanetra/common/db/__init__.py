"""
Database package for VaidyaNetra.

Re-exports commonly used database components so that downstream
services can write concise imports::

    from vaidyanetra.common.db import Base, get_db, User, Document, AuditLog
"""

from vaidyanetra.common.db.base import Base
from vaidyanetra.common.db.models import AuditLog, Document, User
from vaidyanetra.common.db.session import dispose_engine, get_db, init_engine

__all__ = [
    "Base",
    "AuditLog",
    "Document",
    "User",
    "get_db",
    "init_engine",
    "dispose_engine",
]
