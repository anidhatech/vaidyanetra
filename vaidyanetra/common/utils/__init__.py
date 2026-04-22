"""
Utility package for VaidyaNetra.

Re-exports commonly used utilities for convenience::

    from vaidyanetra.common.utils import (
        get_logger,
        setup_logging,
        get_storage,
        get_redis,
        hash_password,
        verify_password,
        hash_file,
    )
"""

from vaidyanetra.common.utils.hashing import (
    hash_bytes,
    hash_file,
    hash_password,
    hash_string,
    password_needs_rehash,
    verify_password,
)
from vaidyanetra.common.utils.logging import get_logger, setup_logging
from vaidyanetra.common.utils.redis import RedisClient, close_redis, get_redis
from vaidyanetra.common.utils.storage import MinIOStorage, StorageError, get_storage

__all__ = [
    "get_logger",
    "setup_logging",
    "get_storage",
    "MinIOStorage",
    "StorageError",
    "get_redis",
    "close_redis",
    "RedisClient",
    "hash_password",
    "verify_password",
    "password_needs_rehash",
    "hash_file",
    "hash_bytes",
    "hash_string",
]
