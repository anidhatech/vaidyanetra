"""
Hashing utilities for VaidyaNetra.

Provides:
* **File hashing** -- SHA-256 digests for content deduplication.
* **Password hashing** -- bcrypt via ``passlib`` for secure credential
  storage and verification.
"""

from __future__ import annotations

import hashlib
from typing import BinaryIO

from passlib.context import CryptContext

# ── Password hashing (bcrypt) ───────────────────────────────────────

_pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
    bcrypt__rounds=12,
)


def hash_password(plain_password: str) -> str:
    """
    Hash a plaintext password using bcrypt.

    Args:
        plain_password: The user-supplied plaintext password.

    Returns:
        A bcrypt hash string suitable for database storage.
    """
    return _pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a plaintext password against a stored bcrypt hash.

    Args:
        plain_password: The user-supplied plaintext password.
        hashed_password: The stored bcrypt hash to compare against.

    Returns:
        ``True`` if the password matches, ``False`` otherwise.
    """
    return _pwd_context.verify(plain_password, hashed_password)


def password_needs_rehash(hashed_password: str) -> bool:
    """
    Check whether a stored hash uses a deprecated scheme or cost factor.

    When this returns ``True``, the application should re-hash the
    password after a successful login and update the stored value.

    Args:
        hashed_password: The stored bcrypt hash.

    Returns:
        ``True`` if the hash should be regenerated.
    """
    return _pwd_context.needs_update(hashed_password)


# ── File hashing (SHA-256) ───────────────────────────────────────────

_CHUNK_SIZE = 8192  # 8 KiB read chunks


def hash_file(file: BinaryIO) -> str:
    """
    Compute the SHA-256 hex digest of a file-like object.

    The file position is reset to the beginning after hashing so
    that the same handle can be reused for uploading.

    Args:
        file: A readable binary stream (e.g. ``SpooledTemporaryFile``,
              ``BytesIO``, or an open file handle).

    Returns:
        A lowercase hexadecimal SHA-256 digest string (64 characters).
    """
    sha256 = hashlib.sha256()
    file.seek(0)
    while True:
        chunk = file.read(_CHUNK_SIZE)
        if not chunk:
            break
        sha256.update(chunk)
    file.seek(0)
    return sha256.hexdigest()


def hash_bytes(data: bytes) -> str:
    """
    Compute the SHA-256 hex digest of raw bytes.

    Args:
        data: Arbitrary byte content.

    Returns:
        A lowercase hexadecimal SHA-256 digest string (64 characters).
    """
    return hashlib.sha256(data).hexdigest()


def hash_string(text: str, encoding: str = "utf-8") -> str:
    """
    Compute the SHA-256 hex digest of a string.

    Args:
        text: The string to hash.
        encoding: Character encoding to use. Defaults to UTF-8.

    Returns:
        A lowercase hexadecimal SHA-256 digest string (64 characters).
    """
    return hashlib.sha256(text.encode(encoding)).hexdigest()
