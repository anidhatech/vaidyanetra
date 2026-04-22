"""
TOTP-based Multi-Factor Authentication service.

Handles MFA enrollment, verification, and backup-code management.
Uses the ``pyotp`` library for TOTP generation and verification.

Enrollment flow:
    1. ``POST /auth/mfa/enroll`` → generates secret + provisioning URI
    2. User scans QR code in authenticator app
    3. ``POST /auth/mfa/enroll/confirm`` with a TOTP code → enables MFA

Login flow with MFA:
    1. ``POST /auth/login`` → returns ``mfa_required: true`` + temporary token
    2. ``POST /auth/mfa/verify`` with TOTP code + temp token → returns full JWT pair

Backup codes:
    - Generated during enrollment (10 single-use codes)
    - Each code is bcrypt-hashed before storage
    - Used via ``POST /auth/mfa/verify`` when authenticator is unavailable
"""

from __future__ import annotations

import secrets
from typing import Optional

import pyotp
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.db.models import User
from vaidyanetra.common.utils.hashing import hash_password, verify_password
from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)

# Number of backup codes generated during MFA enrollment
BACKUP_CODE_COUNT = 10
BACKUP_CODE_LENGTH = 8


class MFAError(Exception):
    """Raised when MFA operations fail."""
    pass


class MFAAlreadyEnabled(MFAError):
    """Raised when MFA enrollment is attempted on an account with MFA already active."""
    pass


class MFANotEnabled(MFAError):
    """Raised when MFA operations are attempted on an account without MFA."""
    pass


class InvalidMFACode(MFAError):
    """Raised when the provided TOTP or backup code is invalid."""
    pass


# ── Secret generation ───────────────────────────────────────────────


def generate_totp_secret() -> str:
    """Generate a random base32-encoded TOTP secret."""
    return pyotp.random_base32()


def get_provisioning_uri(
    secret: str,
    email: str,
    issuer: str = "VaidyaNetra",
) -> str:
    """
    Build an ``otpauth://`` URI for QR code scanning.

    Compatible with Google Authenticator, Authy, Microsoft
    Authenticator, and other TOTP apps.
    """
    totp = pyotp.TOTP(secret)
    return totp.provisioning_uri(name=email, issuer_name=issuer)


def verify_totp(secret: str, code: str) -> bool:
    """
    Verify a TOTP code against the secret.

    Allows a 1-step window in each direction to account for
    clock skew.
    """
    totp = pyotp.TOTP(secret)
    return totp.verify(code, valid_window=1)


# ── Backup codes ────────────────────────────────────────────────────


def generate_backup_codes() -> list[str]:
    """Generate a set of single-use plaintext backup codes."""
    return [
        secrets.token_hex(BACKUP_CODE_LENGTH // 2).upper()
        for _ in range(BACKUP_CODE_COUNT)
    ]


def hash_backup_codes(codes: list[str]) -> list[str]:
    """Hash each backup code for secure storage."""
    return [hash_password(code) for code in codes]


def verify_backup_code(code: str, hashed_codes: list[str]) -> int | None:
    """
    Check a backup code against the list of hashed codes.

    Returns the index of the matching code, or None if not found.
    """
    for i, hashed in enumerate(hashed_codes):
        if verify_password(code, hashed):
            return i
    return None


# ── Enrollment ──────────────────────────────────────────────────────


async def start_enrollment(
    db: AsyncSession,
    user: User,
) -> dict:
    """
    Begin MFA enrollment for a user.

    Generates a TOTP secret and provisioning URI but does NOT enable
    MFA yet — the user must confirm by providing a valid code.

    Returns:
        Dict with ``secret``, ``provisioning_uri``, and ``backup_codes``.

    Raises:
        MFAAlreadyEnabled: If MFA is already active on this account.
    """
    if user.mfa_enabled:
        raise MFAAlreadyEnabled("MFA is already enabled for this account.")

    secret = generate_totp_secret()
    uri = get_provisioning_uri(secret, user.email)
    backup_codes = generate_backup_codes()

    # Store secret and hashed backup codes (MFA not yet active)
    user.mfa_secret = secret
    user.mfa_backup_codes = hash_backup_codes(backup_codes)
    await db.commit()

    logger.info("mfa_enrollment_started", user_id=str(user.id))

    return {
        "secret": secret,
        "provisioning_uri": uri,
        "backup_codes": backup_codes,  # plaintext — shown once
    }


async def confirm_enrollment(
    db: AsyncSession,
    user: User,
    code: str,
) -> bool:
    """
    Confirm MFA enrollment by verifying a TOTP code.

    The user must provide a valid code from their authenticator app
    to prove they've successfully set up the app.

    Raises:
        MFANotEnabled: If enrollment hasn't been started.
        InvalidMFACode: If the code is wrong.
    """
    if not user.mfa_secret:
        raise MFANotEnabled("MFA enrollment has not been started.")

    if user.mfa_enabled:
        raise MFAAlreadyEnabled("MFA is already confirmed and active.")

    if not verify_totp(user.mfa_secret, code):
        raise InvalidMFACode("Invalid TOTP code. Please try again.")

    user.mfa_enabled = True
    await db.commit()

    logger.info("mfa_enrollment_confirmed", user_id=str(user.id))
    return True


async def disable_mfa(
    db: AsyncSession,
    user: User,
) -> None:
    """
    Disable MFA on a user account.

    Clears the TOTP secret and backup codes.
    """
    if not user.mfa_enabled:
        raise MFANotEnabled("MFA is not enabled for this account.")

    user.mfa_enabled = False
    user.mfa_secret = None
    user.mfa_backup_codes = None
    await db.commit()

    logger.info("mfa_disabled", user_id=str(user.id))


# ── Verification ────────────────────────────────────────────────────


async def verify_mfa_code(
    db: AsyncSession,
    user: User,
    code: str,
) -> bool:
    """
    Verify a TOTP or backup code during login.

    Tries TOTP first, then falls back to backup codes.  If a backup
    code is used, it is consumed (removed from the stored list).

    Raises:
        MFANotEnabled: If MFA is not active.
        InvalidMFACode: If neither TOTP nor backup code matches.
    """
    if not user.mfa_enabled or not user.mfa_secret:
        raise MFANotEnabled("MFA is not enabled for this account.")

    # Try TOTP first
    if verify_totp(user.mfa_secret, code):
        logger.info("mfa_verified_totp", user_id=str(user.id))
        return True

    # Try backup code
    if user.mfa_backup_codes:
        idx = verify_backup_code(code.upper(), user.mfa_backup_codes)
        if idx is not None:
            # Consume the backup code
            codes = list(user.mfa_backup_codes)
            codes.pop(idx)
            user.mfa_backup_codes = codes
            await db.commit()

            remaining = len(codes)
            logger.info(
                "mfa_verified_backup_code",
                user_id=str(user.id),
                remaining_codes=remaining,
            )
            return True

    raise InvalidMFACode("Invalid MFA code.")
