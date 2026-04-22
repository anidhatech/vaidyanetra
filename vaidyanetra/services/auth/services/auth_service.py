"""
Core authentication service logic.

Handles user authentication, registration, and Redis-backed rate limiting.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.auth import (
    TokenError,
    create_access_token,
    create_refresh_token,
    verify_token,
)
from vaidyanetra.common.db.models import User
from vaidyanetra.common.utils.hashing import hash_password, verify_password
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient
from vaidyanetra.services.auth.config import AuthSettings

logger = get_logger(__name__)


# ── Rate Limiting ────────────────────────────────────────────────────


class RateLimitExceeded(Exception):
    """Raised when a user exceeds the allowed login attempts."""

    def __init__(self, retry_after: int) -> None:
        self.retry_after = retry_after
        super().__init__(f"Rate limit exceeded. Retry after {retry_after}s.")


async def check_rate_limit(
    redis: RedisClient,
    email: str,
    settings: AuthSettings,
) -> None:
    """
    Check and increment the login attempt counter for the given email.

    Raises :class:`RateLimitExceeded` if the limit is reached.
    """
    key = f"auth:rate_limit:{email}"
    try:
        attempts = await redis.get(key)
        if attempts is not None and int(attempts) >= settings.AUTH_RATE_LIMIT_MAX_ATTEMPTS:
            ttl = await redis.ttl(key)
            raise RateLimitExceeded(retry_after=max(ttl, 0))

        pipe = redis.client.pipeline()
        pipe.incr(key)
        pipe.expire(key, settings.AUTH_RATE_LIMIT_LOCKOUT_SECONDS)
        await pipe.execute()
    except RateLimitExceeded:
        raise
    except Exception as exc:
        # If Redis is down, allow the request through (degraded mode)
        logger.warning("rate_limit_check_failed", error=str(exc))


async def clear_rate_limit(redis: RedisClient, email: str) -> None:
    """Clear the rate-limit counter on successful login."""
    try:
        await redis.delete(f"auth:rate_limit:{email}")
    except Exception as exc:
        logger.warning("rate_limit_clear_failed", error=str(exc))


# ── Authentication ───────────────────────────────────────────────────


async def authenticate_user(
    db: AsyncSession,
    email: str,
    password: str,
) -> Optional[User]:
    """
    Verify credentials and return the User if valid.

    Returns ``None`` if the user is not found, the password is wrong,
    or the account is inactive.
    """
    result = await db.execute(
        select(User).where(User.email == email)
    )
    user = result.scalars().first()

    if user is None:
        return None

    if not user.is_active:
        logger.info("login_attempt_inactive_account", email=email)
        return None

    if not verify_password(password, user.hashed_password):
        return None

    return user


def issue_tokens(
    user: User,
    settings: AuthSettings,
    *,
    mfa_verified: bool = False,
    sso_provider: str | None = None,
) -> dict:
    """
    Create an access + refresh token pair for the given user.

    Args:
        user: The authenticated user.
        settings: Auth service configuration.
        mfa_verified: Whether MFA has been completed.
        sso_provider: SSO provider name if authenticated via SSO.

    Returns a dict with access_token, refresh_token, expires_in,
    and mfa_required (always False when tokens are fully issued).
    """
    access_token = create_access_token(
        user_id=str(user.id),
        role=user.role.value,
        mfa_verified=mfa_verified,
        sso_provider=sso_provider,
    )
    refresh_token = create_refresh_token(
        user_id=str(user.id),
        role=user.role.value,
    )

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "mfa_required": False,
    }


async def refresh_tokens(
    db: AsyncSession,
    refresh_token_str: str,
    settings: AuthSettings,
) -> dict:
    """
    Validate a refresh token and issue a new token pair.

    Raises :class:`TokenError` if the token is invalid or the user
    is no longer active.
    """
    payload = verify_token(refresh_token_str, expected_type="refresh")

    result = await db.execute(
        select(User).where(User.id == payload.user_id)
    )
    user = result.scalars().first()

    if user is None or not user.is_active:
        raise TokenError("User not found or inactive.")

    return issue_tokens(user, settings)


# ── Registration ─────────────────────────────────────────────────────


class UserAlreadyExists(Exception):
    """Raised when attempting to register a duplicate email."""
    pass


async def register_user(
    db: AsyncSession,
    email: str,
    full_name: str,
    password: str,
    role: str,
) -> User:
    """
    Create a new user account.

    Args:
        db: Async database session.
        email: User email (must be unique).
        full_name: User's full name.
        password: Plain-text password (will be hashed).
        role: Role to assign.

    Returns:
        The newly created :class:`User`.

    Raises:
        UserAlreadyExists: If the email is already registered.
    """
    existing = await db.execute(
        select(User).where(User.email == email)
    )
    if existing.scalars().first() is not None:
        raise UserAlreadyExists(f"User with email {email} already exists.")

    user = User(
        email=email,
        full_name=full_name,
        hashed_password=hash_password(password),
        role=role,
        is_active=True,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    logger.info("user_registered", email=email, role=role)
    return user
