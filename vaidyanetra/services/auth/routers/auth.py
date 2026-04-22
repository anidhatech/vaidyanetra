"""
Authentication endpoints — login, refresh, me, and user registration.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.auth import (
    TokenError,
    get_current_user,
    require_permission,
    Permission,
)
from vaidyanetra.common.auth.jwt import create_mfa_pending_token
from vaidyanetra.common.audit import record_audit
from vaidyanetra.common.db import get_db
from vaidyanetra.common.db.models import User
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient, get_redis
from vaidyanetra.services.auth.config import AuthSettings, get_auth_settings
from vaidyanetra.services.auth.schemas import (
    LoginRequest,
    RefreshRequest,
    RegisterUserRequest,
    TokenResponse,
    UserResponse,
)
from vaidyanetra.services.auth.services.auth_service import (
    RateLimitExceeded,
    UserAlreadyExists,
    authenticate_user,
    check_rate_limit,
    clear_rate_limit,
    issue_tokens,
    refresh_tokens,
    register_user,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


# ── Dependency helpers ───────────────────────────────────────────────


async def _get_redis_dep() -> RedisClient:
    return await get_redis()


def _get_settings_dep() -> AuthSettings:
    return get_auth_settings()


# ── POST /auth/login ─────────────────────────────────────────────────


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Authenticate and obtain JWT tokens",
    responses={
        401: {"description": "Invalid credentials"},
        429: {"description": "Too many login attempts"},
    },
)
async def login(
    request: Request,
    body: LoginRequest,
    db: AsyncSession = Depends(get_db),
    redis: RedisClient = Depends(_get_redis_dep),
    settings: AuthSettings = Depends(_get_settings_dep),
) -> TokenResponse:
    """
    Authenticate a user with email and password.

    On success, returns an access token and refresh token pair.
    Rate-limited to prevent brute-force attacks.
    """
    # Rate limiting
    try:
        await check_rate_limit(redis, body.email, settings)
    except RateLimitExceeded as exc:
        logger.warning("login_rate_limited", email=body.email, retry_after=exc.retry_after)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many login attempts. Try again in {exc.retry_after} seconds.",
            headers={"Retry-After": str(exc.retry_after)},
        )

    # Authenticate
    user = await authenticate_user(db, body.email, body.password)
    if user is None:
        logger.info("login_failed", email=body.email)
        await record_audit(
            db,
            action="login_failed",
            entity_type="auth",
            ip_address=request.client.host if request.client else None,
            details={"email": body.email, "reason": "invalid_credentials"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": 'Bearer realm="vaidyanetra"'},
        )

    # Clear rate limit on success
    await clear_rate_limit(redis, body.email)

    # MFA check — if enabled, issue a short-lived MFA-pending token
    if user.mfa_enabled:
        mfa_token = create_mfa_pending_token(
            user_id=str(user.id),
            role=user.role.value,
        )
        await record_audit(
            db,
            action="login_mfa_pending",
            entity_type="auth",
            user_id=user.id,
            ip_address=request.client.host if request.client else None,
            details={"email": user.email},
        )
        logger.info("login_mfa_required", user_id=str(user.id))
        return TokenResponse(
            access_token=mfa_token,
            refresh_token="",
            token_type="bearer",
            expires_in=300,
            mfa_required=True,
        )

    # Audit trail
    await record_audit(
        db,
        action="login",
        entity_type="auth",
        user_id=user.id,
        ip_address=request.client.host if request.client else None,
        details={"email": user.email, "role": user.role.value},
    )

    logger.info("login_success", user_id=str(user.id), role=user.role.value)
    tokens = issue_tokens(user, settings)
    return TokenResponse(**tokens)


# ── POST /auth/refresh ───────────────────────────────────────────────


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Refresh JWT tokens",
    responses={
        401: {"description": "Invalid or expired refresh token"},
    },
)
async def refresh(
    body: RefreshRequest,
    db: AsyncSession = Depends(get_db),
    settings: AuthSettings = Depends(_get_settings_dep),
) -> TokenResponse:
    """
    Exchange a valid refresh token for a new access + refresh token pair.
    """
    try:
        tokens = await refresh_tokens(db, body.refresh_token, settings)
        return TokenResponse(**tokens)
    except TokenError as exc:
        logger.info("token_refresh_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Token refresh failed: {exc}",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )


# ── GET /auth/me ─────────────────────────────────────────────────────


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get current user profile",
    responses={
        401: {"description": "Not authenticated"},
    },
)
async def me(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    """Return the profile of the currently authenticated user."""
    return UserResponse.model_validate(current_user)


# ── POST /auth/register ─────────────────────────────────────────────


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user (admin only)",
    responses={
        403: {"description": "Insufficient privileges"},
        409: {"description": "Email already registered"},
    },
)
async def register(
    request: Request,
    body: RegisterUserRequest,
    current_user: User = Depends(require_permission(Permission.USERS_MANAGE)),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """
    Create a new user account. Restricted to administrators.
    """
    try:
        user = await register_user(
            db=db,
            email=body.email,
            full_name=body.full_name,
            password=body.password,
            role=body.role.value,
        )

        # Audit trail
        await record_audit(
            db,
            action="user_registered",
            entity_type="user",
            entity_id=user.id,
            user_id=current_user.id,
            ip_address=request.client.host if request.client else None,
            details={
                "email": user.email,
                "role": body.role.value,
                "registered_by": current_user.email,
            },
        )

        return UserResponse.model_validate(user)
    except UserAlreadyExists:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"User with email {body.email} already exists.",
        )
