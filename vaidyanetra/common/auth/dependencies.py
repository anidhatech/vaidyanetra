"""
FastAPI security dependencies for VaidyaNetra.

Provides reusable dependencies for extracting the current user from
a JWT bearer token and enforcing role-based access control.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

import structlog
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.auth.jwt import TokenError, TokenPayload, verify_token
from vaidyanetra.common.db.models import User
from vaidyanetra.common.db.session import get_db
from vaidyanetra.common.schemas import UserRole
from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)

# Bearer token extractor (auto-generates 403 when header is missing)
_bearer_scheme = HTTPBearer(
    auto_error=False,
    description="JWT access token obtained from POST /auth/login",
)


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """
    FastAPI dependency that extracts and validates the current user.

    Decodes the JWT from the ``Authorization: Bearer <token>`` header,
    looks up the corresponding :class:`User` row, and verifies that the
    account is active.

    On success, binds ``user_id`` and ``user_role`` to the structlog
    context so that all downstream log entries carry the identity.

    Args:
        credentials: Injected by ``HTTPBearer``.
        db: Injected async database session.

    Returns:
        The authenticated :class:`User` ORM instance.

    Raises:
        HTTPException: 401 if the token is missing, invalid, expired,
            or the user is not found / inactive.
    """
    # ── Missing token ────────────────────────────────────────────────
    if credentials is None:
        logger.debug("auth_missing_token")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide a Bearer token in the Authorization header.",
            headers={"WWW-Authenticate": 'Bearer realm="vaidyanetra"'},
        )

    # ── Decode and verify JWT ────────────────────────────────────────
    try:
        payload: TokenPayload = verify_token(
            credentials.credentials, expected_type="access"
        )
    except TokenError as exc:
        logger.info("auth_token_invalid", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        ) from exc

    # ── Look up user in database ─────────────────────────────────────
    result = await db.execute(select(User).where(User.id == payload.user_id))
    user = result.scalar_one_or_none()

    if user is None:
        logger.warning("auth_user_not_found", user_id=str(payload.user_id))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found. The account may have been deleted.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )

    if not user.is_active:
        logger.warning("auth_user_inactive", user_id=str(user.id), email=user.email)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is deactivated. Contact an administrator.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )

    # ── Bind identity to structlog context ───────────────────────────
    structlog.contextvars.bind_contextvars(
        user_id=str(user.id),
        user_role=user.role.value,
        user_email=user.email,
    )

    # ── Attach MFA + request metadata for PBAC evaluation ───────────
    # These transient attributes are read by the PBAC policy engine
    # in require_permission(). They are NOT persisted.
    user._mfa_verified = getattr(payload, "mfa_verified", False)  # type: ignore[attr-defined]
    user._request_ip = request.client.host if request.client else None  # type: ignore[attr-defined]
    user._sso_provider = getattr(payload, "sso_provider", None)  # type: ignore[attr-defined]

    return user


def require_role(
    *allowed_roles: UserRole,
) -> Callable[..., Coroutine[Any, Any, User]]:
    """
    Factory that returns a FastAPI dependency enforcing role-based access.

    Usage::

        @router.delete(
            "/documents/{doc_id}",
            dependencies=[Depends(require_role(UserRole.ADMIN))],
        )
        async def delete_document(doc_id: UUID) -> None:
            ...

    Multiple roles can be passed to allow any of them::

        require_role(UserRole.ADMIN, UserRole.REGULATORY_OFFICER)

    Args:
        *allowed_roles: One or more :class:`UserRole` values that are
            permitted to access the endpoint.

    Returns:
        An async FastAPI dependency function.
    """

    async def _role_checker(
        current_user: User = Depends(get_current_user),
    ) -> User:
        """Verify the authenticated user has one of the allowed roles."""
        if current_user.role not in allowed_roles:
            role_names = ", ".join(r.value for r in allowed_roles)
            logger.warning(
                "auth_insufficient_role",
                user_id=str(current_user.id),
                user_role=current_user.role.value,
                required_roles=role_names,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Access denied. Your role ({current_user.role.value}) "
                    f"does not have the required privileges. "
                    f"Required role(s): {role_names}."
                ),
            )
        return current_user

    return _role_checker
