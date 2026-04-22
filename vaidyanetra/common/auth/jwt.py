"""
JWT token creation and verification for VaidyaNetra.

Uses ``python-jose`` with the cryptography backend to sign and verify
JWTs.  Tokens carry standard claims plus custom ``role`` and ``sub``
(user-id) claims for role-based access control.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from jose import JWTError, jwt

from vaidyanetra.common.config import get_settings
from vaidyanetra.common.schemas import UserRole


class TokenError(Exception):
    """Raised when token creation or verification fails."""


# ── Data structures ──────────────────────────────────────────────────


class TokenPayload:
    """
    Decoded JWT payload with typed attributes.

    Attributes:
        sub: Subject (user UUID as string).
        role: User role extracted from the token.
        exp: Expiration datetime.
        iat: Issued-at datetime.
        jti: Unique token identifier.
        token_type: ``"access"`` or ``"refresh"``.
    """

    __slots__ = (
        "sub", "role", "exp", "iat", "jti", "token_type",
        "mfa_verified", "sso_provider",
    )

    def __init__(
        self,
        sub: str,
        role: str,
        exp: datetime,
        iat: datetime,
        jti: str,
        token_type: str,
        mfa_verified: bool = False,
        sso_provider: Optional[str] = None,
    ) -> None:
        self.sub = sub
        self.role = role
        self.exp = exp
        self.iat = iat
        self.jti = jti
        self.token_type = token_type
        self.mfa_verified = mfa_verified
        self.sso_provider = sso_provider

    @property
    def user_id(self) -> uuid.UUID:
        """Return the subject claim as a :class:`uuid.UUID`."""
        return uuid.UUID(self.sub)

    @property
    def user_role(self) -> UserRole:
        """Return the role claim as a :class:`UserRole` enum member."""
        return UserRole(self.role)


# ── Token creation ───────────────────────────────────────────────────


def create_access_token(
    user_id: uuid.UUID | str,
    role: UserRole | str,
    extra_claims: Optional[dict[str, Any]] = None,
    *,
    mfa_verified: bool = False,
    sso_provider: Optional[str] = None,
) -> str:
    """
    Create a signed JWT access token.

    Args:
        user_id: The user's UUID (set as the ``sub`` claim).
        role: The user's role (embedded as a custom ``role`` claim).
        extra_claims: Additional claims merged into the payload.
        mfa_verified: Whether MFA has been completed for this session.
        sso_provider: SSO provider name if authenticated via SSO.

    Returns:
        An encoded JWT string.
    """
    settings = get_settings()
    now = datetime.now(tz=timezone.utc)
    expire = now + timedelta(minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES)

    payload: dict[str, Any] = {
        "sub": str(user_id),
        "role": role.value if isinstance(role, UserRole) else role,
        "exp": expire,
        "iat": now,
        "jti": str(uuid.uuid4()),
        "type": "access",
        "mfa": mfa_verified,
    }
    if sso_provider:
        payload["sso_provider"] = sso_provider
    if extra_claims:
        payload.update(extra_claims)

    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def create_mfa_pending_token(
    user_id: uuid.UUID | str,
    role: UserRole | str,
) -> str:
    """
    Create a short-lived token for the MFA challenge step.

    This token is issued after password verification but before MFA
    verification.  It cannot be used as a regular access token (type
    is ``"mfa_pending"``).  Valid for 5 minutes.
    """
    settings = get_settings()
    now = datetime.now(tz=timezone.utc)
    expire = now + timedelta(minutes=5)

    payload: dict[str, Any] = {
        "sub": str(user_id),
        "role": role.value if isinstance(role, UserRole) else role,
        "exp": expire,
        "iat": now,
        "jti": str(uuid.uuid4()),
        "type": "mfa_pending",
        "mfa": False,
    }

    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def create_refresh_token(
    user_id: uuid.UUID | str,
    role: UserRole | str,
) -> str:
    """
    Create a signed JWT refresh token.

    Refresh tokens have a longer expiry and carry minimal claims.

    Args:
        user_id: The user's UUID.
        role: The user's role.

    Returns:
        An encoded JWT string.
    """
    settings = get_settings()
    now = datetime.now(tz=timezone.utc)
    expire = now + timedelta(days=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS)

    payload: dict[str, Any] = {
        "sub": str(user_id),
        "role": role.value if isinstance(role, UserRole) else role,
        "exp": expire,
        "iat": now,
        "jti": str(uuid.uuid4()),
        "type": "refresh",
    }

    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


# ── Token verification ───────────────────────────────────────────────


def verify_token(token: str, expected_type: str = "access") -> TokenPayload:
    """
    Decode and verify a JWT token.

    Args:
        token: The raw JWT string.
        expected_type: Expected token type (``"access"`` or ``"refresh"``).

    Returns:
        A :class:`TokenPayload` with the decoded claims.

    Raises:
        TokenError: If the token is invalid, expired, or has an
            unexpected type.
    """
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET,
            algorithms=[settings.JWT_ALGORITHM],
        )
    except JWTError as exc:
        raise TokenError(f"Invalid token: {exc}") from exc

    token_type = payload.get("type")
    if token_type != expected_type:
        raise TokenError(
            f"Expected token type '{expected_type}', got '{token_type}'."
        )

    sub = payload.get("sub")
    if not sub:
        raise TokenError("Token missing 'sub' claim.")

    role = payload.get("role")
    if not role:
        raise TokenError("Token missing 'role' claim.")

    try:
        UserRole(role)
    except ValueError as exc:
        raise TokenError(f"Invalid role in token: {role}") from exc

    return TokenPayload(
        sub=sub,
        role=role,
        exp=datetime.fromtimestamp(payload["exp"], tz=timezone.utc),
        iat=datetime.fromtimestamp(payload["iat"], tz=timezone.utc),
        jti=payload.get("jti", ""),
        token_type=token_type,
        mfa_verified=payload.get("mfa", False),
        sso_provider=payload.get("sso_provider"),
    )
