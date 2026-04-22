"""
MFA management endpoints — enrollment, verification, and status.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.auth import get_current_user, verify_token, TokenError
from vaidyanetra.common.audit import record_audit
from vaidyanetra.common.db import get_db
from vaidyanetra.common.db.models import User
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.auth.config import AuthSettings, get_auth_settings
from vaidyanetra.services.auth.schemas import (
    MFAConfirmRequest,
    MFAEnrollResponse,
    MFAStatusResponse,
    MFAVerifyRequest,
    TokenResponse,
)
from vaidyanetra.services.auth.services.auth_service import issue_tokens
from vaidyanetra.services.auth.services.mfa_service import (
    InvalidMFACode,
    MFAAlreadyEnabled,
    MFANotEnabled,
    confirm_enrollment,
    disable_mfa,
    start_enrollment,
    verify_mfa_code,
)

from sqlalchemy import select

logger = get_logger(__name__)

router = APIRouter(prefix="/auth/mfa", tags=["mfa"])


def _get_settings_dep() -> AuthSettings:
    return get_auth_settings()


# ── GET /auth/mfa/status ────────────────────────────────────────────


@router.get(
    "/status",
    response_model=MFAStatusResponse,
    summary="Get MFA status for the current user",
)
async def mfa_status(
    current_user: User = Depends(get_current_user),
) -> MFAStatusResponse:
    """Return the MFA enrollment status of the authenticated user."""
    remaining = len(current_user.mfa_backup_codes) if current_user.mfa_backup_codes else 0
    return MFAStatusResponse(
        mfa_enabled=current_user.mfa_enabled,
        backup_codes_remaining=remaining,
    )


# ── POST /auth/mfa/enroll ──────────────────────────────────────────


@router.post(
    "/enroll",
    response_model=MFAEnrollResponse,
    summary="Start MFA enrollment",
)
async def enroll_mfa(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MFAEnrollResponse:
    """
    Generate a TOTP secret and backup codes.

    The user must confirm enrollment by submitting a valid TOTP code
    via ``POST /auth/mfa/enroll/confirm``.
    """
    try:
        result = await start_enrollment(db, current_user)
        return MFAEnrollResponse(**result)
    except MFAAlreadyEnabled:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="MFA is already enabled for this account.",
        )


# ── POST /auth/mfa/enroll/confirm ──────────────────────────────────


@router.post(
    "/enroll/confirm",
    status_code=status.HTTP_200_OK,
    summary="Confirm MFA enrollment with a TOTP code",
)
async def confirm_mfa_enrollment(
    request: Request,
    body: MFAConfirmRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Activate MFA by providing a valid TOTP code from the authenticator
    app.  This proves the user has correctly configured their app.
    """
    try:
        await confirm_enrollment(db, current_user, body.code)
        await record_audit(
            db,
            action="mfa_enabled",
            entity_type="user",
            entity_id=current_user.id,
            user_id=current_user.id,
            ip_address=request.client.host if request.client else None,
        )
        return {"message": "MFA successfully enabled."}
    except MFANotEnabled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MFA enrollment has not been started.",
        )
    except MFAAlreadyEnabled:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="MFA is already active.",
        )
    except InvalidMFACode:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid TOTP code. Please try again.",
        )


# ── DELETE /auth/mfa ────────────────────────────────────────────────


@router.delete(
    "",
    status_code=status.HTTP_200_OK,
    summary="Disable MFA for the current user",
)
async def disable_user_mfa(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Disable MFA. The user must be authenticated with a full token."""
    try:
        await disable_mfa(db, current_user)
        await record_audit(
            db,
            action="mfa_disabled",
            entity_type="user",
            entity_id=current_user.id,
            user_id=current_user.id,
            ip_address=request.client.host if request.client else None,
        )
        return {"message": "MFA has been disabled."}
    except MFANotEnabled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MFA is not enabled for this account.",
        )


# ── POST /auth/mfa/verify ──────────────────────────────────────────


@router.post(
    "/verify",
    response_model=TokenResponse,
    summary="Complete MFA verification and receive full JWT tokens",
    responses={
        401: {"description": "Invalid MFA code or expired MFA token"},
    },
)
async def verify_mfa(
    request: Request,
    body: MFAVerifyRequest,
    db: AsyncSession = Depends(get_db),
    settings: AuthSettings = Depends(_get_settings_dep),
) -> TokenResponse:
    """
    Verify the TOTP / backup code using the MFA-pending token
    issued during login.  On success, returns a full access + refresh
    token pair with ``mfa_verified=true`` in the JWT claims.
    """
    # Validate the MFA-pending token
    try:
        payload = verify_token(body.mfa_token, expected_type="mfa_pending")
    except TokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired MFA token: {exc}",
        )

    # Look up the user
    result = await db.execute(select(User).where(User.id == payload.user_id))
    user = result.scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive.",
        )

    # Verify MFA code
    try:
        await verify_mfa_code(db, user, body.code)
    except (MFANotEnabled, InvalidMFACode) as exc:
        logger.info("mfa_verification_failed", user_id=str(user.id), error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid MFA code.",
        )

    # Issue full tokens with mfa_verified=True
    tokens = issue_tokens(user, settings, mfa_verified=True)

    await record_audit(
        db,
        action="login_mfa_verified",
        entity_type="auth",
        user_id=user.id,
        ip_address=request.client.host if request.client else None,
        details={"email": user.email},
    )

    logger.info("mfa_verification_success", user_id=str(user.id))
    return TokenResponse(**tokens)
