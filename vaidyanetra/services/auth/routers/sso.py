"""
SSO / OAuth2 endpoints — provider listing, login initiation, and callback.

These endpoints integrate with the :class:`SSOProviderRegistry` to
support pluggable identity providers (Azure AD, Google, SAML bridges).
"""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from vaidyanetra.common.audit import record_audit
from vaidyanetra.common.auth.sso import get_sso_registry
from vaidyanetra.common.db import get_db
from vaidyanetra.common.db.models import User
from vaidyanetra.common.schemas import UserRole
from vaidyanetra.common.utils.hashing import hash_password
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.auth.config import AuthSettings, get_auth_settings
from vaidyanetra.services.auth.schemas import (
    SSOCallbackRequest,
    SSOLoginResponse,
    SSOProviderInfo,
    SSOProvidersResponse,
    TokenResponse,
)
from vaidyanetra.services.auth.services.auth_service import issue_tokens

logger = get_logger(__name__)

router = APIRouter(prefix="/auth/sso", tags=["sso"])


def _get_settings_dep() -> AuthSettings:
    return get_auth_settings()


# ── GET /auth/sso/providers ─────────────────────────────────────────


@router.get(
    "/providers",
    response_model=SSOProvidersResponse,
    summary="List available SSO providers",
)
async def list_sso_providers() -> SSOProvidersResponse:
    """Return all configured SSO identity providers."""
    registry = get_sso_registry()
    providers = [
        SSOProviderInfo(**p) for p in registry.list_providers()
    ]
    return SSOProvidersResponse(providers=providers)


# ── GET /auth/sso/{provider}/login ──────────────────────────────────


@router.get(
    "/{provider}/login",
    response_model=SSOLoginResponse,
    summary="Initiate SSO login flow",
    responses={
        404: {"description": "SSO provider not found"},
    },
)
async def sso_login(
    provider: str,
    request: Request,
) -> SSOLoginResponse:
    """
    Generate an OAuth2 authorization URL for the given provider.

    The frontend should redirect the user to the returned URL.
    """
    registry = get_sso_registry()
    sso_provider = registry.get(provider)
    if not sso_provider:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"SSO provider '{provider}' is not configured.",
        )

    state = secrets.token_urlsafe(32)
    base_url = str(request.base_url).rstrip("/")
    redirect_uri = f"{base_url}/auth/sso/{provider}/callback"

    authorization_url = sso_provider.get_authorization_url(
        state=state,
        redirect_uri=redirect_uri,
    )

    return SSOLoginResponse(
        authorization_url=authorization_url,
        state=state,
    )


# ── POST /auth/sso/{provider}/callback ─────────────────────────────


@router.post(
    "/{provider}/callback",
    response_model=TokenResponse,
    summary="Handle SSO callback and issue JWT tokens",
    responses={
        401: {"description": "SSO authentication failed"},
        404: {"description": "SSO provider not found"},
    },
)
async def sso_callback(
    provider: str,
    body: SSOCallbackRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    settings: AuthSettings = Depends(_get_settings_dep),
) -> TokenResponse:
    """
    Exchange the OAuth2 authorization code for tokens, fetch user info
    from the provider, and issue VaidyaNetra JWT tokens.

    If the user doesn't exist locally, a new account is created with
    the ``reviewer`` role (configurable via policies). If the user
    exists, their SSO link is updated.
    """
    registry = get_sso_registry()
    sso_provider = registry.get(provider)
    if not sso_provider:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"SSO provider '{provider}' is not configured.",
        )

    base_url = str(request.base_url).rstrip("/")
    redirect_uri = f"{base_url}/auth/sso/{provider}/callback"

    try:
        sso_tokens = await sso_provider.exchange_code(body.code, redirect_uri)
        user_info = await sso_provider.get_user_info(sso_tokens.access_token)
    except Exception as exc:
        logger.warning("sso_exchange_failed", provider=provider, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="SSO authentication failed. Please try again.",
        )

    # Look up existing user by SSO subject ID or email
    result = await db.execute(
        select(User).where(
            (User.sso_subject_id == user_info.subject_id)
            | (User.email == user_info.email)
        )
    )
    user = result.scalar_one_or_none()

    if user is None:
        # Auto-provision a new account from SSO
        user = User(
            email=user_info.email,
            full_name=user_info.full_name,
            hashed_password=hash_password(secrets.token_urlsafe(32)),
            role=UserRole.REVIEWER,
            is_active=True,
            sso_provider=user_info.provider,
            sso_subject_id=user_info.subject_id,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)

        logger.info(
            "sso_user_provisioned",
            provider=provider,
            email=user_info.email,
        )
    else:
        # Update SSO link if not already set
        if not user.sso_provider:
            user.sso_provider = user_info.provider
            user.sso_subject_id = user_info.subject_id
            await db.commit()

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is deactivated.",
        )

    await record_audit(
        db,
        action="login_sso",
        entity_type="auth",
        user_id=user.id,
        ip_address=request.client.host if request.client else None,
        details={
            "email": user.email,
            "provider": provider,
            "sso_subject_id": user_info.subject_id,
        },
    )

    tokens = issue_tokens(user, settings, sso_provider=provider)
    return TokenResponse(**tokens)
