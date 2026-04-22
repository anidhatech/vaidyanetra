"""
Pydantic v2 schemas for the Authentication service.

Defines request/response models for login, token refresh,
user registration, and user profile endpoints.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from vaidyanetra.common.schemas import UserRole


class LoginRequest(BaseModel):
    """Credentials for user authentication."""

    email: EmailStr = Field(..., description="User email address.")
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="User password (8-128 characters).",
    )


class TokenResponse(BaseModel):
    """JWT token pair returned on successful authentication."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "access_token": "eyJhbGciOiJIUzI1NiIs...",
                "refresh_token": "eyJhbGciOiJIUzI1NiIs...",
                "token_type": "bearer",
                "expires_in": 1800,
                "mfa_required": False,
            }
        }
    )

    access_token: str = Field(..., description="JWT access token.")
    refresh_token: str = Field(..., description="JWT refresh token.")
    token_type: str = Field(default="bearer", description="Token type.")
    expires_in: int = Field(
        ...,
        description="Access token lifetime in seconds.",
    )
    mfa_required: bool = Field(
        default=False,
        description="If true, MFA verification is needed before full access.",
    )


class RefreshRequest(BaseModel):
    """Request body for token refresh."""

    refresh_token: str = Field(..., description="Valid JWT refresh token.")


class UserResponse(BaseModel):
    """Public user profile returned by /auth/me."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID = Field(..., description="User UUID.")
    email: str = Field(..., description="Email address.")
    full_name: str = Field(..., description="Full name.")
    role: UserRole = Field(..., description="Assigned role.")
    is_active: bool = Field(..., description="Account active flag.")
    mfa_enabled: bool = Field(default=False, description="Whether MFA is active.")
    sso_provider: Optional[str] = Field(None, description="SSO provider name, if linked.")
    created_at: datetime = Field(..., description="Account creation timestamp.")


class RegisterUserRequest(BaseModel):
    """Admin-only request to create a new user account."""

    email: EmailStr = Field(..., description="Email address for the new user.")
    full_name: str = Field(
        ...,
        min_length=2,
        max_length=256,
        description="Full name of the user.",
    )
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="Initial password (8-128 characters).",
    )
    role: UserRole = Field(
        default=UserRole.AUDITOR,
        description="Role to assign to the new user.",
    )

    @field_validator("password")
    @classmethod
    def _validate_password_strength(cls, v: str) -> str:
        """Enforce basic password complexity."""
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter.")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit.")
        return v


# ── Audit schemas ───────────────────────────────────────────────────


class AuditLogResponse(BaseModel):
    """Single audit log entry returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID = Field(..., description="Audit entry UUID.")
    action: str = Field(..., description="Action verb (login, upload, approve, …).")
    entity_type: str = Field(..., description="Affected entity type.")
    entity_id: Optional[uuid.UUID] = Field(None, description="UUID of the affected entity.")
    user_id: Optional[uuid.UUID] = Field(None, description="Acting user UUID.")
    ip_address: Optional[str] = Field(None, description="Client IP address.")
    details: Optional[dict] = Field(None, description="Arbitrary JSON context.")
    timestamp: datetime = Field(..., description="When the action occurred.")
    entry_hash: str = Field(..., description="SHA-256 hash of this entry.")
    previous_hash: str = Field(..., description="SHA-256 hash of the preceding entry.")
    created_at: datetime = Field(..., description="Row creation timestamp.")


class ChainVerificationResponse(BaseModel):
    """Result of the audit chain integrity verification."""

    is_valid: bool = Field(..., description="Whether the hash chain is intact.")
    entries_checked: int = Field(..., description="Number of entries verified.")
    error_detail: Optional[str] = Field(
        None, description="Description of the first integrity violation found."
    )


# ── MFA schemas ─────────────────────────────────────────────────────


class MFAEnrollResponse(BaseModel):
    """Returned when a user starts MFA enrollment."""

    secret: str = Field(..., description="Base32-encoded TOTP secret.")
    provisioning_uri: str = Field(
        ..., description="otpauth:// URI for QR code scanning."
    )
    backup_codes: list[str] = Field(
        ..., description="Single-use backup codes (shown once, store securely)."
    )


class MFAVerifyRequest(BaseModel):
    """Request body for MFA code verification."""

    code: str = Field(
        ...,
        min_length=6,
        max_length=16,
        description="TOTP code or backup code.",
    )
    mfa_token: str = Field(
        ..., description="Temporary MFA-pending token from login."
    )


class MFAConfirmRequest(BaseModel):
    """Request body to confirm MFA enrollment."""

    code: str = Field(
        ...,
        min_length=6,
        max_length=6,
        description="TOTP code from authenticator app.",
    )


class MFAStatusResponse(BaseModel):
    """Current MFA status for the authenticated user."""

    mfa_enabled: bool = Field(..., description="Whether MFA is active.")
    backup_codes_remaining: int = Field(
        ..., description="Number of unused backup codes."
    )


# ── SSO schemas ─────────────────────────────────────────────────────


class SSOProviderInfo(BaseModel):
    """Public info about an available SSO provider."""

    name: str = Field(..., description="Provider identifier.")
    display_name: str = Field(..., description="Human-readable name.")


class SSOProvidersResponse(BaseModel):
    """List of available SSO providers."""

    providers: list[SSOProviderInfo] = Field(
        default_factory=list, description="Available SSO identity providers."
    )


class SSOLoginResponse(BaseModel):
    """Authorization URL for the SSO flow."""

    authorization_url: str = Field(
        ..., description="URL to redirect the user to for SSO authentication."
    )
    state: str = Field(..., description="CSRF state parameter.")


class SSOCallbackRequest(BaseModel):
    """Parameters received from the SSO callback."""

    code: str = Field(..., description="Authorization code from the provider.")
    state: str = Field(..., description="CSRF state for validation.")
