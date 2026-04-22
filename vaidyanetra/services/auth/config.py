"""
Service-specific configuration for the Authentication microservice.

Extends the shared VaidyaNetra :class:`Settings` with parameters that
control rate limiting and authentication behaviour.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from vaidyanetra.common.config import Settings


class AuthSettings(Settings):
    """
    Configuration for the Auth service.

    Inherits all common platform settings (database, Redis, MinIO, JWT,
    logging, CORS) and adds auth-specific parameters.
    """

    model_config = SettingsConfigDict(
        env_prefix="VAIDYANETRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- Rate limiting ---------------------------------------------------------

    AUTH_RATE_LIMIT_WINDOW_SECONDS: int = Field(
        default=900,
        ge=60,
        description="Sliding window duration in seconds for login rate limiting.",
    )
    AUTH_RATE_LIMIT_MAX_ATTEMPTS: int = Field(
        default=5,
        ge=1,
        description="Maximum login attempts per email within the rate-limit window.",
    )
    AUTH_RATE_LIMIT_LOCKOUT_SECONDS: int = Field(
        default=900,
        ge=60,
        description="Lockout duration in seconds after exceeding max attempts.",
    )

    # -- MFA ------------------------------------------------------------------

    MFA_ISSUER_NAME: str = Field(
        default="VaidyaNetra",
        description="Issuer name shown in authenticator apps.",
    )
    MFA_ENFORCE_FOR_ADMINS: bool = Field(
        default=False,
        description="Require MFA for admin accounts (enforced at next login).",
    )

    # -- SSO / OAuth2 ---------------------------------------------------------

    SSO_ENABLED: bool = Field(
        default=False,
        description="Enable SSO authentication flows.",
    )
    SSO_AUTO_PROVISION: bool = Field(
        default=True,
        description="Automatically create local accounts for new SSO users.",
    )
    SSO_DEFAULT_ROLE: str = Field(
        default="reviewer",
        description="Default role assigned to auto-provisioned SSO users.",
    )

    # -- Service identity ------------------------------------------------------

    SERVICE_NAME: str = Field(default="auth", description="Service identifier.")
    SERVICE_PORT: int = Field(default=8006, ge=1, le=65535)


def get_auth_settings() -> AuthSettings:
    """Return a fully-validated :class:`AuthSettings` instance."""
    return AuthSettings()
