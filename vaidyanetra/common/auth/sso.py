"""
OAuth2 / SSO provider abstraction for VaidyaNetra.

Provides a pluggable :class:`SSOProvider` interface so the platform
can integrate with external identity providers (Azure AD, Google
Workspace, SAML-based government IdPs) without changing the core
authentication flow.

Architecture
~~~~~~~~~~~~

* **SSOProvider** — Abstract base class that every provider must
  implement.  Handles the OAuth2 authorization-code flow:
  ``get_authorization_url()`` → user authenticates externally →
  ``exchange_code()`` → ``get_user_info()`` → local session created.

* **SSOProviderRegistry** — Singleton that holds all configured
  providers.  The auth router looks up providers by name.

* **SSOUserInfo** — Normalised user profile returned by every
  provider regardless of the upstream identity format.

Usage::

    from vaidyanetra.common.auth.sso import (
        SSOProvider, SSOProviderRegistry, SSOUserInfo,
    )

    # Register a provider
    registry = SSOProviderRegistry()
    registry.register(AzureADProvider(settings))

    # In the /auth/sso/{provider}/login endpoint
    provider = registry.get("azure_ad")
    url = provider.get_authorization_url(state, redirect_uri)
    # redirect user to url ...

    # In the /auth/sso/{provider}/callback endpoint
    tokens = await provider.exchange_code(code, redirect_uri)
    user_info = await provider.get_user_info(tokens.access_token)
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Optional

from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)


# ── Normalised user profile from SSO ────────────────────────────────


@dataclass
class SSOUserInfo:
    """
    Normalised user profile extracted from an SSO provider.

    Every provider must map its native profile format to this
    structure so that downstream code is provider-agnostic.
    """

    subject_id: str
    email: str
    full_name: str
    provider: str
    raw_claims: dict[str, Any]
    email_verified: bool = True
    groups: list[str] | None = None
    picture_url: str | None = None


# ── SSO tokens ──────────────────────────────────────────────────────


@dataclass
class SSOTokens:
    """Token set returned by the OAuth2 code exchange."""

    access_token: str
    token_type: str = "bearer"
    id_token: str | None = None
    refresh_token: str | None = None
    expires_in: int | None = None
    scope: str | None = None


# ── Abstract provider ───────────────────────────────────────────────


class SSOProvider(abc.ABC):
    """
    Abstract base class for SSO identity providers.

    Subclass this for each provider (Azure AD, Google, SAML bridge,
    government NIC IdP, etc.).
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Unique provider identifier (e.g. ``'azure_ad'``)."""
        ...

    @property
    @abc.abstractmethod
    def display_name(self) -> str:
        """Human-readable name shown in the UI (e.g. ``'Azure AD'``)."""
        ...

    @abc.abstractmethod
    def get_authorization_url(
        self,
        state: str,
        redirect_uri: str,
        *,
        scopes: list[str] | None = None,
    ) -> str:
        """
        Build the OAuth2 authorisation URL.

        The frontend redirects the user to this URL to begin the
        SSO flow.

        Args:
            state: Opaque CSRF token.
            redirect_uri: URL the provider redirects back to.
            scopes: Additional OAuth2 scopes to request.

        Returns:
            The full authorisation URL.
        """
        ...

    @abc.abstractmethod
    async def exchange_code(
        self,
        code: str,
        redirect_uri: str,
    ) -> SSOTokens:
        """
        Exchange an authorization code for tokens.

        Args:
            code: The authorization code from the callback.
            redirect_uri: Must match the one used in the auth URL.

        Returns:
            An :class:`SSOTokens` with at least ``access_token``.
        """
        ...

    @abc.abstractmethod
    async def get_user_info(
        self,
        access_token: str,
    ) -> SSOUserInfo:
        """
        Fetch the user profile from the provider.

        Args:
            access_token: A valid access token from :meth:`exchange_code`.

        Returns:
            Normalised :class:`SSOUserInfo`.
        """
        ...

    async def revoke_token(self, token: str) -> bool:
        """
        Revoke a token at the provider (optional).

        Default implementation does nothing and returns ``False``.
        Override in providers that support token revocation.
        """
        return False


# ── Provider registry ───────────────────────────────────────────────


class SSOProviderRegistry:
    """
    Holds all configured SSO providers.

    Providers are registered by name and looked up during the
    ``/auth/sso/{provider}/*`` flow.
    """

    def __init__(self) -> None:
        self._providers: dict[str, SSOProvider] = {}

    def register(self, provider: SSOProvider) -> None:
        """Register an SSO provider."""
        self._providers[provider.name] = provider
        logger.info("sso_provider_registered", provider=provider.name)

    def get(self, name: str) -> SSOProvider | None:
        """Look up a provider by name."""
        return self._providers.get(name)

    def list_providers(self) -> list[dict[str, str]]:
        """Return a list of available providers (name + display name)."""
        return [
            {"name": p.name, "display_name": p.display_name}
            for p in self._providers.values()
        ]

    @property
    def available(self) -> bool:
        """True if at least one provider is registered."""
        return bool(self._providers)


# Singleton registry
_registry: SSOProviderRegistry | None = None


def get_sso_registry() -> SSOProviderRegistry:
    """Return the singleton SSO provider registry."""
    global _registry
    if _registry is None:
        _registry = SSOProviderRegistry()
    return _registry
