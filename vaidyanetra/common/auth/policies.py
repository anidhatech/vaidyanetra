"""
Policy-Based Access Control (PBAC) engine for VaidyaNetra.

Extends the existing role-permission model with attribute-based
policies that can consider contextual factors (time of day, IP range,
resource ownership, environment, MFA status, etc.).

Architecture
~~~~~~~~~~~~

* **Policy**     — A named rule with an *effect* (``allow`` / ``deny``),
  a *target* (permission + optional resource type), and zero or more
  *conditions*.
* **Condition**  — A callable predicate that receives a
  :class:`PolicyContext` and returns ``True`` / ``False``.
* **PolicyEngine** — Evaluates an ordered list of policies against
  a context.  First-matching policy wins (deny-first by default).
* **PolicyContext** — Bundle of attributes available to conditions
  (user, permission, resource, request metadata, environment).

Usage::

    from vaidyanetra.common.auth.policies import (
        PolicyEngine, Policy, PolicyContext, Effect,
        conditions,
    )

    engine = PolicyEngine([
        Policy(
            name="deny-outside-office-hours",
            effect=Effect.DENY,
            permissions={Permission.REPORTS_APPROVE},
            conditions=[conditions.during_office_hours(8, 18)],
        ),
        Policy(
            name="require-mfa-for-delete",
            effect=Effect.DENY,
            permissions={Permission.DOCUMENTS_DELETE},
            conditions=[conditions.require_mfa],
        ),
    ])

    ctx = PolicyContext(user=current_user, permission=Permission.DOCUMENTS_DELETE)
    decision = engine.evaluate(ctx)
    # decision.effect == Effect.DENY if MFA not completed
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from vaidyanetra.common.auth.permissions import Permission
from vaidyanetra.common.schemas import UserRole
from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)


# ── Effect enum ─────────────────────────────────────────────────────


class Effect(str, enum.Enum):
    """Policy effect — the action taken when a policy matches."""
    ALLOW = "allow"
    DENY = "deny"


# ── PolicyContext ───────────────────────────────────────────────────


@dataclass
class PolicyContext:
    """
    Attributes available to policy conditions for evaluation.

    All fields are optional except ``permission`` so that the engine
    can be invoked before a user is resolved (e.g. rate-limit policies).
    """

    permission: Permission
    user_id: Optional[str] = None
    user_role: Optional[UserRole] = None
    user_email: Optional[str] = None
    mfa_verified: bool = False
    sso_provider: Optional[str] = None
    ip_address: Optional[str] = None
    resource_type: Optional[str] = None
    resource_owner_id: Optional[str] = None
    environment: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_user(
        cls,
        user: Any,
        permission: Permission,
        *,
        mfa_verified: bool = False,
        ip_address: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_owner_id: Optional[str] = None,
        environment: Optional[str] = None,
        **extra: Any,
    ) -> PolicyContext:
        """Build a context from a User ORM object."""
        return cls(
            permission=permission,
            user_id=str(user.id),
            user_role=user.role,
            user_email=user.email,
            mfa_verified=mfa_verified,
            sso_provider=getattr(user, "sso_provider", None),
            ip_address=ip_address,
            resource_type=resource_type,
            resource_owner_id=resource_owner_id,
            environment=environment,
            extra=extra,
        )


# ── Condition type ──────────────────────────────────────────────────

# A condition is a callable: (PolicyContext) -> bool
# Returns True when the condition IS satisfied (i.e. the policy should match).
ConditionFn = Callable[[PolicyContext], bool]


# ── Policy dataclass ────────────────────────────────────────────────


@dataclass
class Policy:
    """
    A single access-control policy.

    Attributes:
        name: Human-readable identifier for logging / debugging.
        effect: ``ALLOW`` or ``DENY``.
        permissions: Set of permissions this policy applies to.
            Empty set means the policy applies to **all** permissions.
        roles: If non-empty, the policy only applies to users with
            one of these roles. Empty means all roles.
        resource_types: If non-empty, only applies when the request
            targets one of these entity types.
        conditions: All conditions must return ``True`` for the policy
            to match.  An empty list means the policy matches
            unconditionally (given permission/role/resource filters).
        priority: Lower number = evaluated first. Ties broken by
            insertion order.
        enabled: Toggle to disable a policy without removing it.
    """

    name: str
    effect: Effect
    permissions: set[Permission] = field(default_factory=set)
    roles: set[UserRole] = field(default_factory=set)
    resource_types: set[str] = field(default_factory=set)
    conditions: list[ConditionFn] = field(default_factory=list)
    priority: int = 100
    enabled: bool = True


# ── PolicyDecision ──────────────────────────────────────────────────


@dataclass
class PolicyDecision:
    """Result of a policy evaluation."""

    effect: Effect
    matched_policy: Optional[str] = None
    reason: Optional[str] = None


# ── Policy Engine ───────────────────────────────────────────────────


class PolicyEngine:
    """
    Evaluates an ordered list of policies against a context.

    **Evaluation order**: policies sorted by ``priority`` (ascending),
    then insertion order.  The first matching policy wins.

    If no policy matches, the engine returns a configurable default
    (``ALLOW`` by default — meaning the existing RBAC permissions
    layer is the primary gatekeeper, and PBAC only adds extra
    constraints).
    """

    def __init__(
        self,
        policies: Optional[list[Policy]] = None,
        *,
        default_effect: Effect = Effect.ALLOW,
    ) -> None:
        self._policies: list[Policy] = []
        self._default_effect = default_effect
        if policies:
            for p in policies:
                self.add_policy(p)

    def add_policy(self, policy: Policy) -> None:
        """Register a policy and re-sort by priority."""
        self._policies.append(policy)
        self._policies.sort(key=lambda p: p.priority)

    def remove_policy(self, name: str) -> bool:
        """Remove a policy by name. Returns True if found."""
        before = len(self._policies)
        self._policies = [p for p in self._policies if p.name != name]
        return len(self._policies) < before

    @property
    def policies(self) -> list[Policy]:
        """Return all registered policies (read-only view)."""
        return list(self._policies)

    def evaluate(self, ctx: PolicyContext) -> PolicyDecision:
        """
        Evaluate all policies against the given context.

        Returns the decision from the first matching policy, or
        the default effect if no policy matches.
        """
        for policy in self._policies:
            if not policy.enabled:
                continue

            # Check permission scope
            if policy.permissions and ctx.permission not in policy.permissions:
                continue

            # Check role scope
            if policy.roles and (ctx.user_role is None or ctx.user_role not in policy.roles):
                continue

            # Check resource type scope
            if policy.resource_types and (
                ctx.resource_type is None
                or ctx.resource_type not in policy.resource_types
            ):
                continue

            # Evaluate all conditions — all must pass for the policy to match
            all_conditions_met = all(cond(ctx) for cond in policy.conditions)
            if not all_conditions_met:
                continue

            logger.debug(
                "pbac_policy_matched",
                policy=policy.name,
                effect=policy.effect.value,
                permission=ctx.permission.value,
                user_id=ctx.user_id,
            )

            return PolicyDecision(
                effect=policy.effect,
                matched_policy=policy.name,
                reason=f"Matched policy '{policy.name}'",
            )

        return PolicyDecision(
            effect=self._default_effect,
            matched_policy=None,
            reason="No policy matched; using default",
        )

    def is_allowed(self, ctx: PolicyContext) -> bool:
        """Convenience: evaluate and return True if effect is ALLOW."""
        return self.evaluate(ctx).effect == Effect.ALLOW


# ── Built-in conditions ─────────────────────────────────────────────


class conditions:
    """
    Library of reusable policy conditions.

    Each method returns a :data:`ConditionFn` that can be used in
    a :class:`Policy`.
    """

    @staticmethod
    def require_mfa(ctx: PolicyContext) -> bool:
        """Condition: user must have completed MFA for this session."""
        return ctx.mfa_verified

    @staticmethod
    def require_sso(ctx: PolicyContext) -> bool:
        """Condition: user must have authenticated via SSO."""
        return ctx.sso_provider is not None

    @staticmethod
    def is_resource_owner(ctx: PolicyContext) -> bool:
        """Condition: user must own the target resource."""
        return (
            ctx.user_id is not None
            and ctx.resource_owner_id is not None
            and ctx.user_id == ctx.resource_owner_id
        )

    @staticmethod
    def during_office_hours(
        start_hour: int = 8,
        end_hour: int = 18,
    ) -> ConditionFn:
        """
        Condition factory: action must occur during office hours (UTC).

        Returns True when the current hour is within [start, end).
        """
        def _check(ctx: PolicyContext) -> bool:
            return start_hour <= ctx.timestamp.hour < end_hour
        return _check

    @staticmethod
    def in_environment(*envs: str) -> ConditionFn:
        """
        Condition factory: only allow in the given deployment environments.

        Example: ``in_environment("production")``
        """
        env_set = set(envs)

        def _check(ctx: PolicyContext) -> bool:
            return ctx.environment is not None and ctx.environment in env_set
        return _check

    @staticmethod
    def not_in_environment(*envs: str) -> ConditionFn:
        """Condition factory: deny in the given environments."""
        env_set = set(envs)

        def _check(ctx: PolicyContext) -> bool:
            return ctx.environment is None or ctx.environment not in env_set
        return _check

    @staticmethod
    def from_ip_range(*cidr_blocks: str) -> ConditionFn:
        """
        Condition factory: client IP must be within one of the given
        CIDR blocks.

        Uses ``ipaddress.ip_address`` / ``ip_network`` from the stdlib.
        """
        import ipaddress

        networks = [ipaddress.ip_network(cidr, strict=False) for cidr in cidr_blocks]

        def _check(ctx: PolicyContext) -> bool:
            if not ctx.ip_address:
                return False
            try:
                addr = ipaddress.ip_address(ctx.ip_address)
            except ValueError:
                return False
            return any(addr in net for net in networks)
        return _check

    @staticmethod
    def has_role(*roles: UserRole) -> ConditionFn:
        """Condition factory: user must have one of the given roles."""
        role_set = set(roles)

        def _check(ctx: PolicyContext) -> bool:
            return ctx.user_role is not None and ctx.user_role in role_set
        return _check


# ── Default platform policies ──────────────────────────────────────


def get_default_policies() -> list[Policy]:
    """
    Return the default PBAC policies for VaidyaNetra.

    These complement the existing RBAC layer with context-aware
    constraints. The RBAC check (``require_permission``) runs first;
    these policies add additional gates.
    """
    return [
        # MFA required for destructive operations
        Policy(
            name="require-mfa-for-delete",
            effect=Effect.DENY,
            permissions={Permission.DOCUMENTS_DELETE},
            conditions=[lambda ctx: not ctx.mfa_verified],
            priority=10,
        ),
        # MFA required for report approval
        Policy(
            name="require-mfa-for-approval",
            effect=Effect.DENY,
            permissions={Permission.REPORTS_APPROVE},
            conditions=[lambda ctx: not ctx.mfa_verified],
            priority=10,
        ),
        # MFA required for user management
        Policy(
            name="require-mfa-for-user-management",
            effect=Effect.DENY,
            permissions={Permission.USERS_MANAGE},
            conditions=[lambda ctx: not ctx.mfa_verified],
            priority=10,
        ),
    ]


# Singleton engine with default policies
_default_engine: PolicyEngine | None = None


def get_policy_engine() -> PolicyEngine:
    """Return the singleton policy engine with default platform policies."""
    global _default_engine
    if _default_engine is None:
        _default_engine = PolicyEngine(
            policies=get_default_policies(),
            default_effect=Effect.ALLOW,
        )
    return _default_engine
