"""
Role hierarchy for VaidyaNetra.

Defines a strict ordering of roles so that higher roles automatically
inherit all permissions of lower roles.  The hierarchy is:

    admin > regulatory_officer > reviewer > auditor

A user with the ``admin`` role can perform any action that a
``regulatory_officer``, ``reviewer``, or ``auditor`` can perform.

Usage::

    from vaidyanetra.common.auth.role_hierarchy import (
        role_gte,
        get_inherited_roles,
    )

    # Does an admin outrank a reviewer?
    role_gte(UserRole.ADMIN, UserRole.REVIEWER)  # True

    # Which roles does a regulatory_officer inherit?
    get_inherited_roles(UserRole.REGULATORY_OFFICER)
    # {REGULATORY_OFFICER, REVIEWER, AUDITOR}
"""

from __future__ import annotations

from vaidyanetra.common.schemas import UserRole


# Ordered from highest to lowest privilege.
ROLE_HIERARCHY: list[UserRole] = [
    UserRole.ADMIN,
    UserRole.REGULATORY_OFFICER,
    UserRole.REVIEWER,
    UserRole.AUDITOR,
]

_ROLE_LEVEL: dict[UserRole, int] = {
    role: idx for idx, role in enumerate(ROLE_HIERARCHY)
}


def role_level(role: UserRole) -> int:
    """
    Return the numeric level of a role.

    Lower numbers mean higher privilege (0 = admin).
    """
    return _ROLE_LEVEL.get(role, len(ROLE_HIERARCHY))


def role_gte(role: UserRole, minimum: UserRole) -> bool:
    """
    Check if ``role`` is equal to or higher than ``minimum``.

    ``role_gte(ADMIN, REVIEWER)`` is ``True`` because admin outranks
    reviewer in the hierarchy.
    """
    return role_level(role) <= role_level(minimum)


def role_gt(role: UserRole, other: UserRole) -> bool:
    """Check if ``role`` is strictly higher than ``other``."""
    return role_level(role) < role_level(other)


def get_inherited_roles(role: UserRole) -> frozenset[UserRole]:
    """
    Return the set of roles that ``role`` implicitly inherits.

    Includes the role itself plus all lower-privilege roles.
    For example, ``regulatory_officer`` inherits ``{reviewer, auditor}``.
    """
    level = role_level(role)
    return frozenset(r for r in ROLE_HIERARCHY if _ROLE_LEVEL[r] >= level)


def get_effective_roles(role: UserRole) -> frozenset[UserRole]:
    """Alias for :func:`get_inherited_roles` (includes self)."""
    return get_inherited_roles(role)


def highest_role(*roles: UserRole) -> UserRole:
    """Return the highest-privilege role from a set of roles."""
    return min(roles, key=role_level)


def can_manage_role(actor_role: UserRole, target_role: UserRole) -> bool:
    """
    Check if ``actor_role`` can manage (create, edit, deactivate) users
    with ``target_role``.

    A role can only manage strictly lower roles. Admins can manage
    everyone; no role can manage itself or a higher role.
    """
    return role_gt(actor_role, target_role)
