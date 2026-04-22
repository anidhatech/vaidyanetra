"""RBAC + PBAC enforcement.

Permissions are granular strings of the form ``"<resource>:<verb>"``.
Each role has a fixed set of permissions (see ROLE_PERMISSIONS below);
on top of that, the policy engine can further restrict access based on
contextual conditions (MFA state, time of day, IP range, etc.).

Role hierarchy — admin > regulatory_officer > reviewer > auditor —
is handled separately in ``vaidyanetra.common.auth.role_hierarchy``.
Role → permission assignments here are flat; there's no permission
inheritance between roles because permission sets aren't strictly
nested (auditor has ``audit:read`` but reviewer doesn't).

See docs/SECURITY.md for the full permission matrix.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Depends, HTTPException, status

from vaidyanetra.common.schemas import UserRole
from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)


class Permission(str, enum.Enum):
    """Granular platform permissions."""

    # Document lifecycle
    DOCUMENTS_UPLOAD = "documents:upload"
    DOCUMENTS_READ = "documents:read"
    DOCUMENTS_DELETE = "documents:delete"

    # Anonymisation
    ANONYMISE_RUN = "anonymise:run"
    ANONYMISE_READ = "anonymise:read"

    # Summarisation
    SUMMARISE_RUN = "summarise:run"
    SUMMARISE_READ = "summarise:read"

    # Validation
    VALIDATE_RUN = "validate:run"
    VALIDATE_READ = "validate:read"

    # Comparison
    COMPARE_RUN = "compare:run"
    COMPARE_READ = "compare:read"

    # Reports
    REPORTS_GENERATE = "reports:generate"
    REPORTS_READ = "reports:read"
    REPORTS_APPROVE = "reports:approve"

    # Audit
    AUDIT_READ = "audit:read"

    # User management
    USERS_MANAGE = "users:manage"


ROLE_PERMISSIONS: dict[UserRole, frozenset[Permission]] = {
    UserRole.ADMIN: frozenset(Permission),  # full access
    UserRole.REGULATORY_OFFICER: frozenset([
        Permission.DOCUMENTS_UPLOAD,
        Permission.DOCUMENTS_READ,
        Permission.ANONYMISE_RUN,
        Permission.ANONYMISE_READ,
        Permission.SUMMARISE_RUN,
        Permission.SUMMARISE_READ,
        Permission.VALIDATE_RUN,
        Permission.VALIDATE_READ,
        Permission.COMPARE_RUN,
        Permission.COMPARE_READ,
        Permission.REPORTS_GENERATE,
        Permission.REPORTS_READ,
        Permission.REPORTS_APPROVE,
        Permission.AUDIT_READ,
    ]),
    UserRole.REVIEWER: frozenset([
        Permission.DOCUMENTS_UPLOAD,
        Permission.DOCUMENTS_READ,
        Permission.ANONYMISE_RUN,
        Permission.ANONYMISE_READ,
        Permission.SUMMARISE_RUN,
        Permission.SUMMARISE_READ,
        Permission.VALIDATE_RUN,
        Permission.VALIDATE_READ,
        Permission.COMPARE_RUN,
        Permission.COMPARE_READ,
        Permission.REPORTS_GENERATE,
        Permission.REPORTS_READ,
    ]),
    UserRole.AUDITOR: frozenset([
        Permission.DOCUMENTS_READ,
        Permission.ANONYMISE_READ,
        Permission.SUMMARISE_READ,
        Permission.VALIDATE_READ,
        Permission.COMPARE_READ,
        Permission.REPORTS_READ,
        Permission.AUDIT_READ,
    ]),
}


def role_has_permission(role: UserRole, permission: Permission) -> bool:
    """Check whether a role has a specific permission."""
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def get_role_permissions(role: UserRole) -> frozenset[Permission]:
    """Return all permissions granted to a role."""
    return ROLE_PERMISSIONS.get(role, frozenset())


def require_permission(
    *permissions: Permission,
    enforce_pbac: bool = True,
) -> Callable[..., Coroutine[Any, Any, Any]]:
    """Dependency factory. User must hold **all** listed permissions.

    When ``enforce_pbac`` is True (default) the policy engine is also
    consulted — so an admin attempting ``users:manage`` without MFA can
    still be denied by a policy that requires MFA for sensitive ops.

    Typical use::

        @router.post(
            "/upload",
            dependencies=[Depends(require_permission(Permission.DOCUMENTS_UPLOAD))],
        )
        async def upload(...): ...

    Or, to inject the user at the same time::

        @router.post("/approve")
        async def approve(
            user: User = Depends(require_permission(Permission.REPORTS_APPROVE)),
        ): ...
    """
    from vaidyanetra.common.auth.dependencies import get_current_user
    from vaidyanetra.common.db.models import User

    async def _permission_checker(
        current_user: User = Depends(get_current_user),
    ) -> User:
        user_role = current_user.role
        user_perms = ROLE_PERMISSIONS.get(user_role, frozenset())

        # 1. RBAC: does the role grant every permission we need?
        missing = [p for p in permissions if p not in user_perms]
        if missing:
            missing_names = ", ".join(p.value for p in missing)
            required_names = ", ".join(p.value for p in permissions)
            logger.warning(
                "auth_permission_denied",
                user_id=str(current_user.id),
                user_role=user_role.value,
                required_permissions=required_names,
                missing_permissions=missing_names,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Access denied. Your role ({user_role.value}) "
                    f"is missing required permission(s): {missing_names}."
                ),
            )

        # 2. PBAC: ask the policy engine if any contextual rule denies access.
        if enforce_pbac:
            from vaidyanetra.common.auth.policies import (
                Effect,
                PolicyContext,
                get_policy_engine,
            )

            engine = get_policy_engine()
            for perm in permissions:
                ctx = PolicyContext.from_user(
                    current_user,
                    perm,
                    mfa_verified=getattr(current_user, "_mfa_verified", False),
                    ip_address=getattr(current_user, "_request_ip", None),
                )
                decision = engine.evaluate(ctx)
                if decision.effect == Effect.DENY:
                    logger.warning(
                        "pbac_denied",
                        user_id=str(current_user.id),
                        permission=perm.value,
                        policy=decision.matched_policy,
                        reason=decision.reason,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=(
                            f"Access denied by policy: {decision.matched_policy}. "
                            f"{decision.reason}"
                        ),
                    )

        return current_user

    return _permission_checker
