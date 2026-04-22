"""
Authentication and authorisation package for VaidyaNetra.

Re-exports the most commonly used auth utilities::

    from vaidyanetra.common.auth import (
        create_access_token,
        create_refresh_token,
        verify_token,
        get_current_user,
        require_role,
        require_permission,
        Permission,
    )
"""

from vaidyanetra.common.auth.dependencies import get_current_user, require_role
from vaidyanetra.common.auth.jwt import (
    TokenError,
    TokenPayload,
    create_access_token,
    create_mfa_pending_token,
    create_refresh_token,
    verify_token,
)
from vaidyanetra.common.auth.permissions import (
    Permission,
    ROLE_PERMISSIONS,
    require_permission,
    role_has_permission,
)

__all__ = [
    "TokenError",
    "TokenPayload",
    "create_access_token",
    "create_mfa_pending_token",
    "create_refresh_token",
    "verify_token",
    "get_current_user",
    "require_role",
    "require_permission",
    "Permission",
    "ROLE_PERMISSIONS",
    "role_has_permission",
]
