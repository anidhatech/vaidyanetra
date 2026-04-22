/**
 * Conditionally render children based on the current user's role.
 *
 * Usage:
 *   <RoleGate roles={["admin", "regulatory_officer"]}>
 *     <ApproveButton />
 *   </RoleGate>
 */

import { useAuth } from "@/contexts/AuthContext";
import type { UserRole } from "@/types";
import type { ReactNode } from "react";

interface RoleGateProps {
  roles: UserRole[];
  fallback?: ReactNode;
  children: ReactNode;
}

export default function RoleGate({
  roles,
  fallback = null,
  children,
}: RoleGateProps) {
  const { hasRole } = useAuth();

  if (!hasRole(...roles)) {
    return <>{fallback}</>;
  }

  return <>{children}</>;
}
