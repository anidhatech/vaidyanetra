import { NavLink } from "react-router-dom";
import {
  LayoutDashboard,
  Upload,
  ShieldCheck,
  FileText,
  ClipboardCheck,
  GitCompareArrows,
  FileOutput,
  ScrollText,
  Settings,
  LogOut,
} from "lucide-react";
import AnidhaLogo from "@/assets/AnidhaLogo";
import { useAuth } from "@/contexts/AuthContext";
import type { UserRole } from "@/types";
import type { LucideIcon } from "lucide-react";

interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  roles?: UserRole[]; // if omitted, visible to all roles
}

const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  {
    to: "/upload",
    label: "Document Upload",
    icon: Upload,
    roles: ["admin", "regulatory_officer", "reviewer"],
  },
  {
    to: "/anonymize",
    label: "Anonymization",
    icon: ShieldCheck,
    roles: ["admin", "regulatory_officer", "reviewer"],
  },
  {
    to: "/summarize",
    label: "Summarization",
    icon: FileText,
    roles: ["admin", "regulatory_officer", "reviewer"],
  },
  {
    to: "/validate",
    label: "Validation",
    icon: ClipboardCheck,
    roles: ["admin", "regulatory_officer", "reviewer"],
  },
  {
    to: "/compare",
    label: "Comparison",
    icon: GitCompareArrows,
    roles: ["admin", "regulatory_officer", "reviewer"],
  },
  { to: "/report", label: "Final Report", icon: FileOutput },
  {
    to: "/audit",
    label: "Audit Log",
    icon: ScrollText,
    roles: ["admin", "auditor"],
  },
];

export default function Sidebar() {
  const { user, hasRole, logout } = useAuth();

  const visibleItems = NAV_ITEMS.filter(
    (item) => !item.roles || hasRole(...item.roles)
  );

  const roleLabel: Record<UserRole, string> = {
    admin: "Administrator",
    regulatory_officer: "Regulatory Officer",
    reviewer: "Reviewer",
    auditor: "Auditor",
  };

  return (
    <aside className="fixed inset-y-0 left-0 z-30 flex w-60 flex-col border-r border-border-subtle bg-navy-950">
      {/* Brand */}
      <div className="flex h-16 items-center gap-3 border-b border-navy-800 px-4">
        <AnidhaLogo size={34} />
        <div className="min-w-0">
          <h1 className="text-sm font-bold tracking-wide text-white">
            VaidyaNetra
          </h1>
          <p className="text-[10px] font-medium tracking-wider text-navy-400 uppercase">
            CDSCO Platform
          </p>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto px-3 py-4">
        <ul className="space-y-0.5">
          {visibleItems.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-navy-800 text-white"
                      : "text-navy-300 hover:bg-navy-900 hover:text-white"
                  }`
                }
              >
                <item.icon className="h-[18px] w-[18px] shrink-0" />
                {item.label}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      {/* Footer */}
      <div className="border-t border-navy-800 px-3 py-3">
        {hasRole("admin") && (
          <NavLink
            to="/settings"
            className="flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium text-navy-400 transition-colors hover:bg-navy-900 hover:text-white"
          >
            <Settings className="h-[18px] w-[18px]" />
            Settings
          </NavLink>
        )}

        {/* User info + logout */}
        {user && (
          <div className="mt-2 rounded-lg border border-navy-800 bg-navy-900/50 px-3 py-2.5">
            <p className="truncate text-xs font-medium text-navy-200">
              {user.full_name}
            </p>
            <p className="truncate text-[10px] text-navy-500">
              {roleLabel[user.role]}
            </p>
            <button
              onClick={logout}
              className="mt-2 flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-xs font-medium text-navy-400 transition-colors hover:bg-navy-800 hover:text-white"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign out
            </button>
          </div>
        )}

        <div className="mt-3 px-3 space-y-0.5">
          <p className="text-[10px] text-navy-500">Anidha Tech Solutions</p>
          <p className="text-[10px] text-navy-600">v0.1.0 — Internal Use Only</p>
        </div>
      </div>
    </aside>
  );
}
