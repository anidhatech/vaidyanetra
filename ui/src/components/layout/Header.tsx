import { useState, useRef, useEffect } from "react";
import { Bell, ChevronDown, Search, LogOut, User } from "lucide-react";
import AnidhaLogo from "@/assets/AnidhaLogo";
import { useAuth } from "@/contexts/AuthContext";
import type { UserRole } from "@/types";

interface HeaderProps {
  title: string;
  subtitle?: string;
}

const ROLE_LABEL: Record<UserRole, string> = {
  admin: "Administrator",
  regulatory_officer: "Regulatory Officer",
  reviewer: "Reviewer",
  auditor: "Auditor",
};

export default function Header({ title, subtitle }: HeaderProps) {
  const { user, logout } = useAuth();
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleClick(e: MouseEvent) {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  const initials = user
    ? user.full_name
        .split(" ")
        .map((n) => n[0])
        .join("")
        .slice(0, 2)
        .toUpperCase()
    : "??";

  return (
    <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-border-subtle bg-white/80 px-6 backdrop-blur-sm">
      {/* Page title */}
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-2 border-r border-border-subtle pr-4 md:hidden">
          <AnidhaLogo size={28} />
        </div>
        <div>
          <h2 className="text-lg font-semibold text-navy-900">{title}</h2>
          {subtitle && (
            <p className="text-xs text-navy-500">{subtitle}</p>
          )}
        </div>
      </div>

      {/* Right actions */}
      <div className="flex items-center gap-4">
        {/* Search */}
        <div className="relative hidden md:block">
          <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-navy-400" />
          <input
            type="text"
            placeholder="Search documents..."
            className="h-9 w-64 rounded-lg border border-border-subtle bg-surface pl-9 pr-3 text-sm text-navy-700 placeholder:text-navy-400 focus:border-gov-blue focus:outline-none focus:ring-1 focus:ring-gov-blue"
          />
        </div>

        {/* Notifications */}
        <button className="relative rounded-lg p-2 text-navy-500 transition-colors hover:bg-navy-50 hover:text-navy-700">
          <Bell className="h-5 w-5" />
          <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-gov-red" />
        </button>

        {/* Divider */}
        <div className="h-8 w-px bg-border-subtle" />

        {/* User dropdown */}
        <div className="relative" ref={menuRef}>
          <button
            onClick={() => setMenuOpen(!menuOpen)}
            className="flex items-center gap-2 rounded-lg px-2 py-1.5 transition-colors hover:bg-navy-50"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-gov-blue text-sm font-semibold text-white">
              {initials}
            </div>
            {user && (
              <div className="hidden text-left md:block">
                <p className="text-sm font-medium text-navy-800">
                  {user.full_name}
                </p>
                <p className="text-[11px] text-navy-500">
                  {ROLE_LABEL[user.role]}
                </p>
              </div>
            )}
            <ChevronDown className="h-4 w-4 text-navy-400" />
          </button>

          {menuOpen && (
            <div className="absolute right-0 top-full mt-1 w-56 rounded-lg border border-border-subtle bg-white py-1 shadow-lg">
              {user && (
                <div className="border-b border-border-subtle px-4 py-3">
                  <p className="text-sm font-medium text-navy-800">
                    {user.full_name}
                  </p>
                  <p className="text-xs text-navy-500">{user.email}</p>
                  <span className="mt-1.5 inline-block rounded-full bg-navy-100 px-2 py-0.5 text-[10px] font-semibold text-navy-700 uppercase">
                    {ROLE_LABEL[user.role]}
                  </span>
                </div>
              )}
              <button
                onClick={() => setMenuOpen(false)}
                className="flex w-full items-center gap-2 px-4 py-2 text-sm text-navy-600 hover:bg-navy-50"
              >
                <User className="h-4 w-4" />
                Profile
              </button>
              <button
                onClick={() => {
                  setMenuOpen(false);
                  logout();
                }}
                className="flex w-full items-center gap-2 px-4 py-2 text-sm text-gov-red hover:bg-red-50"
              >
                <LogOut className="h-4 w-4" />
                Sign out
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
