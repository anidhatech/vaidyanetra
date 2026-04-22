/**
 * Login page — email + password authentication.
 */

import { useState } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import { Eye, EyeOff, LogIn, AlertCircle, Shield } from "lucide-react";
import { useAuth } from "@/contexts/AuthContext";
import AnidhaLogo from "@/assets/AnidhaLogo";

export default function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  const from = (location.state as { from?: { pathname: string } })?.from
    ?.pathname ?? "/";

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);

    try {
      await login(email, password);
      navigate(from, { replace: true });
    } catch (err: unknown) {
      if (
        err &&
        typeof err === "object" &&
        "response" in err &&
        (err as { response?: { status?: number; data?: { detail?: string } } })
          .response
      ) {
        const resp = (
          err as { response: { status: number; data?: { detail?: string } } }
        ).response;
        if (resp.status === 401) {
          setError("Invalid email or password.");
        } else if (resp.status === 429) {
          setError(
            resp.data?.detail ??
              "Too many login attempts. Please try again later."
          );
        } else {
          setError("An unexpected error occurred. Please try again.");
        }
      } else {
        setError("Unable to connect to the server. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="flex min-h-screen">
      {/* Left panel — branding */}
      <div className="hidden w-1/2 flex-col justify-between bg-navy-950 p-12 lg:flex">
        <div className="flex items-center gap-3">
          <AnidhaLogo size={40} />
          <div>
            <h1 className="text-lg font-bold tracking-wide text-white">
              VaidyaNetra
            </h1>
            <p className="text-[11px] font-medium tracking-wider text-navy-400 uppercase">
              CDSCO Regulatory Platform
            </p>
          </div>
        </div>

        <div className="max-w-md">
          <h2 className="text-3xl font-bold leading-tight text-white">
            AI-Powered Regulatory
            <br />
            Inspection Platform
          </h2>
          <p className="mt-4 text-sm leading-relaxed text-navy-300">
            Streamline pharmaceutical inspection workflows with intelligent
            document processing, automated compliance validation, and
            tamper-proof audit trails for Indian healthcare regulatory bodies.
          </p>
          <div className="mt-8 flex items-center gap-3 rounded-lg border border-navy-800 bg-navy-900/50 px-4 py-3">
            <Shield className="h-5 w-5 shrink-0 text-gov-gold" />
            <p className="text-xs text-navy-300">
              All sessions are encrypted and audit-logged for regulatory
              compliance.
            </p>
          </div>
        </div>

        <p className="text-[11px] text-navy-600">
          Anidha Tech Solutions &mdash; v0.1.0
        </p>
      </div>

      {/* Right panel — login form */}
      <div className="flex flex-1 items-center justify-center bg-surface px-6">
        <div className="w-full max-w-sm">
          {/* Mobile logo */}
          <div className="mb-8 flex items-center gap-3 lg:hidden">
            <AnidhaLogo size={36} />
            <div>
              <h1 className="text-lg font-bold text-navy-900">VaidyaNetra</h1>
              <p className="text-[10px] font-medium tracking-wider text-navy-500 uppercase">
                CDSCO Platform
              </p>
            </div>
          </div>

          <h2 className="text-2xl font-bold text-navy-900">Welcome back</h2>
          <p className="mt-1 text-sm text-navy-500">
            Sign in to access the regulatory platform.
          </p>

          {error && (
            <div className="mt-5 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-4 py-3">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-gov-red" />
              <p className="text-sm text-red-700">{error}</p>
            </div>
          )}

          <form onSubmit={handleSubmit} className="mt-6 space-y-5">
            {/* Email */}
            <div>
              <label
                htmlFor="email"
                className="mb-1.5 block text-sm font-medium text-navy-700"
              >
                Email address
              </label>
              <input
                id="email"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@cdsco.gov.in"
                className="h-10 w-full rounded-lg border border-border-subtle bg-white px-3 text-sm text-navy-900 placeholder:text-navy-400 focus:border-gov-blue focus:outline-none focus:ring-1 focus:ring-gov-blue"
              />
            </div>

            {/* Password */}
            <div>
              <label
                htmlFor="password"
                className="mb-1.5 block text-sm font-medium text-navy-700"
              >
                Password
              </label>
              <div className="relative">
                <input
                  id="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  required
                  minLength={8}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  className="h-10 w-full rounded-lg border border-border-subtle bg-white px-3 pr-10 text-sm text-navy-900 placeholder:text-navy-400 focus:border-gov-blue focus:outline-none focus:ring-1 focus:ring-gov-blue"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword(!showPassword)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-navy-400 hover:text-navy-600"
                  tabIndex={-1}
                >
                  {showPassword ? (
                    <EyeOff className="h-4 w-4" />
                  ) : (
                    <Eye className="h-4 w-4" />
                  )}
                </button>
              </div>
            </div>

            {/* Submit */}
            <button
              type="submit"
              disabled={submitting}
              className="flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-gov-blue text-sm font-semibold text-white transition-colors hover:bg-navy-800 focus:outline-none focus:ring-2 focus:ring-gov-blue focus:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting ? (
                <>
                  <div className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                  Signing in...
                </>
              ) : (
                <>
                  <LogIn className="h-4 w-4" />
                  Sign in
                </>
              )}
            </button>
          </form>

          <p className="mt-8 text-center text-xs text-navy-400">
            Access restricted to authorised CDSCO personnel only.
          </p>
        </div>
      </div>
    </div>
  );
}
