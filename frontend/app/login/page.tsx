"use client";

import { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Eye, EyeOff, Loader2, ArrowRight } from "lucide-react";
import { toast } from "sonner";
import { AuthShell } from "@/components/AuthShell";
import { loginUser, startGuestSession } from "@/lib/auth";

export default function LoginPage() {
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    if (!email.trim() || !password) {
      setError("Please enter both your email and password.");
      return;
    }
    setLoading(true);
    try {
      const user = await loginUser(email, password);
      toast.success(`Welcome back, ${user.name}`);
      router.push("/chat");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not sign in.");
    } finally {
      setLoading(false);
    }
  };

  const handleGuest = () => {
    startGuestSession();
    toast.success("Signed in as Guest Analyst");
    router.push("/chat");
  };

  return (
    <AuthShell
      title="Welcome back"
      subtitle="Sign in to continue your research conversations."
      footer={
        <>
          New to Askit?{" "}
          <Link
            href="/register"
            className="font-medium text-champagne-300 underline decoration-champagne-500/40 underline-offset-4 hover:text-champagne-200"
          >
            Create an account
          </Link>
        </>
      }
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-200">
            {error}
          </div>
        )}

        <div>
          <label
            htmlFor="login-email"
            className="mb-1.5 block text-xs font-medium text-ivory-300"
          >
            Email address
          </label>
          <input
            id="login-email"
            type="email"
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@firm.com"
            className="w-full rounded-xl border border-white/[0.1] bg-obsidian-950/75 px-3.5 py-2.5 text-sm text-ivory-50 placeholder:text-ivory-500 transition focus:border-champagne-400/60 focus:outline-none focus:ring-2 focus:ring-champagne-500/15"
          />
        </div>

        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <label
              htmlFor="login-password"
              className="text-xs font-medium text-ivory-300"
            >
              Password
            </label>
          </div>
          <div className="relative">
            <input
              id="login-password"
              type={showPassword ? "text" : "password"}
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter your password"
              className="w-full rounded-xl border border-white/[0.1] bg-obsidian-950/75 px-3.5 py-2.5 pr-10 text-sm text-ivory-50 placeholder:text-ivory-500 transition focus:border-champagne-400/60 focus:outline-none focus:ring-2 focus:ring-champagne-500/15"
            />
            <button
              type="button"
              onClick={() => setShowPassword((v) => !v)}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-ivory-400 hover:text-ivory-100"
              aria-label={showPassword ? "Hide password" : "Show password"}
            >
              {showPassword ? (
                <EyeOff className="h-4 w-4" />
              ) : (
                <Eye className="h-4 w-4" />
              )}
            </button>
          </div>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl border border-champagne-400/50 bg-gradient-to-b from-champagne-300 to-champagne-500 py-2.5 text-sm font-semibold text-obsidian-950 shadow-glow transition hover:brightness-110 disabled:opacity-60"
        >
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <>
              Sign in
              <ArrowRight className="h-4 w-4" />
            </>
          )}
        </button>

        <div className="relative py-2">
          <div className="absolute inset-0 flex items-center">
            <div className="w-full border-t border-white/[0.07]" />
          </div>
          <div className="relative flex justify-center text-[11px] uppercase tracking-wider">
            <span className="bg-obsidian-850 px-2.5 text-ivory-500">or</span>
          </div>
        </div>

        <button
          type="button"
          onClick={handleGuest}
          className="w-full rounded-xl border border-white/[0.1] bg-white/[0.03] py-2.5 text-sm font-medium text-ivory-200 transition hover:border-white/[0.18] hover:bg-white/[0.06] hover:text-ivory-50"
        >
          Continue as Guest Analyst
        </button>
      </form>
    </AuthShell>
  );
}
