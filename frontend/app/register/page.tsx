"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, Eye, EyeOff, Loader2 } from "lucide-react";
import { toast } from "sonner";
import { AuthShell } from "@/components/AuthShell";
import { registerUser } from "@/lib/auth";
import { cn } from "@/lib/utils";

function passwordScore(pw: string): number {
  let score = 0;
  if (pw.length >= 8) score++;
  if (/[A-Z]/.test(pw)) score++;
  if (/[0-9]/.test(pw)) score++;
  if (/[^A-Za-z0-9]/.test(pw)) score++;
  return score;
}

const STRENGTH_LABELS = ["Too short", "Weak", "Fair", "Good", "Strong"];

export default function RegisterPage() {
  const router = useRouter();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const strength = useMemo(() => passwordScore(password), [password]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    if (name.trim().length < 2) {
      setError("Please enter your full name.");
      return;
    }
    if (!email.includes("@")) {
      setError("Please enter a valid email address.");
      return;
    }
    if (password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    if (password !== confirm) {
      setError("Passwords do not match.");
      return;
    }

    setLoading(true);
    try {
      const user = await registerUser(name, email, password);
      toast.success(`Account created — welcome, ${user.name}`);
      router.push("/chat");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create account.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <AuthShell
      title="Create account"
      subtitle="Start querying filings with verifiable page-level citations."
      footer={
        <>
          Already have an account?{" "}
          <Link
            href="/login"
            className="font-medium text-champagne-300 underline decoration-champagne-500/40 underline-offset-4 hover:text-champagne-200"
          >
            Sign in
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
            htmlFor="reg-name"
            className="mb-1.5 block text-xs font-medium text-ivory-300"
          >
            Full name
          </label>
          <input
            id="reg-name"
            type="text"
            autoComplete="name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Alex Morgan"
            className="w-full rounded-xl border border-white/[0.1] bg-obsidian-950/75 px-3.5 py-2.5 text-sm text-ivory-50 placeholder:text-ivory-500 transition focus:border-champagne-400/60 focus:outline-none focus:ring-2 focus:ring-champagne-500/15"
          />
        </div>

        <div>
          <label
            htmlFor="reg-email"
            className="mb-1.5 block text-xs font-medium text-ivory-300"
          >
            Email address
          </label>
          <input
            id="reg-email"
            type="email"
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@firm.com"
            className="w-full rounded-xl border border-white/[0.1] bg-obsidian-950/75 px-3.5 py-2.5 text-sm text-ivory-50 placeholder:text-ivory-500 transition focus:border-champagne-400/60 focus:outline-none focus:ring-2 focus:ring-champagne-500/15"
          />
        </div>

        <div>
          <label
            htmlFor="reg-password"
            className="mb-1.5 block text-xs font-medium text-ivory-300"
          >
            Password
          </label>
          <div className="relative">
            <input
              id="reg-password"
              type={showPassword ? "text" : "password"}
              autoComplete="new-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="At least 8 characters"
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
          {password.length > 0 && (
            <div className="mt-2">
              <div className="flex gap-1">
                {[1, 2, 3, 4].map((lvl) => (
                  <div
                    key={lvl}
                    className={cn(
                      "h-1 flex-1 rounded-full transition-all",
                      strength >= lvl
                        ? strength >= 4
                          ? "bg-emerald-400"
                          : strength >= 3
                            ? "bg-champagne-400"
                            : "bg-amber-400"
                        : "bg-white/10"
                    )}
                  />
                ))}
              </div>
              <span className="mt-1 block text-[10px] text-ivory-400">
                Strength: {STRENGTH_LABELS[strength]}
              </span>
            </div>
          )}
        </div>

        <div>
          <label
            htmlFor="reg-confirm"
            className="mb-1.5 block text-xs font-medium text-ivory-300"
          >
            Confirm password
          </label>
          <input
            id="reg-confirm"
            type={showPassword ? "text" : "password"}
            autoComplete="new-password"
            value={confirm}
            onChange={(e) => setConfirm(e.target.value)}
            placeholder="Re-enter your password"
            className="w-full rounded-xl border border-white/[0.1] bg-obsidian-950/75 px-3.5 py-2.5 text-sm text-ivory-50 placeholder:text-ivory-500 transition focus:border-champagne-400/60 focus:outline-none focus:ring-2 focus:ring-champagne-500/15"
          />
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
              Create account
              <ArrowRight className="h-4 w-4" />
            </>
          )}
        </button>
      </form>
    </AuthShell>
  );
}
