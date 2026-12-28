"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { ArrowLeft, CheckCircle2, Sparkles } from "lucide-react";
import { BrandMark } from "./BrandMark";

interface AuthShellProps {
  title: string;
  subtitle: string;
  children: React.ReactNode;
  footer: React.ReactNode;
}

const HIGHLIGHTS = [
  { metric: "95.0%", label: "Hit@5 across 2,496 SEC pages" },
  { metric: "0.837", label: "MRR@5 with funnel reranking" },
  { metric: "97.4%", label: "Faithfulness on E7 tables*" },
];

export function AuthShell({ title, subtitle, children, footer }: AuthShellProps) {
  return (
    <div className="relative flex min-h-screen bg-obsidian-950 text-ivory-100">
      {/* Left luxury editorial showcase */}
      <aside className="relative hidden w-[46%] flex-col justify-between overflow-hidden border-r border-white/[0.06] bg-obsidian-900 p-12 lg:flex">
        <div className="pointer-events-none absolute inset-0 bg-hero-glow opacity-90" />
        <div className="pointer-events-none absolute inset-0 bg-arch-grid opacity-30 [mask-image:radial-gradient(ellipse_at_center,black_40%,transparent_80%)]" />

        <div className="relative z-10 flex items-center justify-between">
          <BrandMark href="/" size="lg" />
          <span className="inline-flex items-center gap-1.5 rounded-full border border-champagne-500/30 bg-champagne-500/10 px-3 py-1 font-mono text-[11px] uppercase tracking-wider text-champagne-300">
            <Sparkles className="h-3 w-3" />
            Verified RAG
          </span>
        </div>

        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
          className="relative z-10 my-auto max-w-md py-12"
        >
          <p className="mb-4 font-mono text-xs uppercase tracking-[0.22em] text-champagne-400">
            Document Intelligence Workspace
          </p>
          <h2 className="font-serif text-5xl leading-[1.06] tracking-tight text-ivory-50">
            Every claim traced to the{" "}
            <span className="italic text-champagne-300">exact page</span>.
          </h2>
          <p className="mt-5 text-[15px] leading-relaxed text-ivory-300">
            Query dense 10-K filings, quarterly statements, and technical reports
            with hybrid dense + sparse retrieval, cross-encoder reranking, and
            verifiable citations.
          </p>

          <div className="mt-10 grid grid-cols-3 gap-3">
            {HIGHLIGHTS.map((item) => (
              <div
                key={item.label}
                className="rounded-xl border border-white/[0.07] bg-white/[0.025] p-3.5"
              >
                <div className="font-mono text-xl font-semibold text-champagne-300">
                  {item.metric}
                </div>
                <div className="mt-1 text-[11px] leading-snug text-ivory-400">
                  {item.label}
                </div>
              </div>
            ))}
          </div>

          <div className="mt-8 space-y-2.5 text-sm text-ivory-300">
            <div className="flex items-center gap-2.5">
              <CheckCircle2 className="h-4 w-4 text-champagne-400" />
              <span>Local ($0) & Cloud (Nebius) dual-provider switching</span>
            </div>
            <div className="flex items-center gap-2.5">
              <CheckCircle2 className="h-4 w-4 text-champagne-400" />
              <span>Live per-stage latency telemetry & citation inspector</span>
            </div>
          </div>
        </motion.div>

        <div className="relative z-10 text-xs text-ivory-500">
          * E7 checkpoint (38/60 verified FinanceBench questions, pymupdf4llm Markdown tables).
        </div>
      </aside>

      {/* Right clean auth surface */}
      <main className="relative flex flex-1 flex-col items-center justify-center px-6 py-12 sm:px-10">
        <div className="pointer-events-none absolute inset-0 bg-hero-glow opacity-50 lg:hidden" />

        <div className="absolute left-6 top-6 flex items-center gap-4 lg:left-10 lg:top-8">
          <Link
            href="/"
            className="inline-flex items-center gap-1.5 text-xs text-ivory-400 transition hover:text-ivory-100"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to home
          </Link>
        </div>

        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
          className="relative z-10 w-full max-w-[420px]"
        >
          <div className="mb-8 flex justify-center lg:hidden">
            <BrandMark href="/" size="lg" />
          </div>

          <div className="glass-panel rounded-2xl p-8 shadow-luxe sm:p-9">
            <div className="mb-7">
              <h1 className="font-serif text-[2.15rem] leading-tight tracking-tight text-ivory-50">
                {title}
              </h1>
              <p className="mt-1.5 text-sm text-ivory-400">{subtitle}</p>
            </div>

            {children}

            <div className="mt-6 border-t border-white/[0.07] pt-5 text-center text-sm text-ivory-400">
              {footer}
            </div>
          </div>

          <p className="mt-5 text-center text-[11px] leading-relaxed text-ivory-500">
            Secured with bcrypt password hashing and HS256 JWT tokens backed by
            FastAPI &amp; SQLite (WAL mode).
          </p>
        </motion.div>
      </main>
    </div>
  );
}
