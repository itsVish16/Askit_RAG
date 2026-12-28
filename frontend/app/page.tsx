"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Calculator,
  FileSearch,
  Lock,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import { BrandMark } from "@/components/BrandMark";
import { getSession, getToken } from "@/lib/auth";

// All metrics below come directly from saved backend/data/runs/full150-v3-k10.json
// and backend/data/runs/safety-eval.json (zero mixed runs).
const BENCHMARK_STATS = [
  { value: "80.7%", label: "Answer Correctness", sub: "121/150 · 84.4% unseen" },
  { value: "86.7%", label: "Hit@10 Retrieval", sub: "130/150 · 100% metrics" },
  { value: "96.0%", label: "Faithfulness", sub: "144/150 grounded" },
  { value: "100%", label: "Citation Validity", sub: "safety-eval · avg ratio" },
];

const FULL150_RUNS = [
  {
    id: "v1",
    label: "BGE-M3 + BGE rerank (top-5)",
    hit10: 79.3,
    corr: 71.3,
    faith: 96.7,
  },
  {
    id: "v2",
    label: "+ BM25 synonyms + S2B blend (top-5)",
    hit10: 86.7,
    corr: 70.7,
    faith: 96.7,
  },
  {
    id: "v3",
    label: "+ Multi-page context (top-10)",
    hit10: 86.7,
    corr: 80.7,
    faith: 96.0,
  },
];

const TYPE_BREAKDOWN = [
  { type: "Metrics-generated", hit10: "100%", corr: "88.0%", faith: "94.0%" },
  { type: "Domain-relevant", hit10: "82.0%", corr: "78.0%", faith: "94.0%" },
  { type: "Novel-generated", hit10: "78.0%", corr: "76.0%", faith: "100%" },
];

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Scope & Route",
    desc: "Mandatory owner_id ACL filter plus company and filing-year routing.",
  },
  {
    step: "02",
    title: "Hybrid Search",
    desc: "Qwen3-Embedding-8B (4096-d) fused with synonym-expanded BM25 via RRF.",
  },
  {
    step: "03",
    title: "Rerank",
    desc: "Fireworks Qwen3-Reranker-8B scores candidate pages in the cloud.",
  },
  {
    step: "04",
    title: "Compute",
    desc: "Bounded tool calls with an AST-safe calculator for exact arithmetic.",
  },
  {
    step: "05",
    title: "Stream & Cite",
    desc: "Live SSE tokens with inline page citations checked against context.",
  },
];

const CAPABILITIES = [
  {
    icon: FileSearch,
    title: "Verified Page Citations",
    body: "Every figure links to its filing and page snippet. Click any badge to inspect the exact passage.",
  },
  {
    icon: Lock,
    title: "General & Personal Modes",
    body: "Query 84 shared SEC filings or upload private PDFs isolated strictly to your account via owner_id metadata.",
  },
  {
    icon: Zap,
    title: "Real-Time Token Streaming",
    body: "SSE streams live planning, search status, tokens, and final citation telemetry as the answer is generated.",
  },
  {
    icon: Calculator,
    title: "AST-Safe Math Tool",
    body: "Growth rates, ratios, and differences run through a sandboxed arithmetic evaluator instead of mental LLM math.",
  },
  {
    icon: ShieldCheck,
    title: "Measured Safety",
    body: "Tested on adversarial suites: 9/10 (90%) unanswerable abstention, 4/5 (80%) prompt-injection defense, 100% valid citations.",
  },
  {
    icon: Activity,
    title: "Full Observability",
    body: "Self-hosted Langfuse traces every stage—planning, dense search, BM25, reranking, tool calls, and token usage.",
  },
];

export default function LandingPage() {
  const [signedIn, setSignedIn] = useState(false);

  useEffect(() => {
    const user = getSession();
    setSignedIn(Boolean(getToken() && user && user.id !== "guest"));
  }, []);

  return (
    <div className="relative min-h-screen bg-obsidian-950 text-ivory-100">
      <div className="pointer-events-none fixed inset-0 bg-hero-glow opacity-85" />
      <div className="pointer-events-none fixed inset-0 bg-arch-grid opacity-[0.18] [mask-image:radial-gradient(ellipse_at_top,black_30%,transparent_75%)]" />

      {/* Navbar */}
      <header className="sticky top-0 z-40 border-b border-white/[0.06] bg-obsidian-950/75 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
          <BrandMark href="/" size="md" />

          <nav className="hidden items-center gap-8 text-sm text-ivory-300 md:flex">
            <a href="#how-it-works" className="transition hover:text-ivory-50">
              How it works
            </a>
            <a href="#benchmarks" className="transition hover:text-ivory-50">
              Benchmarks
            </a>
            <a href="#features" className="transition hover:text-ivory-50">
              Features
            </a>
          </nav>

          <div className="flex items-center gap-3">
            {signedIn ? (
              <Link
                href="/chat"
                className="inline-flex items-center gap-1.5 rounded-lg border border-champagne-400/50 bg-gradient-to-b from-champagne-300 to-champagne-500 px-4 py-2 text-sm font-medium text-obsidian-950 shadow-glow transition hover:brightness-110"
              >
                Open workspace
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            ) : (
              <>
                <Link
                  href="/login"
                  className="rounded-lg px-3.5 py-2 text-sm text-ivory-200 transition hover:bg-white/[0.05] hover:text-ivory-50"
                >
                  Sign in
                </Link>
                <Link
                  href="/register"
                  className="inline-flex items-center gap-1.5 rounded-lg border border-champagne-400/50 bg-gradient-to-b from-champagne-300 to-champagne-500 px-4 py-2 text-sm font-medium text-obsidian-950 shadow-glow transition hover:brightness-110"
                >
                  Get started
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </>
            )}
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="relative z-10 mx-auto max-w-6xl px-6 pb-20 pt-20 sm:pt-28">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
          className="mx-auto max-w-3xl text-center"
        >
          <span className="inline-flex items-center gap-2 rounded-full border border-champagne-500/30 bg-champagne-500/[0.08] px-3.5 py-1 font-mono text-[11px] uppercase tracking-[0.16em] text-champagne-300">
            <span className="h-1.5 w-1.5 rounded-full bg-champagne-400" />
            FinanceBench · 150 Questions · 84 Filings
          </span>

          <h1 className="mt-7 font-serif text-5xl leading-[1.05] tracking-tight text-ivory-50 sm:text-7xl">
            Ask your documents.
            <br />
            <span className="italic text-champagne-300">Verify every figure.</span>
          </h1>

          <p className="mx-auto mt-6 max-w-xl text-base leading-relaxed text-ivory-300 sm:text-lg">
            A citation-backed RAG workspace for SEC filings and private PDFs,
            built with hybrid search, reranking, sandboxed math, and live token
            streaming.
          </p>

          <div className="mt-9 flex flex-wrap items-center justify-center gap-3.5">
            <Link
              href="/chat"
              className="inline-flex items-center gap-2 rounded-xl border border-champagne-400/50 bg-gradient-to-b from-champagne-300 to-champagne-500 px-6 py-3 text-sm font-semibold text-obsidian-950 shadow-glow transition hover:brightness-110"
            >
              Open workspace
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              href="/register"
              className="inline-flex items-center gap-2 rounded-xl border border-white/[0.12] bg-white/[0.03] px-6 py-3 text-sm font-medium text-ivory-100 transition hover:border-white/[0.22] hover:bg-white/[0.06]"
            >
              Create account
              <ArrowUpRight className="h-4 w-4 text-champagne-400" />
            </Link>
          </div>
        </motion.div>

        {/* Live-verified sample output preview */}
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.75, delay: 0.12, ease: [0.22, 1, 0.36, 1] }}
          className="glass-panel mx-auto mt-16 max-w-4xl overflow-hidden rounded-2xl shadow-luxe"
        >
          <div className="flex items-center justify-between border-b border-white/[0.07] bg-obsidian-950/60 px-4 py-2.5">
            <div className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
              <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
              <span className="h-2.5 w-2.5 rounded-full bg-champagne-400/60" />
            </div>
            <span className="font-mono text-[11px] text-ivory-400">
              Sample response · General mode
            </span>
            <span className="font-mono text-[10px] text-ivory-400">6.6s</span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12">
            <div className="space-y-4 p-6 lg:col-span-8">
              <div className="flex justify-end">
                <div className="rounded-2xl rounded-tr-sm border border-champagne-500/25 bg-champagne-500/[0.12] px-4 py-2.5 text-sm text-ivory-50">
                  What was 3M FY2018 capital expenditure in USD millions?
                </div>
              </div>

              <div className="flex items-start gap-3">
                <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-champagne-500/35 bg-champagne-500/15">
                  <Sparkles className="h-3.5 w-3.5 text-champagne-300" />
                </div>
                <p className="text-sm leading-relaxed text-ivory-200">
                  <strong className="text-ivory-50">
                    3M&apos;s FY2018 capital expenditure was $1,577 million
                  </strong>{" "}
                  (reported as purchases of property, plant and equipment of
                  $(1,577) million in the Consolidated Statement of Cash Flows){" "}
                  <span className="inline-flex items-center rounded border border-champagne-500/35 bg-champagne-500/10 px-1.5 py-0.5 font-mono text-[11px] text-champagne-300">
                    3M_2018_10K · p.59
                  </span>
                  . Also corroborated in the investing-activities table{" "}
                  <span className="inline-flex items-center rounded border border-champagne-500/35 bg-champagne-500/10 px-1.5 py-0.5 font-mono text-[11px] text-champagne-300">
                    3M_2018_10K · p.45
                  </span>
                  , up from $1,373 million in 2017.
                </p>
              </div>
            </div>

            <div className="border-t border-white/[0.07] bg-obsidian-900/70 p-5 lg:col-span-4 lg:border-l lg:border-t-0">
              <div className="mb-3 flex items-center justify-between text-[10px] font-mono uppercase tracking-[0.16em] text-ivory-400">
                <span>Sources</span>
                <span className="text-emerald-300">4/4 valid</span>
              </div>
              <div className="space-y-2">
                {[
                  { doc: "3M_2018_10K", page: "page 59", note: "Cash Flow Statement" },
                  { doc: "3M_2018_10K", page: "page 45", note: "Investing Activities" },
                  { doc: "3M_2018_10K", page: "page 48", note: "Free Cash Flow" },
                  { doc: "3M_2018_10K", page: "page 38", note: "Geographic CapEx" },
                ].map((s) => (
                  <div
                    key={s.page}
                    className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-obsidian-950/60 px-3 py-2 text-[11px]"
                  >
                    <span className="truncate font-mono text-ivory-200">{s.note}</span>
                    <span className="shrink-0 font-mono text-champagne-300">{s.page}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </motion.div>
      </section>

      {/* Single-run verified metrics strip */}
      <section className="relative z-10 border-y border-white/[0.06] bg-obsidian-900/50">
        <div className="mx-auto grid max-w-6xl grid-cols-2 divide-x divide-white/[0.06] px-6 md:grid-cols-4">
          {BENCHMARK_STATS.map((stat) => (
            <div key={stat.label} className="px-4 py-8 text-center sm:px-6">
              <div className="font-serif text-4xl tracking-tight text-ivory-50 sm:text-5xl">
                {stat.value}
              </div>
              <div className="mt-1.5 text-xs font-medium text-ivory-200">
                {stat.label}
              </div>
              <div className="mt-1 font-mono text-[11px] text-ivory-400">
                {stat.sub}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* How it works */}
      <section id="how-it-works" className="relative z-10 mx-auto max-w-6xl px-6 py-24">
        <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-champagne-400">
              How It Works
            </p>
            <h2 className="mt-2 font-serif text-4xl tracking-tight text-ivory-50 sm:text-5xl">
              Five stages from query to cited answer.
            </h2>
          </div>
          <span className="font-mono text-xs text-ivory-400">
            Qwen3-Embedding-8B · Qwen3-Reranker-8B · DeepSeek-V4.1-Flash
          </span>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-3 sm:grid-cols-5">
          {PIPELINE_STEPS.map((item) => (
            <div
              key={item.step}
              className="rounded-xl border border-white/[0.07] bg-obsidian-900/70 p-4"
            >
              <div className="font-mono text-[11px] text-champagne-400">
                {item.step}
              </div>
              <div className="mt-1.5 text-sm font-medium text-ivory-50">
                {item.title}
              </div>
              <div className="mt-1.5 text-xs leading-relaxed text-ivory-400">
                {item.desc}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Benchmarks (Full 150, single consistent corpus) */}
      <section id="benchmarks" className="relative z-10 mx-auto max-w-6xl px-6 pb-24">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-champagne-400">
              Benchmarks
            </p>
            <h2 className="mt-2 font-serif text-4xl tracking-tight text-ivory-50 sm:text-5xl">
              Full 150-question FinanceBench results.
            </h2>
          </div>
          <p className="max-w-sm text-sm text-ivory-400">
            All 84 open-source SEC filings (12,013 pages · 14,807 chunks · 60
            tuned / 90 unseen).
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="glass-panel rounded-2xl p-6 lg:col-span-7">
            <div className="mb-5 text-xs font-medium uppercase tracking-wider text-ivory-400">
              Iteration Comparison (n = 150)
            </div>
            <div className="space-y-5">
              {FULL150_RUNS.map((row) => (
                <div key={row.id} className="space-y-2">
                  <div className="flex items-center justify-between text-sm">
                    <div className="flex items-center gap-2.5">
                      <span className="rounded border border-white/[0.08] bg-white/[0.04] px-2 py-0.5 font-mono text-xs text-champagne-300">
                        {row.id}
                      </span>
                      <span className="text-ivory-200">{row.label}</span>
                    </div>
                    <span className="font-mono text-xs text-ivory-100">
                      {row.corr.toFixed(1)}% corr
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.06]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-champagne-600 via-champagne-400 to-champagne-300"
                      style={{ width: `${row.corr}%` }}
                    />
                  </div>
                  <div className="flex gap-4 font-mono text-[11px] text-ivory-500">
                    <span>Hit@10: {row.hit10.toFixed(1)}%</span>
                    <span>Faithfulness: {row.faith.toFixed(1)}%</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="glass-panel rounded-2xl p-6 lg:col-span-5">
            <div className="mb-5 text-xs font-medium uppercase tracking-wider text-ivory-400">
              v3 Breakdown by Question Type
            </div>
            <table className="w-full text-left text-xs">
              <thead className="border-b border-white/[0.08] font-mono text-[10px] uppercase text-ivory-500">
                <tr>
                  <th className="pb-2.5 font-medium">Type (n=50)</th>
                  <th className="pb-2.5 text-right font-medium">Hit@10</th>
                  <th className="pb-2.5 text-right font-medium">Corr.</th>
                  <th className="pb-2.5 text-right font-medium">Faith.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06] font-mono">
                {TYPE_BREAKDOWN.map((r) => (
                  <tr key={r.type} className="text-ivory-200">
                    <td className="py-3 font-sans text-xs text-ivory-200">
                      {r.type}
                    </td>
                    <td className="py-3 text-right text-champagne-300">{r.hit10}</td>
                    <td className="py-3 text-right">{r.corr}</td>
                    <td className="py-3 text-right text-ivory-400">{r.faith}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-5 border-t border-white/[0.06] pt-4 text-[11px] leading-relaxed text-ivory-500">
              Saved benchmark runs (v1–v3) used{" "}
              <span className="font-mono text-ivory-400">BAAI/bge-m3</span> +{" "}
              <span className="font-mono text-ivory-400">bge-reranker-v2-m3</span>{" "}
              + DeepSeek-V4.1-Flash. The live workspace now uses{" "}
              <span className="font-mono text-ivory-400">Qwen3-Embedding-8B</span>{" "}
              + <span className="font-mono text-ivory-400">Qwen3-Reranker-8B</span>
              ; a fresh 150-question re-eval on the API stack has not been run yet.
            </p>
          </div>
        </div>
      </section>

      {/* Features */}
      <section id="features" className="relative z-10 mx-auto max-w-6xl px-6 pb-24">
        <div className="mb-10">
          <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-champagne-400">
            Capabilities
          </p>
          <h2 className="mt-2 font-serif text-4xl tracking-tight text-ivory-50 sm:text-5xl">
            Built to be audited, not guessed.
          </h2>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {CAPABILITIES.map((cap) => {
            const Icon = cap.icon;
            return (
              <div
                key={cap.title}
                className="rounded-2xl border border-white/[0.07] bg-obsidian-900/70 p-6 transition hover:border-champagne-500/35 hover:bg-obsidian-850"
              >
                <div className="mb-4 flex h-9 w-9 items-center justify-center rounded-xl border border-champagne-500/30 bg-champagne-500/10 text-champagne-300">
                  <Icon className="h-4 w-4" />
                </div>
                <h3 className="text-base font-medium text-ivory-50">
                  {cap.title}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-ivory-400">
                  {cap.body}
                </p>
              </div>
            );
          })}
        </div>
      </section>

      {/* CTA */}
      <section className="relative z-10 mx-auto max-w-6xl px-6 pb-20">
        <div className="rounded-3xl border border-champagne-500/25 bg-gradient-to-br from-champagne-500/[0.10] via-obsidian-900 to-obsidian-950 px-8 py-14 text-center shadow-luxe">
          <h2 className="font-serif text-4xl tracking-tight text-ivory-50 sm:text-5xl">
            Try it on your own filings.
          </h2>
          <p className="mx-auto mt-3 max-w-md text-sm text-ivory-300">
            Explore the 84 indexed SEC filings or upload a private PDF to query
            with inline citations.
          </p>
          <div className="mt-8 flex flex-wrap justify-center gap-3">
            <Link
              href="/chat"
              className="inline-flex items-center gap-2 rounded-xl border border-champagne-400/50 bg-gradient-to-b from-champagne-300 to-champagne-500 px-6 py-3 text-sm font-semibold text-obsidian-950 shadow-glow transition hover:brightness-110"
            >
              Open workspace
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              href="/register"
              className="inline-flex items-center gap-2 rounded-xl border border-white/[0.12] bg-white/[0.04] px-6 py-3 text-sm font-medium text-ivory-100 transition hover:bg-white/[0.08]"
            >
              Create account
            </Link>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="relative z-10 border-t border-white/[0.06] py-8">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-6 text-xs text-ivory-500 sm:flex-row">
          <BrandMark href="/" size="sm" />
          <p>Askit RAG · FastAPI · Qdrant · Qwen3 · Next.js</p>
          <div className="flex gap-5">
            <Link href="/login" className="hover:text-ivory-200">
              Sign in
            </Link>
            <Link href="/register" className="hover:text-ivory-200">
              Register
            </Link>
            <Link href="/chat" className="hover:text-ivory-200">
              Workspace
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
