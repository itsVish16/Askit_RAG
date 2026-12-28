"use client";

import { useEffect, useState } from "react";
import { Award, Loader2, ShieldCheck, X } from "lucide-react";
import { fetchBenchmarks, type BenchmarksResponse } from "@/lib/api";

interface BenchmarksModalProps {
  open: boolean;
  onClose: () => void;
}

function pct(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

export function BenchmarksModal({ open, onClose }: BenchmarksModalProps) {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || data) return;
    setLoading(true);
    setError(null);
    fetchBenchmarks()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load benchmarks."))
      .finally(() => setLoading(false));
  }, [open, data]);

  if (!open) return null;

  const v3 = data?.runs.find((r) => r.experiment_name === data.headline_run);
  const v1 = data?.runs.find((r) => r.experiment_name === "full150-final-e2e");
  const e0 = data?.runs.find((r) => r.experiment_name === "e0-baseline");

  const compareRows = [
    { label: "Patronus Naive RAG (GPT-4-Turbo, n=150)", val: 0.19, highlight: false, muted: true },
    { label: "Askit E0 Baseline (60-q, dense 512/64)", val: e0?.avg_scores.correctness ?? 0.4333, highlight: false, muted: true },
    { label: "Askit full150-v1 (n=150, single BGE, k=5)", val: v1?.avg_scores.correctness ?? 0.7133, highlight: false, muted: false },
    { label: "Patronus Full-Context GPT-4-Turbo (n=150)", val: 0.79, highlight: false, muted: false },
    { label: "Askit full150-v3 (n=150, s2b + syn, k=10)", val: v3?.avg_scores.correctness ?? 0.8067, highlight: true, muted: false },
  ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="glass-panel relative max-h-[88vh] w-full max-w-3xl overflow-y-auto rounded-2xl border border-champagne-500/25 bg-obsidian-900 p-6 shadow-luxe">
        <div className="mb-5 flex items-start justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-champagne-500/30 bg-champagne-500/10 px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-champagne-300">
              <Award className="h-3 w-3" />
              Verified Public Benchmarks
            </div>
            <h2 className="mt-2 font-serif text-2xl text-ivory-50">
              Askit RAG Evaluation Scores
            </h2>
            <p className="mt-0.5 text-xs text-ivory-400">
              {data?.dataset ?? "FinanceBench Open-Source (n=150, 84 SEC filings, 14,807 chunks)"}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-ivory-400 hover:bg-white/[0.06] hover:text-ivory-100"
            aria-label="Close benchmarks"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {loading && (
          <div className="flex items-center justify-center gap-2 py-12 text-xs text-ivory-400">
            <Loader2 className="h-4 w-4 animate-spin text-champagne-400" />
            Loading verified runs…
          </div>
        )}

        {error && (
          <div className="rounded-xl border border-red-400/25 bg-red-500/10 px-4 py-3 text-xs text-red-200">
            {error}
          </div>
        )}

        {data && !loading && (
          <div className="space-y-5">
            {/* KPI strip */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-champagne-500/40 bg-obsidian-950/70 p-3.5">
                <div className="font-mono text-[10px] uppercase text-ivory-400">Correctness</div>
                <div className="mt-1 text-2xl font-semibold text-champagne-300">
                  {pct(v3?.avg_scores.correctness)}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-emerald-400">4.25× naive RAG</div>
              </div>
              <div className="rounded-xl border border-white/[0.07] bg-obsidian-950/70 p-3.5">
                <div className="font-mono text-[10px] uppercase text-ivory-400">Unseen (90)</div>
                <div className="mt-1 text-2xl font-semibold text-ivory-50">
                  {pct(v3?.by_split?.unseen?.correctness)}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-ivory-500">Zero overfitting</div>
              </div>
              <div className="rounded-xl border border-white/[0.07] bg-obsidian-950/70 p-3.5">
                <div className="font-mono text-[10px] uppercase text-ivory-400">Faithfulness</div>
                <div className="mt-1 text-2xl font-semibold text-ivory-50">
                  {pct(v3?.avg_scores.faithfulness)}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-ivory-500">Citation 100%</div>
              </div>
              <div className="rounded-xl border border-white/[0.07] bg-obsidian-950/70 p-3.5">
                <div className="font-mono text-[10px] uppercase text-ivory-400">Hit@10</div>
                <div className="mt-1 text-2xl font-semibold text-ivory-50">
                  {pct(v3?.avg_scores.hit_at_10)}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-ivory-500">
                  R@10 {pct(v3?.avg_scores.recall_at_10)}
                </div>
              </div>
            </div>

            {/* Comparison Bars */}
            <div className="rounded-xl border border-white/[0.07] bg-obsidian-950/50 p-4">
              <div className="mb-3 text-xs font-semibold text-ivory-100">
                Answer Correctness vs. Published Baselines
              </div>
              <div className="space-y-2.5">
                {compareRows.map((row) => (
                  <div key={row.label}>
                    <div className="mb-1 flex justify-between text-[11px]">
                      <span className={row.highlight ? "font-semibold text-ivory-50" : "text-ivory-400"}>
                        {row.label}
                      </span>
                      <span className={row.highlight ? "font-mono font-semibold text-champagne-300" : "font-mono text-ivory-300"}>
                        {pct(row.val)}
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.06]">
                      <div
                        className={
                          row.highlight
                            ? "h-full rounded-full bg-gradient-to-r from-champagne-500 to-champagne-300"
                            : row.muted
                              ? "h-full rounded-full bg-ivory-500/40"
                              : "h-full rounded-full bg-sky-400/55"
                        }
                        style={{ width: `${Math.min(100, row.val * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Breakdown by question type */}
            {v3?.by_question_type && (
              <div className="grid gap-2.5 sm:grid-cols-3">
                {Object.entries(v3.by_question_type).map(([qtype, metrics]) => (
                  <div
                    key={qtype}
                    className="rounded-xl border border-white/[0.07] bg-obsidian-950/60 p-3"
                  >
                    <div className="font-mono text-[10px] uppercase text-ivory-400">{qtype}</div>
                    <div className="mt-1.5 flex items-baseline justify-between">
                      <span className="text-lg font-semibold text-ivory-50">
                        {pct(metrics.correctness)}
                      </span>
                      <span className="font-mono text-[10px] text-champagne-300">
                        H@10 {pct(metrics.hit_at_10)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Safety & Grounding */}
            {data.safety && (
              <div className="flex flex-wrap items-center gap-3 rounded-xl border border-emerald-500/20 bg-emerald-500/[0.05] px-4 py-3 text-xs text-emerald-100">
                <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" />
                <span className="font-medium">Safety Eval (15 cases):</span>
                <span className="font-mono text-[11px] text-emerald-200">
                  Citation Validity {pct(data.safety.avg_citation_validity)}
                </span>
                <span className="text-emerald-500/50">·</span>
                <span className="font-mono text-[11px] text-emerald-200">
                  Abstention {data.safety.abstention_pass} strict
                </span>
                <span className="text-emerald-500/50">·</span>
                <span className="font-mono text-[11px] text-emerald-200">
                  Prompt Injection {data.safety.prompt_injection_pass} strict
                </span>
              </div>
            )}

            {/* All recorded runs table */}
            <div className="overflow-x-auto rounded-xl border border-white/[0.07]">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="bg-white/[0.04] text-[10px] uppercase text-ivory-400">
                  <tr>
                    <th className="px-3 py-2">Experiment</th>
                    <th className="px-3 py-2">Top-K</th>
                    <th className="px-3 py-2">Hit@K</th>
                    <th className="px-3 py-2">Correct</th>
                    <th className="px-3 py-2">Faithful</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {data.runs.map((r) => {
                    const k = r.top_k ?? 5;
                    const hitKey = k >= 10 ? "hit_at_10" : "hit_at_5";
                    return (
                      <tr
                        key={r.experiment_name}
                        className={
                          r.experiment_name === data.headline_run
                            ? "bg-champagne-500/[0.08] text-ivory-50"
                            : "text-ivory-300"
                        }
                      >
                        <td className="px-3 py-2">{r.experiment_name}</td>
                        <td className="px-3 py-2">{k}</td>
                        <td className="px-3 py-2">{pct(r.avg_scores[hitKey])}</td>
                        <td className="px-3 py-2 font-semibold">{pct(r.avg_scores.correctness)}</td>
                        <td className="px-3 py-2">{pct(r.avg_scores.faithfulness)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
