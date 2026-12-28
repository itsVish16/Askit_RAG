"use client";

import { ArrowUpRight, Clock, FileText, Layers, X } from "lucide-react";
import type { ChatMessage } from "@/lib/types";
import { cn, formatMs } from "@/lib/utils";

interface SourceInspectorProps {
  message: ChatMessage | null;
  activeKey: string | null;
  onClose: () => void;
}

const TIMING_STAGES: { key: string; label: string; color: string }[] = [
  { key: "route_ms", label: "Route", color: "bg-champagne-300" },
  { key: "stage1_ms", label: "Stage-1", color: "bg-champagne-400" },
  { key: "rerank_ms", label: "Rerank", color: "bg-champagne-500" },
  { key: "generate_ms", label: "Generate", color: "bg-champagne-600" },
];

export function SourceInspector({
  message,
  activeKey,
  onClose,
}: SourceInspectorProps) {
  const citations = message?.citations ?? [];
  const timings = message?.timingsMs ?? {};
  const totalMs =
    timings.total_ms ||
    TIMING_STAGES.reduce((acc, s) => acc + (timings[s.key] || 0), 0);

  return (
    <aside className="flex h-full w-full flex-col border-l border-white/[0.07] bg-obsidian-900/95 backdrop-blur-xl lg:w-[370px]">
      <div className="flex h-14 shrink-0 items-center justify-between border-b border-white/[0.07] px-4">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-champagne-400" />
          <span className="text-sm font-medium text-ivory-100">Sources</span>
          {citations.length > 0 && (
            <span className="rounded-full bg-champagne-500/15 px-2 py-0.5 font-mono text-[10px] text-champagne-300">
              {citations.length}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1.5 text-ivory-400 transition hover:bg-white/[0.06] hover:text-ivory-100"
          aria-label="Close inspector"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-4">
        {!message ? (
          <div className="flex h-full flex-col items-center justify-center px-6 text-center">
            <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl border border-white/[0.08] bg-white/[0.03]">
              <FileText className="h-5 w-5 text-ivory-400" />
            </div>
            <p className="text-sm font-medium text-ivory-200">
              No passage selected
            </p>
            <p className="mt-1 text-xs text-ivory-500">
              Click any citation badge to inspect its source passage.
            </p>
          </div>
        ) : (
          <div className="space-y-5">
            {/* Routed Docs */}
            {message.routedDocs && message.routedDocs.length > 0 && (
              <div>
                <div className="mb-2 text-[10px] font-medium uppercase tracking-[0.16em] text-ivory-500">
                  Routed Filings
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {message.routedDocs.map((doc) => (
                    <span
                      key={doc}
                      className="rounded-md border border-champagne-500/30 bg-champagne-500/10 px-2 py-0.5 font-mono text-[11px] text-champagne-300"
                    >
                      {doc}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Telemetry Breakdown */}
            {totalMs > 0 && (
              <div className="rounded-xl border border-white/[0.07] bg-obsidian-950/60 p-3.5">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-ivory-300">
                    <Clock className="h-3.5 w-3.5 text-champagne-400" />
                    Latency Breakdown
                  </span>
                  <span className="font-mono text-xs font-semibold text-ivory-50">
                    {formatMs(totalMs)}
                  </span>
                </div>
                <div className="mb-3 flex h-2 w-full overflow-hidden rounded-full bg-white/[0.06]">
                  {TIMING_STAGES.map((stage) => {
                    const val = timings[stage.key] || 0;
                    const pct = totalMs > 0 ? Math.max((val / totalMs) * 100, val > 0 ? 3 : 0) : 0;
                    if (pct === 0) return null;
                    return (
                      <div
                        key={stage.key}
                        className={cn("h-full transition-all", stage.color)}
                        style={{ width: `${pct}%` }}
                        title={`${stage.label}: ${formatMs(val)}`}
                      />
                    );
                  })}
                </div>
                <div className="grid grid-cols-2 gap-x-3 gap-y-1.5 text-[11px]">
                  {TIMING_STAGES.map((stage) => (
                    <div
                      key={stage.key}
                      className="flex items-center justify-between text-ivory-400"
                    >
                      <span className="inline-flex items-center gap-1.5">
                        <span className={cn("h-1.5 w-1.5 rounded-full", stage.color)} />
                        {stage.label}
                      </span>
                      <span className="font-mono text-ivory-200">
                        {formatMs(timings[stage.key])}
                      </span>
                    </div>
                  ))}
                </div>
                {message.usage && message.usage.total_tokens ? (
                  <div className="mt-2.5 flex items-center justify-between border-t border-white/[0.06] pt-2 text-[11px] text-ivory-400">
                    <span>Tokens (prompt / out)</span>
                    <span className="font-mono text-ivory-200">
                      {message.usage.prompt_tokens ?? 0} /{" "}
                      {message.usage.completion_tokens ?? 0}
                    </span>
                  </div>
                ) : null}
              </div>
            )}

            {/* Citation Passage Cards */}
            <div>
              <div className="mb-2.5">
                <span className="text-[10px] font-medium uppercase tracking-[0.16em] text-ivory-500">
                  Passages
                </span>
              </div>

              <div className="space-y-2.5">
                {citations.map((c) => {
                  const key = `${c.doc_name}:${c.page_number}`;
                  const isActive = activeKey === key;
                  const promoted =
                    c.biencoder_rank !== null && c.biencoder_rank > c.rank;
                  return (
                    <div
                      key={`${c.rank}-${key}`}
                      className={cn(
                        "rounded-xl border p-3.5 transition",
                        isActive
                          ? "border-champagne-400/70 bg-champagne-500/[0.08] shadow-glow"
                          : "border-white/[0.07] bg-obsidian-950/60 hover:border-white/[0.14]"
                      )}
                    >
                      <div className="mb-2 flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="truncate font-mono text-xs font-medium text-ivory-100">
                            {c.doc_name}
                          </div>
                          <div className="mt-0.5 flex items-center gap-2 text-[11px] text-ivory-400">
                            <span className="font-mono text-champagne-300">
                              page {c.page_number}
                            </span>
                            <span>·</span>
                            <span className="font-mono">
                              score {c.score.toFixed(3)}
                            </span>
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-1">
                          {promoted ? (
                            <span
                              className="inline-flex items-center gap-0.5 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300"
                              title="Promoted by Stage-2 reranker"
                            >
                              #{c.biencoder_rank}
                              <ArrowUpRight className="h-2.5 w-2.5" />#{c.rank}
                            </span>
                          ) : (
                            <span className="rounded-md bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-ivory-300">
                              #{c.rank}
                            </span>
                          )}
                        </div>
                      </div>

                      <p className="text-[12px] leading-relaxed text-ivory-300">
                        {c.snippet}
                        {c.snippet.length >= 275 ? "…" : ""}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
