"use client";

import { useEffect, useRef, useState } from "react";
import { SlidersHorizontal, Cpu, Cloud, Check } from "lucide-react";
import type { LLMProvider, PipelineSettings, RerankMode } from "@/lib/types";
import { cn } from "@/lib/utils";

interface PipelineSettingsPopoverProps {
  settings: PipelineSettings;
  onChange: (next: PipelineSettings) => void;
}

const RERANK_OPTIONS: { value: RerankMode; label: string; hint: string }[] = [
  { value: "fireworks", label: "Qwen3-Reranker-8B (Fireworks)", hint: "Fast cloud GPU · ~0.3s · 8B" },
  { value: "local_s2b", label: "Small-to-Big BGE + Blend", hint: "Best $0 local · 80.7% on 150 Qs" },
  { value: "local", label: "Local Cross-Encoder", hint: "$0 · single-pass BGE" },
  { value: "funnel", label: "Funnel (30→15→5)", hint: "Cloud LLM rerank" },
  { value: "listwise", label: "Listwise LLM", hint: "Single pass" },
  { value: "none", label: "None (Stage-1 only)", hint: "Fastest" },
];

export function PipelineSettingsPopover({
  settings,
  onChange,
}: PipelineSettingsPopoverProps) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleOutside(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setOpen(false);
      }
    }
    if (open) document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, [open]);

  const setProvider = (provider: LLMProvider) => onChange({ ...settings, provider });

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className={cn(
          "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition",
          open
            ? "border-champagne-500/50 bg-champagne-500/10 text-champagne-300"
            : "border-white/[0.08] bg-white/[0.03] text-ivory-300 hover:border-white/[0.16] hover:text-ivory-100"
        )}
        title="Model & retrieval settings"
      >
        <SlidersHorizontal className="h-3.5 w-3.5" />
        <span className="hidden sm:inline">Pipeline</span>
      </button>

      {open && (
        <div className="glass-panel absolute right-0 top-full z-40 mt-2 w-[296px] rounded-2xl p-4 shadow-luxe">
          <div className="mb-3">
            <span className="text-xs font-semibold tracking-wide text-ivory-100">
              Pipeline Settings
            </span>
          </div>

          {/* Provider toggle */}
          <div className="mb-4">
            <label className="mb-1.5 block text-[11px] text-ivory-400">
              LLM Provider
            </label>
            <div className="grid grid-cols-2 gap-1.5 rounded-xl border border-white/[0.07] bg-obsidian-950/70 p-1">
              <button
                type="button"
                onClick={() => setProvider("local")}
                className={cn(
                  "flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-medium transition",
                  settings.provider === "local"
                    ? "bg-champagne-500/20 text-champagne-300 ring-1 ring-champagne-500/40"
                    : "text-ivory-400 hover:text-ivory-100"
                )}
              >
                <Cpu className="h-3.5 w-3.5" />
                Local ($0)
              </button>
              <button
                type="button"
                onClick={() => setProvider("cloud")}
                className={cn(
                  "flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-medium transition",
                  settings.provider === "cloud"
                    ? "bg-champagne-500/20 text-champagne-300 ring-1 ring-champagne-500/40"
                    : "text-ivory-400 hover:text-ivory-100"
                )}
              >
                <Cloud className="h-3.5 w-3.5" />
                Nebius Cloud
              </button>
            </div>
          </div>

          {/* Reranker */}
          <div className="mb-4">
            <label className="mb-1.5 block text-[11px] text-ivory-400">
              Stage-2 Reranker
            </label>
            <div className="space-y-1">
              {RERANK_OPTIONS.map((opt) => {
                const active = settings.rerankMode === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => onChange({ ...settings, rerankMode: opt.value })}
                    className={cn(
                      "flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left transition",
                      active
                        ? "border-champagne-500/40 bg-champagne-500/10 text-ivory-50"
                        : "border-transparent bg-white/[0.02] text-ivory-300 hover:bg-white/[0.05]"
                    )}
                  >
                    <span>
                      <span className="block text-xs font-medium">{opt.label}</span>
                      <span className="block text-[10px] text-ivory-500">{opt.hint}</span>
                    </span>
                    {active && <Check className="h-3.5 w-3.5 text-champagne-400" />}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Toggles */}
          <div className="mb-4 grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() =>
                onChange({ ...settings, useTools: !settings.useTools })
              }
              className={cn(
                "col-span-2 rounded-lg border px-2.5 py-2 text-left text-xs transition",
                settings.useTools
                  ? "border-champagne-500/35 bg-champagne-500/10 text-champagne-300"
                  : "border-white/[0.07] bg-white/[0.02] text-ivory-400"
              )}
            >
              <div className="flex items-center justify-between font-medium">
                <span>Tool Calling (Search + Calculator)</span>
                <span className="font-mono text-[10px]">
                  {settings.useTools ? "ON" : "OFF"}
                </span>
              </div>
              <div className="text-[10px] opacity-75">
                {settings.useTools
                  ? "Skips DB on general Qs · parallel multi-company search · exact AST math"
                  : "Always runs deterministic single-pass search"}
              </div>
            </button>
            <button
              type="button"
              onClick={() =>
                onChange({ ...settings, useHybrid: !settings.useHybrid })
              }
              className={cn(
                "rounded-lg border px-2.5 py-2 text-left text-xs transition",
                settings.useHybrid
                  ? "border-champagne-500/35 bg-champagne-500/10 text-champagne-300"
                  : "border-white/[0.07] bg-white/[0.02] text-ivory-400"
              )}
            >
              <div className="font-medium">Hybrid RRF</div>
              <div className="text-[10px] opacity-75">
                {settings.useHybrid ? "Dense + BM25" : "Dense only"}
              </div>
            </button>
            <button
              type="button"
              onClick={() =>
                onChange({ ...settings, useAutoFilter: !settings.useAutoFilter })
              }
              className={cn(
                "rounded-lg border px-2.5 py-2 text-left text-xs transition",
                settings.useAutoFilter
                  ? "border-champagne-500/35 bg-champagne-500/10 text-champagne-300"
                  : "border-white/[0.07] bg-white/[0.02] text-ivory-400"
              )}
            >
              <div className="font-medium">Auto-Route</div>
              <div className="text-[10px] opacity-75">
                {settings.useAutoFilter ? "Company/Year" : "All filings"}
              </div>
            </button>
          </div>

          {/* Top-K & Pool-K sliders */}
          <div className="space-y-3 border-t border-white/[0.07] pt-3">
            <div>
              <div className="mb-1 flex justify-between text-[11px]">
                <span className="text-ivory-400">Final Passages (Top-K)</span>
                <span className="font-mono text-champagne-300">{settings.topK}</span>
              </div>
              <input
                type="range"
                min={1}
                max={15}
                value={settings.topK}
                onChange={(e) =>
                  onChange({ ...settings, topK: Number(e.target.value) })
                }
                className="h-1 w-full cursor-pointer appearance-none rounded-lg bg-white/10 accent-[#CFA962]"
              />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-[11px]">
                <span className="text-ivory-400">Candidate Pool (Pool-K)</span>
                <span className="font-mono text-champagne-300">{settings.poolK}</span>
              </div>
              <input
                type="range"
                min={10}
                max={60}
                step={5}
                value={settings.poolK}
                onChange={(e) =>
                  onChange({ ...settings, poolK: Number(e.target.value) })
                }
                className="h-1 w-full cursor-pointer appearance-none rounded-lg bg-white/10 accent-[#CFA962]"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
