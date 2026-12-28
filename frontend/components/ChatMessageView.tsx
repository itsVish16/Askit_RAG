"use client";

import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertTriangle,
  Check,
  Copy,
  FileSearch,
  Sparkles,
} from "lucide-react";
import { toast } from "sonner";
import type { ChatMessage } from "@/lib/types";
import { formatMs } from "@/lib/utils";

interface ChatMessageViewProps {
  message: ChatMessage;
  onInspect: (message: ChatMessage, activeKey?: string) => void;
}

const CITATION_REGEX = /\[([A-Za-z0-9._-]+),\s*(?:page\s*)?(\d+)\]/gi;

/** Convert [doc_name, page N] into clickable markdown links using a custom scheme. */
function linkifyCitations(text: string): string {
  return text.replace(CITATION_REGEX, (_, doc: string, page: string) => {
    return `[${doc} · p.${page}](#cite:${encodeURIComponent(doc)}:${page})`;
  });
}

export function ChatMessageView({ message, onInspect }: ChatMessageViewProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      toast.success("Copied to clipboard");
      setTimeout(() => setCopied(false), 1800);
    } catch {
      toast.error("Could not copy");
    }
  };

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-2xl rounded-tr-sm border border-champagne-500/25 bg-gradient-to-br from-champagne-500/[0.14] via-obsidian-800 to-obsidian-850 px-4 py-3 text-[14.5px] leading-relaxed text-ivory-50 shadow-sm sm:max-w-[74%]">
          {message.content}
        </div>
      </div>
    );
  }

  const enrichedContent = linkifyCitations(message.content);

  return (
    <div className="group flex items-start gap-3.5">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-champagne-500/35 bg-gradient-to-br from-champagne-400/20 to-obsidian-850 shadow-glow">
        <Sparkles className="h-3.5 w-3.5 text-champagne-300" />
      </div>

      <div className="min-w-0 flex-1">
        {message.error ? (
          <div className="rounded-xl border border-red-500/25 bg-red-500/[0.06] px-4 py-3 text-sm text-red-200">
            <div className="flex items-center gap-2 font-medium text-red-100">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-red-400" />
              <span>{message.error}</span>
            </div>
            {/token|unauthorized|sign in/i.test(message.error) && (
              <p className="mt-1 pl-5 text-xs text-red-200/75">
                Please sign out and sign in again to continue.
              </p>
            )}
          </div>
        ) : (
          <div className="askit-prose">
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                a({ href, children }) {
                  if (href?.startsWith("#cite:")) {
                    const raw = href.slice("#cite:".length);
                    const [encodedDoc, page] = raw.split(":");
                    const doc = decodeURIComponent(encodedDoc || "");
                    return (
                      <button
                        type="button"
                        onClick={() => onInspect(message, `${doc}:${page}`)}
                        className="mx-0.5 inline-flex items-center rounded-md border border-champagne-500/35 bg-champagne-500/10 px-1.5 py-0.5 align-baseline font-mono text-[11px] font-medium text-champagne-300 transition hover:border-champagne-400/70 hover:bg-champagne-500/20"
                      >
                        {children}
                      </button>
                    );
                  }
                  return (
                    <a
                      href={href}
                      target="_blank"
                      rel="noreferrer"
                      className="text-champagne-300 underline decoration-champagne-500/40 underline-offset-2 hover:text-champagne-200"
                    >
                      {children}
                    </a>
                  );
                },
              }}
            >
              {enrichedContent}
            </ReactMarkdown>
          </div>
        )}

        {/* Action & telemetry footer */}
        {!message.error && (
          <div className="mt-3.5 flex flex-wrap items-center gap-2 text-[11px] text-ivory-400">
            {message.citations && message.citations.length > 0 && (
              <button
                type="button"
                onClick={() => onInspect(message)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2.5 py-1 font-medium text-ivory-200 transition hover:border-champagne-500/40 hover:text-champagne-300"
              >
                <FileSearch className="h-3.5 w-3.5 text-champagne-400" />
                {message.citations.length} Sources
              </button>
            )}

            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1 rounded-lg border border-transparent px-2 py-1 text-ivory-400 transition hover:border-white/[0.08] hover:bg-white/[0.04] hover:text-ivory-100"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>

            {message.timingsMs?.total_ms !== undefined && (
              <span className="font-mono text-ivory-500">
                {formatMs(message.timingsMs.total_ms)}
              </span>
            )}

            {message.usage?.total_tokens ? (
              <span className="font-mono text-ivory-500">
                · {message.usage.total_tokens} tok
              </span>
            ) : null}
          </div>
        )}
      </div>
    </div>
  );
}
