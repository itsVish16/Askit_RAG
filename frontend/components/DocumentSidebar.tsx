"use client";

import { useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  FileText,
  Globe,
  Loader2,
  Lock,
  LogOut,
  MessageSquare,
  Plus,
  Search,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { BrandMark } from "./BrandMark";
import type { AskitUser } from "@/lib/auth";
import type { ChatSession, DocumentInfo, ReadyStatus, SearchScope } from "@/lib/types";
import { cn, initials } from "@/lib/utils";

interface DocumentSidebarProps {
  user: AskitUser | null;
  sessions: ChatSession[];
  activeSessionId: string;
  documents: DocumentInfo[];
  docsLoading: boolean;
  uploading: boolean;
  readyStatus: ReadyStatus | null;
  backendOnline: boolean;
  selectedDoc: string | null;
  searchScope: SearchScope;
  onNewChat: () => void;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
  onSelectDocFilter: (docName: string | null) => void;
  onUploadPdf: (file: File) => void;
  onDeleteDoc: (docName: string) => void;
  onSignOut: () => void;
  onCloseMobile?: () => void;
}

export function DocumentSidebar({
  user,
  sessions,
  activeSessionId,
  documents,
  docsLoading,
  uploading,
  readyStatus,
  backendOnline,
  selectedDoc,
  searchScope,
  onNewChat,
  onSelectSession,
  onDeleteSession,
  onSelectDocFilter,
  onUploadPdf,
  onDeleteDoc,
  onSignOut,
  onCloseMobile,
}: DocumentSidebarProps) {
  const [tab, setTab] = useState<"chats" | "docs">("docs");
  const [query, setQuery] = useState("");
  const [showShared, setShowShared] = useState(true);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const isSignedIn = Boolean(user && user.id !== "guest");
  const qLower = query.toLowerCase();

  const filteredSessions = sessions.filter((s) =>
    s.title.toLowerCase().includes(qLower)
  );
  const myDocs = documents.filter(
    (d) => d.scope === "private" && d.doc_name.toLowerCase().includes(qLower)
  );
  const sharedDocs = documents.filter(
    (d) => d.scope !== "private" && d.doc_name.toLowerCase().includes(qLower)
  );

  return (
    <aside className="flex h-full w-[284px] shrink-0 flex-col border-r border-white/[0.07] bg-obsidian-900">
      {/* Header */}
      <div className="flex h-14 items-center justify-between px-4">
        <BrandMark href="/chat" size="sm" />
        <div className="flex items-center gap-1">
          {onCloseMobile && (
            <button
              type="button"
              onClick={onCloseMobile}
              className="rounded-lg p-1.5 text-ivory-400 hover:bg-white/[0.06] hover:text-ivory-100 lg:hidden"
              aria-label="Close sidebar"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {/* New chat CTA */}
      <div className="px-3 pb-3">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center justify-between rounded-xl border border-champagne-500/30 bg-gradient-to-r from-champagne-500/15 to-champagne-500/[0.06] px-3.5 py-2.5 text-sm font-medium text-ivory-50 transition hover:border-champagne-400/55 hover:from-champagne-500/20"
        >
          <span className="inline-flex items-center gap-2">
            <Plus className="h-4 w-4 text-champagne-300" />
            New chat
          </span>
          <kbd className="rounded border border-white/10 bg-black/30 px-1.5 py-0.5 font-mono text-[10px] text-ivory-400">
            ⌘K
          </kbd>
        </button>
      </div>

      {/* Segmented primary tabs */}
      <div className="px-3 pb-2.5">
        <div className="grid grid-cols-2 gap-1 rounded-lg border border-white/[0.06] bg-obsidian-950/70 p-0.5 text-xs">
          <button
            type="button"
            onClick={() => {
              setTab("chats");
              setQuery("");
            }}
            className={cn(
              "inline-flex items-center justify-center gap-1.5 rounded-md py-1.5 font-medium transition",
              tab === "chats"
                ? "bg-white/[0.08] text-ivory-50"
                : "text-ivory-400 hover:text-ivory-200"
            )}
          >
            <MessageSquare className="h-3.5 w-3.5" />
            Chats
          </button>
          <button
            type="button"
            onClick={() => {
              setTab("docs");
              setQuery("");
            }}
            className={cn(
              "inline-flex items-center justify-center gap-1.5 rounded-md py-1.5 font-medium transition",
              tab === "docs"
                ? "bg-white/[0.08] text-ivory-50"
                : "text-ivory-400 hover:text-ivory-200"
            )}
          >
            <FileText className="h-3.5 w-3.5" />
            Library
            <span className="font-mono text-[10px] text-champagne-400">
              {documents.length}
            </span>
          </button>
        </div>
      </div>

      {/* Search */}
      <div className="px-3 pb-2">
        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ivory-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={tab === "chats" ? "Search chats…" : "Filter filings…"}
            className="w-full rounded-lg border border-white/[0.06] bg-obsidian-950/60 py-1.5 pl-8 pr-2.5 text-xs text-ivory-100 placeholder:text-ivory-500 focus:border-champagne-500/40 focus:outline-none"
          />
        </div>
      </div>

      {/* List content */}
      <div className="flex-1 overflow-y-auto px-2 py-1">
        {tab === "chats" ? (
          filteredSessions.length === 0 ? (
            <p className="px-3 py-6 text-center text-xs text-ivory-500">
              No conversations yet.
            </p>
          ) : (
            <div className="space-y-0.5">
              {filteredSessions.map((s) => {
                const active = s.id === activeSessionId;
                return (
                  <div
                    key={s.id}
                    className={cn(
                      "group flex items-center gap-1 rounded-lg px-2.5 py-2 text-xs transition",
                      active
                        ? "bg-white/[0.07] text-ivory-50"
                        : "text-ivory-300 hover:bg-white/[0.04] hover:text-ivory-100"
                    )}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectSession(s.id)}
                      className="min-w-0 flex-1 truncate text-left"
                    >
                      {s.title}
                    </button>
                    {sessions.length > 1 && (
                      <button
                        type="button"
                        onClick={() => onDeleteSession(s.id)}
                        className="rounded p-1 text-ivory-500 opacity-0 transition hover:bg-white/[0.08] hover:text-red-300 group-hover:opacity-100"
                        aria-label="Delete chat"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )
        ) : (
          <div className="space-y-3 px-1">
            {/* Hidden file input (Personal mode + signed-in only) */}
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onUploadPdf(f);
                e.target.value = "";
              }}
            />

            {/* Upload button only in Personal mode for signed-in users */}
            {searchScope === "mine" && isSignedIn && (
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-dashed border-champagne-500/30 bg-champagne-500/[0.04] px-3 py-2 text-xs font-medium text-champagne-300 transition hover:border-champagne-400/55 hover:bg-champagne-500/10 disabled:opacity-50"
              >
                {uploading ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Upload className="h-3.5 w-3.5" />
                )}
                {uploading ? "Ingesting…" : "Upload PDF"}
              </button>
            )}

            {/* Section 1: Private */}
            <div>
              <div className="mb-1 flex items-center justify-between px-1.5">
                <span className="inline-flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-champagne-300/90">
                  <Lock className="h-3 w-3" />
                  Private
                </span>
                <span className="font-mono text-[10px] text-champagne-300/80">
                  {myDocs.length}
                </span>
              </div>

              {docsLoading ? (
                <div className="px-2 py-2 text-[11px] text-ivory-500">Loading…</div>
              ) : myDocs.length === 0 ? (
                <p className="px-2 py-1.5 text-[11px] text-ivory-500">
                  {isSignedIn ? "No private PDFs yet." : "Sign in to upload PDFs."}
                </p>
              ) : (
                <div className="space-y-0.5">
                  {myDocs.map((d) => {
                    const active = selectedDoc === d.doc_name;
                    return (
                      <div
                        key={d.doc_name}
                        className={cn(
                          "group flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-[11px] transition",
                          active
                            ? "border-champagne-500/40 bg-champagne-500/15 text-champagne-200"
                            : "border-champagne-500/10 bg-champagne-500/[0.03] text-ivory-200 hover:bg-champagne-500/[0.08]"
                        )}
                      >
                        <Lock className="h-3 w-3 shrink-0 text-champagne-400/80" />
                        <button
                          type="button"
                          onClick={() => onSelectDocFilter(active ? null : d.doc_name)}
                          className="min-w-0 flex-1 truncate text-left font-mono"
                          title={d.doc_name}
                        >
                          {d.doc_name}
                        </button>
                        <span className="shrink-0 font-mono text-[10px] text-ivory-500 group-hover:hidden">
                          {d.chunk_count}
                        </span>
                        <button
                          type="button"
                          onClick={() => onDeleteDoc(d.doc_name)}
                          className="hidden shrink-0 rounded p-0.5 text-ivory-500 hover:text-red-300 group-hover:block"
                          aria-label={`Delete ${d.doc_name}`}
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Section 2: Shared SEC (collapsible) */}
            <div>
              <button
                type="button"
                onClick={() => setShowShared((s) => !s)}
                className="mb-1 flex w-full items-center justify-between rounded px-1.5 py-0.5 hover:bg-white/[0.04]"
              >
                <span className="inline-flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-ivory-400">
                  {showShared ? (
                    <ChevronDown className="h-3 w-3" />
                  ) : (
                    <ChevronRight className="h-3 w-3" />
                  )}
                  <Globe className="h-3 w-3" />
                  Shared SEC
                </span>
                <span className="font-mono text-[10px] text-ivory-500">
                  {sharedDocs.length}
                </span>
              </button>

              {showShared &&
                (sharedDocs.length === 0 ? (
                  <p className="px-2 py-1.5 text-[11px] text-ivory-500">
                    {backendOnline ? "No matching filings." : "Backend offline."}
                  </p>
                ) : (
                  <div className="space-y-0.5">
                    {sharedDocs.map((d) => {
                      const active = selectedDoc === d.doc_name;
                      return (
                        <div
                          key={d.doc_name}
                          className={cn(
                            "group flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-[11px] transition",
                            active
                              ? "bg-white/[0.10] text-ivory-50"
                              : "text-ivory-300 hover:bg-white/[0.04]"
                          )}
                        >
                          <button
                            type="button"
                            onClick={() => onSelectDocFilter(active ? null : d.doc_name)}
                            className="min-w-0 flex-1 truncate text-left font-mono"
                            title={d.doc_name}
                          >
                            {d.doc_name}
                          </button>
                          <span className="shrink-0 font-mono text-[10px] text-ivory-500">
                            {d.chunk_count}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                ))}
            </div>
          </div>
        )}
      </div>

      {/* User profile footer */}
      <div className="flex items-center justify-between border-t border-white/[0.07] px-3.5 py-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="relative flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-champagne-500/35 bg-champagne-500/15 font-mono text-xs font-medium text-champagne-300">
            {initials(user?.name, user?.email)}
            <span
              className={cn(
                "absolute -bottom-0.5 -right-0.5 h-2.5 w-2.5 rounded-full border-2 border-obsidian-900",
                readyStatus
                  ? "bg-emerald-400"
                  : backendOnline
                    ? "bg-amber-400"
                    : "bg-red-400"
              )}
              title={
                readyStatus
                  ? "System ready"
                  : backendOnline
                    ? "Database unavailable"
                    : "Backend offline"
              }
            />
          </div>
          <div className="min-w-0">
            <div className="truncate text-xs font-medium text-ivory-100">
              {user?.name || "Guest"}
            </div>
            <div className="truncate text-[10px] text-ivory-500">
              {user?.email || "Not signed in"}
            </div>
          </div>
        </div>
        <button
          type="button"
          onClick={onSignOut}
          className="rounded-lg p-1.5 text-ivory-400 transition hover:bg-white/[0.06] hover:text-ivory-100"
          title={isSignedIn ? "Sign out" : "Sign in"}
          aria-label="Sign out"
        >
          <LogOut className="h-3.5 w-3.5" />
        </button>
      </div>
    </aside>
  );
}
