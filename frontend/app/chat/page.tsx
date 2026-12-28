"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowUp,
  Award,
  FileText,
  Globe,
  Layers,
  Loader2,
  Lock,
  Menu,
  Paperclip,
  Sparkles,
  X,
} from "lucide-react";
import { toast } from "sonner";
import { BenchmarksModal } from "@/components/BenchmarksModal";
import { ChatMessageView } from "@/components/ChatMessageView";
import { DocumentSidebar } from "@/components/DocumentSidebar";
import { SourceInspector } from "@/components/SourceInspector";
import {
  checkHealth,
  checkReady,
  deleteDocument,
  fetchDocuments,
  ingestPdfAndWait,
  streamQueryRag,
} from "@/lib/api";
import {
  clearSession,
  getSession,
  type AskitUser,
} from "@/lib/auth";
import type {
  ChatMessage,
  ChatSession,
  DocumentInfo,
  PipelineSettings,
  ReadyStatus,
} from "@/lib/types";
import { cn, uid } from "@/lib/utils";

const SESSIONS_KEY = "askit_sessions_v1";

const STARTER_PROMPTS = [
  {
    title: "3M FY2018 CapEx",
    prompt: "What was 3M's FY2018 capital expenditure in USD millions?",
  },
  {
    title: "3M Liquidity",
    prompt: "Is 3M's quick ratio healthy in Q2 FY2023?",
  },
  {
    title: "Amex Largest Liability",
    prompt: "What was American Express's largest liability in FY2022?",
  },
  {
    title: "PepsiCo Legal Risks",
    prompt: "Has PepsiCo reported material legal proceedings in FY2022?",
  },
];

function makeNewSession(): ChatSession {
  const now = new Date().toISOString();
  return {
    id: uid("chat"),
    title: "New conversation",
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

export default function ChatPage() {
  const router = useRouter();
  const [user, setUser] = useState<AskitUser | null>(null);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string>("");
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [readyStatus, setReadyStatus] = useState<ReadyStatus | null>(null);

  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [streamStatus, setStreamStatus] = useState<string>("");
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [benchmarksOpen, setBenchmarksOpen] = useState(false);
  const [inspectedMsg, setInspectedMsg] = useState<ChatMessage | null>(null);
  const [activeCitationKey, setActiveCitationKey] = useState<string | null>(null);

  const [settings, setSettings] = useState<PipelineSettings>({
    provider: "cloud",
    rerankMode: "fireworks",
    useHybrid: true,
    useAutoFilter: true,
    useTools: true,
    topK: 10,
    poolK: 30,
    docName: null,
    searchScope: "public",
  });

  const endRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const activeSession =
    sessions.find((s) => s.id === activeSessionId) ?? sessions[0] ?? null;

  // Hydrate user + per-user chat threads from localStorage (keeps chats isolated per account)
  useEffect(() => {
    const currentUser = getSession();
    setUser(currentUser);
    const storageKey = `${SESSIONS_KEY}_${currentUser?.id ?? "guest"}`;
    try {
      const raw = window.localStorage.getItem(storageKey);
      if (raw) {
        const parsed = JSON.parse(raw) as ChatSession[];
        if (parsed.length > 0) {
          setSessions(parsed);
          setActiveSessionId(parsed[0].id);
          return;
        }
      }
    } catch {
      // ignore corrupted storage
    }
    const fresh = makeNewSession();
    setSessions([fresh]);
    setActiveSessionId(fresh.id);
  }, []);

  // Persist sessions scoped to the active user account
  useEffect(() => {
    if (sessions.length > 0) {
      const storageKey = `${SESSIONS_KEY}_${user?.id ?? "guest"}`;
      window.localStorage.setItem(storageKey, JSON.stringify(sessions));
    }
  }, [sessions, user?.id]);

  // Poll backend health, readiness & indexed docs
  const refreshBackend = useCallback(async () => {
    try {
      await checkHealth();
      setBackendOnline(true);
      try {
        const r = await checkReady();
        setReadyStatus(r);
        const docs = await fetchDocuments();
        setDocuments(docs);
      } catch {
        setReadyStatus(null);
        setDocuments([]);
      }
    } catch {
      setBackendOnline(false);
      setReadyStatus(null);
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshBackend();
    const id = setInterval(refreshBackend, 15000);
    return () => clearInterval(id);
  }, [refreshBackend]);

  // Auto-scroll on new messages
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeSession?.messages.length, sending]);

  // Cmd/Ctrl+K for new chat
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        handleNewChat();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const handleNewChat = () => {
    const fresh = makeNewSession();
    setSessions((prev) => [fresh, ...prev]);
    setActiveSessionId(fresh.id);
    setInspectedMsg(null);
    setActiveCitationKey(null);
    setMobileSidebarOpen(false);
    textareaRef.current?.focus();
  };

  const handleDeleteSession = (id: string) => {
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (next.length === 0) {
        const fresh = makeNewSession();
        setActiveSessionId(fresh.id);
        return [fresh];
      }
      if (activeSessionId === id) {
        setActiveSessionId(next[0].id);
      }
      return next;
    });
  };

  const handleUploadPdf = async (file: File) => {
    const signedIn = Boolean(user && user.id !== "guest");
    if (!signedIn) {
      toast.error("Please sign in to upload private PDFs.");
      return;
    }
    if (settings.searchScope !== "mine") {
      toast.error("Switch to Personal mode to upload private PDFs.");
      return;
    }
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      toast.error("Please select a PDF file.");
      return;
    }
    setUploading(true);
    const toastId = toast.loading(`Uploading ${file.name}…`);
    try {
      const job = await ingestPdfAndWait(file, (update) => {
        const label =
          update.status === "ready"
            ? "Finalizing…"
            : `Ingesting ${update.doc_name}: ${update.status}…`;
        toast.loading(label, { id: toastId });
      });
      toast.success(
        `Indexed ${job.doc_name} (${job.pages} pages, ${job.chunks} chunks)`,
        { id: toastId }
      );
      await refreshBackend();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Upload failed", {
        id: toastId,
      });
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDoc = async (docName: string) => {
    const toastId = toast.loading(`Deleting ${docName}…`);
    try {
      await deleteDocument(docName);
      if (settings.docName === docName) {
        setSettings((s) => ({ ...s, docName: null }));
      }
      toast.success(`Deleted ${docName}`, { id: toastId });
      await refreshBackend();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Delete failed", {
        id: toastId,
      });
    }
  };

  const handleSend = async (promptOverride?: string) => {
    const question = (promptOverride ?? input).trim();
    if (!question || sending || !activeSession) return;

    const userMsg: ChatMessage = {
      id: uid("msg"),
      role: "user",
      content: question,
      createdAt: new Date().toISOString(),
    };

    const targetId = activeSession.id;
    setSessions((prev) =>
      prev.map((s) =>
        s.id === targetId
          ? {
              ...s,
              title:
                s.messages.length === 0
                  ? question.slice(0, 46) + (question.length > 46 ? "…" : "")
                  : s.title,
              updatedAt: userMsg.createdAt,
              messages: [...s.messages, userMsg],
            }
          : s
      )
    );
    setInput("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
    setSending(true);

    const assistantId = uid("msg");
    const createdAt = new Date().toISOString();
    let streamedText = "";
    let finalMeta: Omit<
      import("@/lib/types").QueryResponseData,
      "answer"
    > | null = null;

    const STATUS_LABELS: Record<string, string> = {
      planning: "Thinking…",
      searching: "Searching…",
      calculating: "Calculating…",
      generating: "Generating…",
    };

    setStreamStatus("Thinking…");
    setSessions((prev) =>
      prev.map((s) =>
        s.id === targetId
          ? {
              ...s,
              messages: [
                ...s.messages,
                {
                  id: assistantId,
                  role: "assistant",
                  content: "",
                  createdAt,
                  provider: settings.provider,
                },
              ],
            }
          : s
      )
    );

    try {
      await streamQueryRag(
        {
          question,
          top_k: settings.topK,
          pool_k: settings.poolK,
          use_hybrid: settings.useHybrid,
          use_auto_filter: settings.useAutoFilter,
          use_rerank: settings.rerankMode !== "none",
          use_tools: settings.useTools,
          rerank_mode: settings.rerankMode,
          provider: settings.provider,
          doc_name: settings.docName,
          search_scope: settings.searchScope,
        },
        {
          onStatus: (stage) => {
            setStreamStatus(STATUS_LABELS[stage] ?? "Thinking…");
          },
          onToken: (piece) => {
            streamedText += piece;
            setStreamStatus("");
            setSessions((prev) =>
              prev.map((s) =>
                s.id === targetId
                  ? {
                      ...s,
                      messages: s.messages.map((m) =>
                        m.id === assistantId ? { ...m, content: streamedText } : m
                      ),
                    }
                  : s
              )
            );
          },
          onMeta: (meta) => {
            finalMeta = meta;
            const updatedMsg: ChatMessage = {
              id: assistantId,
              role: "assistant",
              content: streamedText,
              createdAt,
              citations: meta.citations,
              citationValidation: meta.citation_validation,
              routedDocs: meta.routed_docs,
              timingsMs: meta.timings_ms,
              usage: meta.usage,
              collection: meta.collection,
              provider: settings.provider,
            };
            setSessions((prev) =>
              prev.map((s) =>
                s.id === targetId
                  ? {
                      ...s,
                      updatedAt: createdAt,
                      messages: s.messages.map((m) =>
                        m.id === assistantId ? updatedMsg : m
                      ),
                    }
                  : s
              )
            );
            setInspectedMsg(updatedMsg);
            setActiveCitationKey(null);
            if (meta.citations.length > 0 && window.innerWidth >= 1024) {
              setInspectorOpen(true);
            }
          },
        }
      );
      if (!finalMeta && !streamedText) {
        throw new Error("No response received from server.");
      }
    } catch (err) {
      const errText = err instanceof Error ? err.message : "Failed to reach API.";
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetId
            ? {
                ...s,
                messages: s.messages.map((m) =>
                  m.id === assistantId
                    ? { ...m, content: streamedText, error: errText }
                    : m
                ),
              }
            : s
        )
      );
    } finally {
      setStreamStatus("");
      setSending(false);
    }
  };

  const handleInspect = (message: ChatMessage, activeKey?: string) => {
    setInspectedMsg(message);
    setActiveCitationKey(activeKey ?? null);
    setInspectorOpen(true);
  };

  const handleSignOut = () => {
    clearSession();
    toast.success("Signed out");
    router.push("/login");
  };

  const handleTextareaChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(e.target.scrollHeight, 180)}px`;
  };

  const messages = activeSession?.messages ?? [];

  return (
    <div className="flex h-screen overflow-hidden bg-obsidian-950 text-ivory-100">
      {/* Desktop sidebar */}
      <div className="hidden h-full lg:block">
        <DocumentSidebar
          user={user}
          sessions={sessions}
          activeSessionId={activeSessionId}
          documents={documents}
          docsLoading={docsLoading}
          uploading={uploading}
          readyStatus={readyStatus}
          backendOnline={backendOnline}
          selectedDoc={settings.docName}
          searchScope={settings.searchScope}
          onNewChat={handleNewChat}
          onSelectSession={setActiveSessionId}
          onDeleteSession={handleDeleteSession}
          onSelectDocFilter={(docName) =>
            setSettings((s) => ({ ...s, docName }))
          }
          onUploadPdf={handleUploadPdf}
          onDeleteDoc={handleDeleteDoc}
          onSignOut={handleSignOut}
        />
      </div>

      {/* Mobile sidebar drawer */}
      {mobileSidebarOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={() => setMobileSidebarOpen(false)}
          />
          <div className="relative z-10 h-full">
            <DocumentSidebar
              user={user}
              sessions={sessions}
              activeSessionId={activeSessionId}
              documents={documents}
              docsLoading={docsLoading}
              uploading={uploading}
              readyStatus={readyStatus}
              backendOnline={backendOnline}
              selectedDoc={settings.docName}
              searchScope={settings.searchScope}
              onNewChat={handleNewChat}
              onSelectSession={(id) => {
                setActiveSessionId(id);
                setMobileSidebarOpen(false);
              }}
              onDeleteSession={handleDeleteSession}
              onSelectDocFilter={(docName) => {
                setSettings((s) => ({ ...s, docName }));
                setMobileSidebarOpen(false);
              }}
              onUploadPdf={handleUploadPdf}
              onDeleteDoc={handleDeleteDoc}
              onSignOut={handleSignOut}
              onCloseMobile={() => setMobileSidebarOpen(false)}
            />
          </div>
        </div>
      )}

      {/* Main chat column */}
      <div className="relative flex min-w-0 flex-1 flex-col">
        <div className="pointer-events-none absolute inset-x-0 top-0 h-56 bg-hero-glow opacity-45" />

        {/* Top header */}
        <header className="relative z-20 flex h-14 shrink-0 items-center justify-between border-b border-white/[0.06] bg-obsidian-950/80 px-4 backdrop-blur-xl sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileSidebarOpen(true)}
              className="rounded-lg p-1.5 text-ivory-400 hover:bg-white/[0.06] hover:text-ivory-100 lg:hidden"
              aria-label="Open sidebar"
            >
              <Menu className="h-5 w-5" />
            </button>

            <h1 className="truncate text-sm font-medium text-ivory-100">
              {activeSession?.title || "New conversation"}
            </h1>

            {settings.docName && (
              <span className="hidden items-center gap-1.5 rounded-full border border-champagne-500/35 bg-champagne-500/10 px-2.5 py-0.5 font-mono text-[10px] text-champagne-300 sm:inline-flex">
                <FileText className="h-3 w-3" />
                {settings.docName}
                <button
                  type="button"
                  onClick={() => setSettings((s) => ({ ...s, docName: null }))}
                  className="ml-0.5 hover:text-ivory-50"
                  aria-label="Clear document filter"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            {/* 2-mode switcher: General vs Personal */}
            <div className="flex items-center gap-0.5 rounded-lg border border-white/[0.08] bg-obsidian-900/90 p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() =>
                  setSettings((s) => ({ ...s, searchScope: "public", docName: null }))
                }
                className={cn(
                  "inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition",
                  settings.searchScope !== "mine"
                    ? "bg-white/[0.10] text-ivory-50"
                    : "text-ivory-400 hover:text-ivory-200"
                )}
              >
                <Globe className="h-3 w-3" />
                General
              </button>
              <button
                type="button"
                onClick={() =>
                  setSettings((s) => ({ ...s, searchScope: "mine", docName: null }))
                }
                className={cn(
                  "inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition",
                  settings.searchScope === "mine"
                    ? "bg-champagne-500/20 text-champagne-300 ring-1 ring-champagne-500/40"
                    : "text-ivory-400 hover:text-ivory-200"
                )}
              >
                <Lock className="h-3 w-3" />
                Personal
              </button>
            </div>

            <button
              type="button"
              onClick={() => setBenchmarksOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-champagne-500/30 bg-champagne-500/[0.08] px-2.5 py-1.5 text-xs font-medium text-champagne-300 transition hover:border-champagne-400/55 hover:bg-champagne-500/15"
            >
              <Award className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Benchmarks</span>
            </button>

            <button
              type="button"
              onClick={() => setInspectorOpen((v) => !v)}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition",
                inspectorOpen
                  ? "border-champagne-500/50 bg-champagne-500/10 text-champagne-300"
                  : "border-white/[0.08] bg-white/[0.03] text-ivory-300 hover:border-white/[0.16] hover:text-ivory-100"
              )}
            >
              <Layers className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Sources</span>
            </button>
          </div>
        </header>

        {/* Chat message scroll area */}
        <div className="relative z-10 flex-1 overflow-y-auto px-4 sm:px-6">
          <div className="mx-auto max-w-3xl py-8">
            {messages.length === 0 ? (
              <div className="flex min-h-[60vh] flex-col items-center justify-center text-center">
                <div className="mb-5 flex h-12 w-12 items-center justify-center rounded-2xl border border-champagne-500/40 bg-gradient-to-br from-champagne-400/20 to-obsidian-900 shadow-glow">
                  <Sparkles className="h-5 w-5 text-champagne-300" />
                </div>
                <h2 className="font-serif text-4xl tracking-tight text-ivory-50 sm:text-5xl">
                  What would you like to{" "}
                  <span className="italic text-champagne-300">verify</span>?
                </h2>
                <p className="mt-3 max-w-md text-sm text-ivory-400">
                  Cited answers from SEC filings or your private PDFs.
                </p>

                <div className="mt-8 grid w-full max-w-xl grid-cols-1 gap-2.5 text-left sm:grid-cols-2">
                  {STARTER_PROMPTS.map((item) => (
                    <button
                      key={item.title}
                      type="button"
                      onClick={() => handleSend(item.prompt)}
                      className="group rounded-xl border border-white/[0.07] bg-obsidian-900/70 px-4 py-3.5 transition hover:border-champagne-500/35 hover:bg-obsidian-850"
                    >
                      <div className="text-xs font-medium text-ivory-100 group-hover:text-champagne-200">
                        {item.title}
                      </div>
                      <p className="mt-1 line-clamp-1 text-xs text-ivory-500">
                        {item.prompt}
                      </p>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="space-y-7 pb-6">
                {messages
                  .filter(
                    (msg) =>
                      msg.role !== "assistant" ||
                      Boolean(msg.content) ||
                      Boolean(msg.error)
                  )
                  .map((msg) => (
                    <ChatMessageView
                      key={msg.id}
                      message={msg}
                      onInspect={handleInspect}
                    />
                  ))}

                {sending && streamStatus && (
                  <div className="flex items-start gap-3.5">
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-champagne-500/40 bg-champagne-500/15 shadow-glow">
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-champagne-300" />
                    </div>
                    <div className="rounded-xl border border-white/[0.06] bg-obsidian-900/70 px-4 py-3 text-xs text-ivory-300">
                      <span className="inline-flex items-center gap-2">
                        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-champagne-400" />
                        {streamStatus}
                      </span>
                    </div>
                  </div>
                )}
                <div ref={endRef} />
              </div>
            )}
          </div>
        </div>

        {/* Sticky ChatGPT-style composer */}
        <div className="relative z-20 shrink-0 bg-gradient-to-t from-obsidian-950 via-obsidian-950/95 to-transparent px-4 pb-5 pt-3 sm:px-6">
          <div className="mx-auto max-w-3xl">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUploadPdf(f);
                e.target.value = "";
              }}
            />

            <div className="glass-panel rounded-2xl p-2.5 shadow-luxe focus-within:border-champagne-500/45">
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={handleTextareaChange}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                  }
                }}
                placeholder={
                  settings.searchScope === "mine"
                    ? "Ask about your private PDFs…"
                    : "Ask about SEC filings…"
                }
                className="max-h-[180px] w-full resize-none bg-transparent px-2.5 py-1.5 text-[14.5px] leading-relaxed text-ivory-50 placeholder:text-ivory-500 focus:outline-none"
              />

              <div className="mt-1 flex items-center justify-between px-1">
                {settings.searchScope === "mine" && user && user.id !== "guest" ? (
                  <button
                    type="button"
                    disabled={uploading}
                    onClick={() => fileInputRef.current?.click()}
                    className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-ivory-400 transition hover:bg-white/[0.06] hover:text-ivory-100 disabled:opacity-50"
                    title="Upload private PDF"
                    aria-label="Upload private PDF"
                  >
                    {uploading ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Paperclip className="h-4 w-4" />
                    )}
                  </button>
                ) : (
                  <span />
                )}

                <button
                  type="button"
                  onClick={() => handleSend()}
                  disabled={!input.trim() || sending}
                  className={cn(
                    "flex h-8 w-8 items-center justify-center rounded-xl transition",
                    input.trim() && !sending
                      ? "bg-gradient-to-b from-champagne-300 to-champagne-500 text-obsidian-950 shadow-glow hover:brightness-110"
                      : "bg-white/[0.07] text-ivory-500"
                  )}
                  aria-label="Send message"
                >
                  {sending ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <ArrowUp className="h-4 w-4" />
                  )}
                </button>
              </div>
            </div>

            <p className="mt-2 text-center text-[10.5px] text-ivory-500/80">
              Verify critical figures against cited pages.
            </p>
          </div>
        </div>
      </div>

      {/* Right Source & Telemetry Inspector */}
      {inspectorOpen && (
        <div className="fixed inset-y-0 right-0 z-40 h-full w-full max-w-[370px] shadow-luxe lg:static lg:shadow-none">
          <SourceInspector
            message={inspectedMsg}
            activeKey={activeCitationKey}
            onClose={() => setInspectorOpen(false)}
          />
        </div>
      )}
      {/* Public Benchmarks Modal */}
      <BenchmarksModal
        open={benchmarksOpen}
        onClose={() => setBenchmarksOpen(false)}
      />
    </div>
  );
}
