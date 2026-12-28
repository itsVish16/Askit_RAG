import { getToken } from "./auth";
import type {
  DocumentInfo,
  IngestJobData,
  QueryRequestPayload,
  QueryResponseData,
  ReadyStatus,
  UploadUrlData,
} from "./types";

function getBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL.replace(/\/$/, "");
  }
  if (typeof window !== "undefined") {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = getToken();
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) {
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // ignore non-JSON body
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export interface BenchmarkRun {
  experiment_name: string;
  top_k?: number;
  avg_scores: Record<string, number>;
  by_split?: Record<string, Record<string, number>>;
  by_question_type?: Record<string, Record<string, number>>;
}

export interface BenchmarksResponse {
  dataset: string;
  baselines: Array<{ label: string; correctness: number }>;
  headline_run: string;
  runs: BenchmarkRun[];
  safety?: {
    prompt_injection_pass: string;
    abstention_pass: string;
    avg_citation_validity: number;
  } | null;
}

export async function fetchBenchmarks(): Promise<BenchmarksResponse> {
  const res = await fetch(`${getBaseUrl()}/api/benchmarks`, { cache: "no-store" });
  return handleResponse<BenchmarksResponse>(res);
}

export async function checkHealth(): Promise<{ status: string }> {
  const res = await fetch(`${getBaseUrl()}/api/health`, { cache: "no-store" });
  return handleResponse<{ status: string }>(res);
}

export async function checkReady(): Promise<ReadyStatus> {
  const res = await fetch(`${getBaseUrl()}/api/ready`, { cache: "no-store" });
  return handleResponse<ReadyStatus>(res);
}

export async function fetchDocuments(): Promise<DocumentInfo[]> {
  const res = await fetch(`${getBaseUrl()}/api/documents`, {
    cache: "no-store",
    headers: authHeaders(),
  });
  return handleResponse<DocumentInfo[]>(res);
}

export async function ingestPdf(file: File): Promise<IngestJobData> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${getBaseUrl()}/api/documents/ingest`, {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  return handleResponse<IngestJobData>(res);
}

export async function fetchIngestionJob(jobId: string): Promise<IngestJobData> {
  const res = await fetch(
    `${getBaseUrl()}/api/documents/jobs/${encodeURIComponent(jobId)}`,
    { cache: "no-store", headers: authHeaders() }
  );
  return handleResponse<IngestJobData>(res);
}

export async function fetchIngestionJobs(): Promise<IngestJobData[]> {
  const res = await fetch(`${getBaseUrl()}/api/documents/jobs`, {
    cache: "no-store",
    headers: authHeaders(),
  });
  return handleResponse<IngestJobData[]>(res);
}

export async function requestUploadUrl(file: File): Promise<UploadUrlData> {
  const res = await fetch(`${getBaseUrl()}/api/documents/upload-url`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      filename: file.name,
      content_type: "application/pdf",
      size_bytes: file.size,
    }),
  });
  return handleResponse<UploadUrlData>(res);
}

export async function completeUpload(jobId: string): Promise<IngestJobData> {
  const res = await fetch(`${getBaseUrl()}/api/documents/upload-complete`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ job_id: jobId }),
  });
  return handleResponse<IngestJobData>(res);
}

async function uploadViaPresignedS3(file: File): Promise<IngestJobData> {
  const signed = await requestUploadUrl(file);
  const putRes = await fetch(signed.upload_url, {
    method: signed.method || "PUT",
    headers: signed.headers,
    body: file,
  });
  if (!putRes.ok) {
    throw new ApiError(`Direct S3 upload failed (${putRes.status}).`, putRes.status);
  }
  return completeUpload(signed.job_id);
}

export async function ingestPdfAndWait(
  file: File,
  onProgress?: (job: IngestJobData) => void,
  pollMs = 1200,
  timeoutMs = 10 * 60 * 1000
): Promise<IngestJobData> {
  let job: IngestJobData;
  try {
    job = await uploadViaPresignedS3(file);
  } catch (err) {
    // Fall back to direct multipart upload when S3 isn't configured locally (503).
    if (err instanceof ApiError && err.status === 503 && /s3/i.test(err.message)) {
      job = await ingestPdf(file);
    } else {
      throw err;
    }
  }
  onProgress?.(job);
  const deadline = Date.now() + timeoutMs;

  while (job.status !== "ready" && job.status !== "failed") {
    if (Date.now() > deadline) {
      throw new ApiError("Ingestion job timed out while waiting for completion.", 504);
    }
    await new Promise((resolve) => setTimeout(resolve, pollMs));
    job = await fetchIngestionJob(job.job_id);
    onProgress?.(job);
  }

  if (job.status === "failed") {
    throw new ApiError(job.error || "Ingestion job failed.", 422);
  }
  return job;
}

export async function deleteDocument(docName: string): Promise<void> {
  const res = await fetch(
    `${getBaseUrl()}/api/documents/${encodeURIComponent(docName)}`,
    { method: "DELETE", headers: authHeaders() }
  );
  await handleResponse<{ doc_name: string; deleted: boolean }>(res);
}

export async function queryRag(payload: QueryRequestPayload): Promise<QueryResponseData> {
  const res = await fetch(`${getBaseUrl()}/api/query`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleResponse<QueryResponseData>(res);
}

export interface StreamHandlers {
  onStatus?: (stage: string, detail: string) => void;
  onToken?: (text: string) => void;
  onMeta?: (meta: Omit<QueryResponseData, "answer">) => void;
  onError?: (message: string) => void;
}

export async function streamQueryRag(
  payload: QueryRequestPayload,
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${getBaseUrl()}/api/query/stream`, {
    method: "POST",
    headers: authHeaders({
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    }),
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = `Stream request failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === "string") detail = data.detail;
    } catch {
      // ignore non-JSON body
    }
    throw new ApiError(detail, res.status);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      const line = frame
        .split("\n")
        .find((l) => l.startsWith("data:"));
      if (!line) continue;
      const raw = line.slice(5).trim();
      if (!raw) continue;
      let event: Record<string, unknown>;
      try {
        event = JSON.parse(raw) as Record<string, unknown>;
      } catch {
        continue;
      }
      const kind = event.type;
      if (kind === "status") {
        handlers.onStatus?.(String(event.stage ?? ""), String(event.detail ?? ""));
      } else if (kind === "token") {
        handlers.onToken?.(String(event.text ?? ""));
      } else if (kind === "meta") {
        handlers.onMeta?.({
          citations: (event.citations as QueryResponseData["citations"]) ?? [],
          citation_validation: (event.citation_validation as QueryResponseData["citation_validation"]) ?? null,
          routed_docs: (event.routed_docs as QueryResponseData["routed_docs"]) ?? null,
          tool_calls: (event.tool_calls as QueryResponseData["tool_calls"]) ?? [],
          timings_ms: (event.timings_ms as QueryResponseData["timings_ms"]) ?? {},
          usage: (event.usage as QueryResponseData["usage"]) ?? {},
          collection: String(event.collection ?? ""),
        });
      } else if (kind === "error") {
        const msg = String(event.message ?? "Streaming failed.");
        handlers.onError?.(msg);
        throw new ApiError(msg, 502);
      }
    }
  }
}
