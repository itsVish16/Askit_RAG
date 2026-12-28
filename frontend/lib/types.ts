export type LLMProvider = "local" | "cloud";
export type RerankMode = "fireworks" | "local_s2b" | "local" | "listwise" | "funnel" | "none";
export type SearchScope = "all" | "mine" | "public";

export interface Citation {
  rank: number;
  doc_name: string;
  page_number: number;
  score: number;
  biencoder_rank: number | null;
  snippet: string;
}

export interface QueryRequestPayload {
  question: string;
  top_k: number;
  pool_k: number;
  use_hybrid: boolean;
  use_auto_filter: boolean;
  use_rerank: boolean;
  use_tools?: boolean;
  rerank_mode?: RerankMode;
  provider?: LLMProvider;
  doc_name?: string | null;
  search_scope?: SearchScope;
}

export interface CitationValidation {
  total_cited: number;
  valid_count: number;
  invalid_count: number;
  validity_ratio: number;
  invalid_citations: Array<{ doc_name: string; page_number: number }>;
}

export interface QueryResponseData {
  answer: string;
  citations: Citation[];
  citation_validation?: CitationValidation | null;
  routed_docs: string[] | null;
  tool_calls?: Array<{ name: string; args: Record<string, unknown>; hits?: number; result?: string }>;
  timings_ms: Record<string, number>;
  usage: Record<string, number>;
  collection: string;
}

export interface DocumentInfo {
  doc_name: string;
  chunk_count: number;
  scope?: "private" | "public";
}

export interface UploadUrlData {
  upload_mode: "s3" | "direct";
  job_id: string;
  doc_name: string;
  filename: string;
  s3_key: string;
  upload_url: string;
  method: string;
  headers: Record<string, string>;
  expires_in: number;
}

export interface IngestJobData {
  job_id: string;
  owner_id?: number | null;
  doc_name: string;
  filename: string;
  status:
    | "awaiting_upload"
    | "downloading"
    | "queued"
    | "parsing"
    | "chunking"
    | "embedding"
    | "indexing"
    | "ready"
    | "failed";
  pages: number;
  chunks: number;
  collection: string;
  s3_key?: string | null;
  error?: string | null;
  created_at: string;
  updated_at: string;
}

export interface ReadyStatus {
  status: string;
  qdrant_url: string;
  collection: string;
  indexed_points: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  citations?: Citation[];
  citationValidation?: CitationValidation | null;
  routedDocs?: string[] | null;
  timingsMs?: Record<string, number>;
  usage?: Record<string, number>;
  collection?: string;
  provider?: LLMProvider;
  error?: string;
}

export interface ChatSession {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export interface PipelineSettings {
  provider: LLMProvider;
  rerankMode: RerankMode;
  useHybrid: boolean;
  useAutoFilter: boolean;
  useTools: boolean;
  topK: number;
  poolK: number;
  docName: string | null;
  searchScope: SearchScope;
}
