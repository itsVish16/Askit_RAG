"""Pydantic request/response schemas for the Askit RAG API."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=10, ge=1, le=20)
    pool_k: int = Field(default=30, ge=5, le=100)
    use_hybrid: bool = True
    use_auto_filter: bool = True
    use_rerank: bool = True
    use_tools: bool = Field(
        default=True,
        description="Enable bounded single-turn tool calling (search_filings + calculate) on cloud LLM.",
    )
    rerank_mode: str | None = Field(
        default=None,
        description="Override reranker mode: 'fireworks', 'local_s2b', 'local', 'listwise', 'funnel', or 'none'.",
    )
    provider: str | None = Field(
        default=None,
        description="Override LLM provider: 'local' (Bionic) or 'cloud' (Nebius).",
    )
    doc_name: str | None = Field(
        default=None,
        description="Optional explicit document filter (overrides auto-filter).",
    )
    search_scope: str = Field(
        default="all",
        description="Document visibility filter: 'all' (own + public), 'mine' (own private uploads only), or 'public' (shared corpus only).",
    )


class Citation(BaseModel):
    rank: int
    doc_name: str
    page_number: int
    score: float
    biencoder_rank: int | None = None
    snippet: str


class CitationValidation(BaseModel):
    total_cited: int
    valid_count: int
    invalid_count: int
    validity_ratio: float
    invalid_citations: list[dict] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    citation_validation: CitationValidation | None = None
    routed_docs: list[str] | None = None
    tool_calls: list[dict] = Field(default_factory=list)
    timings_ms: dict[str, float]
    usage: dict[str, int] = Field(default_factory=dict)
    collection: str


class DocumentInfo(BaseModel):
    doc_name: str
    chunk_count: int
    scope: str = "public"


class IngestResponse(BaseModel):
    doc_name: str
    pages: int
    chunks: int
    collection: str
    elapsed_sec: float


class UploadUrlRequest(BaseModel):
    filename: str = Field(..., min_length=5, max_length=255)
    content_type: str = Field(default="application/pdf")
    size_bytes: int = Field(..., gt=0, le=50 * 1024 * 1024)


class UploadUrlResponse(BaseModel):
    upload_mode: str = "s3"
    job_id: str
    doc_name: str
    filename: str
    s3_key: str
    upload_url: str
    method: str = "PUT"
    headers: dict[str, str] = Field(default_factory=dict)
    expires_in: int


class UploadCompleteRequest(BaseModel):
    job_id: str = Field(..., min_length=8, max_length=64)


class IngestJobResponse(BaseModel):
    job_id: str
    owner_id: int | None = None
    doc_name: str
    filename: str
    status: str
    pages: int = 0
    chunks: int = 0
    collection: str
    s3_key: str | None = None
    error: str | None = None
    created_at: str
    updated_at: str


class DeleteResponse(BaseModel):
    doc_name: str
    deleted: bool
    collection: str


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    qdrant_url: str
    collection: str
    indexed_points: int
