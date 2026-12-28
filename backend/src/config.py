"""Centralized configuration for Askit RAG (paths, models, vector DB, experiment knobs)."""

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

# Data paths
DATA_DIR = BACKEND_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = RAW_DIR / "pdf"
PROCESSED_DIR = DATA_DIR / "processed"
SUBSET_PATH = PROCESSED_DIR / "financebench_subset.jsonl"
MANIFEST_PATH = PROCESSED_DIR / "subset_manifest.json"
FULL150_PATH = PROCESSED_DIR / "financebench_full150.jsonl"
FULL150_MANIFEST_PATH = PROCESSED_DIR / "full150_manifest.json"
RUNS_DIR = DATA_DIR / "runs"
BENCHMARKS_DIR = BACKEND_DIR / "benchmarks"

# Hard guard for lean cloud/EC2 deployments without torch/transformers/local weights.
DISABLE_LOCAL_MODELS = os.getenv("DISABLE_LOCAL_MODELS", "false").strip().lower() in {
    "1", "true", "yes",
}

# Embedding model provider: "nebius" (default API, Qwen3-Embedding-8B) or "local" (BAAI/bge-m3 on MPS)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "nebius").strip().lower()
NEBIUS_EMBED_BASE_URL = os.getenv(
    "NEBIUS_EMBED_BASE_URL", "https://api.tokenfactory.eu-north1.nebius.com/v1/"
)
_DEFAULT_EMBED_MODEL = (
    "Qwen/Qwen3-Embedding-8B" if EMBEDDING_PROVIDER in {"nebius", "api", "cloud"} else "BAAI/bge-m3"
)
_DEFAULT_EMBED_DIM = 4096 if EMBEDDING_PROVIDER in {"nebius", "api", "cloud"} else 1024
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", _DEFAULT_EMBED_MODEL)
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", str(_DEFAULT_EMBED_DIM)))

# Qdrant (local Docker or Qdrant Cloud — set QDRANT_API_KEY for Cloud)
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()
_DEFAULT_COLLECTION = (
    "financebench_full150_qwen3"
    if EMBEDDING_PROVIDER in {"nebius", "api", "cloud"}
    else "financebench_full150_1024"
)
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", _DEFAULT_COLLECTION)

# LLM provider selection: "cloud" (default, Nebius API) or "local" ($0 dev)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "cloud").strip().lower()

# Local OpenAI-compatible LLM server (Bionic / LM Studio / Ollama)
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:1235/v1")
LOCAL_LLM_API_KEY = os.getenv("LOCAL_LLM_API_KEY", "local")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "lfm2.5-2.6b-mlx")
LOCAL_LLM_JUDGE_MODEL = os.getenv("LOCAL_LLM_JUDGE_MODEL", "") or LOCAL_LLM_MODEL
LOCAL_DISABLE_THINKING = os.getenv("LOCAL_DISABLE_THINKING", "true").strip().lower() in {
    "1", "true", "yes",
}

# Cloud LLM: Nebius Token Factory (OpenAI-compatible)
NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY", "")
NEBIUS_BASE_URL = os.getenv("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")
NEBIUS_MODEL = os.getenv("NEBIUS_MODEL", "")
NEBIUS_JUDGE_MODEL = os.getenv("NEBIUS_JUDGE_MODEL", "") or NEBIUS_MODEL
CLOUD_DISABLE_THINKING = os.getenv("CLOUD_DISABLE_THINKING", "false").strip().lower() in {
    "1", "true", "yes",
}

# Output token caps (keep generous for reasoning models like lfm2.5-2.6b-mlx)
GEN_MAX_TOKENS = int(os.getenv("GEN_MAX_TOKENS", "1536"))
JUDGE_MAX_TOKENS = int(os.getenv("JUDGE_MAX_TOKENS", "1024"))

# Reranker selection: "fireworks", "local_s2b", "local", "listwise", "funnel", or "none"
RERANKER_MODE = os.getenv("RERANKER_MODE", "fireworks").strip().lower()
LOCAL_RERANKER_MODEL = os.getenv(
    "LOCAL_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
)

# Fireworks AI Rerank API (Qwen3-Reranker-8B — fast cloud GPU reranking)
FIREWORKS_API_KEY = os.getenv("FIREWORKS_API_KEY", "")
FIREWORKS_RERANK_URL = os.getenv(
    "FIREWORKS_RERANK_URL", "https://api.fireworks.ai/inference/v1/rerank"
)
FIREWORKS_RERANK_MODEL = os.getenv(
    "FIREWORKS_RERANK_MODEL", "accounts/fireworks/models/qwen3-reranker-8b"
)

# Late Markdown table rendering on final top-k pages right before LLM generation
USE_MARKDOWN_TABLES = os.getenv("USE_MARKDOWN_TABLES", "true").strip().lower() in {
    "1", "true", "yes",
}

# LangSmith
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "askit-fb-dev")
LANGSMITH_DATASET_NAME = os.getenv("LANGSMITH_DATASET_NAME", "financebench-15docs-v1")

# Langfuse (self-hosted local Docker v2 on http://localhost:3001)
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "http://localhost:3001")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_ENABLED = bool(
    os.getenv("LANGFUSE_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
    and LANGFUSE_PUBLIC_KEY
    and LANGFUSE_SECRET_KEY
)

# Winning pipeline defaults (full150-v3: 1024/128 + bm25_syn + local_s2b blend + top_k=10)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1024"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "128"))
TOP_K = int(os.getenv("TOP_K", "10"))
POOL_K = int(os.getenv("POOL_K", "30"))
SPARSE_WEIGHT = float(os.getenv("SPARSE_WEIGHT", "1.0"))
RERANK_SNIPPET_CHARS = int(os.getenv("RERANK_SNIPPET_CHARS", "900"))
# Object storage (AWS S3 / MinIO / Cloudflare R2) & SQS ingestion queue (optional)
AWS_REGION = os.getenv("AWS_REGION", "us-east-1").strip()
S3_BUCKET = os.getenv("S3_BUCKET", "").strip()
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "").strip()
S3_PREFIX = os.getenv("S3_PREFIX", "uploads").strip()
S3_PRESIGN_EXPIRES = int(os.getenv("S3_PRESIGN_EXPIRES", "300"))
SQS_QUEUE_URL = os.getenv("SQS_QUEUE_URL", "").strip()

CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
    if o.strip()
]
