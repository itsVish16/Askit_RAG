<div align="center">
  <img src="docs/assets/askit-logo.png" alt="Askit RAG" width="340" />

  <h3>Ask your documents. Verify every figure.</h3>

  <p>
    Production-ready financial and multi-document RAG engine with direct-to-S3 ingestion,
    SQS background workers, Qdrant Cloud hybrid retrieval, real-time SSE streaming,
    per-user document isolation, and page-level citation verification.
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
    <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/Next.js-15-000000?logo=next.js&logoColor=white" alt="Next.js 15" />
    <img src="https://img.shields.io/badge/Qdrant-Cloud-DC244C" alt="Qdrant Cloud" />
    <img src="https://img.shields.io/badge/AWS-S3%20%2B%20SQS-FF9900?logo=amazonaws&logoColor=white" alt="AWS S3 + SQS" />
    <img src="https://img.shields.io/badge/Tests-30%20passed-22C55E" alt="Tests" />
  </p>
</div>

---

## Overview

Askit RAG lets users query two strictly separated workspaces:

- **General Mode (read-only):** 84 open-source SEC filings from [FinanceBench](https://github.com/patronus-ai/financebench) (`12,013` pages, `14,807` chunks). Users cannot upload into or delete from the shared library.
- **Personal Mode (authenticated):** Users upload private PDFs directly to **Amazon S3** via presigned URLs. Jobs publish to **Amazon SQS**, a standalone worker parses/embeds/indexes them into **Qdrant Cloud** tagged with `owner_id`, and every query/delete enforces strict tenant isolation.

---

## Active Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Next.js 15, React, Tailwind CSS, SSE token streaming |
| **API** | FastAPI (`backend/src/main.py`), JWT auth (`bcrypt` + `HS256`), SQLite WAL |
| **Embeddings** | Nebius Token Factory — `Qwen/Qwen3-Embedding-8B` (`eu-north1`, `4096`-dim) |
| **Reranker** | Fireworks AI — `accounts/fireworks/models/qwen3-reranker-8b` |
| **LLM & Tools** | Nebius Token Factory — `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` (`eu-south1`) |
| **Vector DB** | Qdrant Cloud (`financebench_full150_qwen3`, cosine, payload indexes on `doc_name`, `page_number`, `owner_id`) |
| **Upload & Queue** | Amazon S3 (private bucket + presigned `PUT`) + Amazon SQS (+ DLQ) + standalone worker (`src.worker`) |
| **Observability** | Self-hosted Langfuse v2 (`docker-compose.langfuse.yml`) |

*(Zero local ML models are required at runtime — PyTorch and Transformers are lazy-imported only if you explicitly run local fallbacks.)*

---

## Architecture

```mermaid
flowchart LR
  subgraph Client["Next.js 15 Frontend"]
    UI["Chat & Library UI"]
  end

  subgraph Ingestion["Scalable Async Ingestion"]
    S3["Amazon S3 (private)"]
    SQS["Amazon SQS (+ DLQ)"]
    W["Worker (python -m src.worker)"]
  end

  subgraph API["FastAPI Backend"]
    R["Routes + Auth + ACL"]
    RAG["RAG Service (SSE)"]
    BM["Per-Doc BM25 Cache"]
    CALC["AST-Safe Calculator"]
  end

  subgraph Cloud["Managed AI & Vector Services"]
    QD["Qdrant Cloud (4096-d)"]
    EMB["Nebius Qwen3-Embedding-8B"]
    RR["Fireworks Qwen3-Reranker-8B"]
    LLM["Nebius DeepSeek-V4.1-Flash"]
  end

  UI -->|"1. POST /upload-url"| R
  UI -->|"2. Direct PUT PDF"| S3
  UI -->|"3. POST /upload-complete"| R
  R -->|"enqueue job"| SQS
  SQS --> W
  W -->|"download PDF"| S3
  W -->|"embed chunks"| EMB
  W -->|"upsert + owner_id"| QD

  UI <-->|"POST /api/query/stream (SSE)"| R
  R --> RAG
  RAG --> BM
  RAG --> EMB
  RAG --> QD
  RAG --> RR
  RAG --> CALC
  RAG --> LLM
```

### Query Pipeline
1. **Tier-0 Greeting Fast-Path:** Simple greetings bypass retrieval and LLMs completely (`<1 ms`, `0` tokens).
2. **ACL & Routing:** Mandatory `owner_id` scoping plus dynamic company/year/quarter metadata routing.
3. **Hybrid Retrieval:** `Qwen3-Embedding-8B` dense search + financial-synonym-expanded BM25 fused via weighted RRF.
4. **Reranking:** Cloud GPU scoring via Fireworks `Qwen3-Reranker-8B`.
5. **Bounded Tool Calling & Safe Math:** Up to 3 parallel `search_filings` calls + AST-safe `calculate()` (never uses `eval()`).
6. **Live Streaming & Citation Check:** Clean SSE status states (`Thinking…` → `Searching…` → `Calculating…` → `Generating…`), streamed tokens, and deterministic `[doc_name, page N]` verification.

---

## Verified Benchmark Results (FinanceBench, `n = 150`)

All scores below come directly from saved full-150 runs (`84` SEC filings, `12,013` pages, `14,807` chunks, `60` tuned / `90` unseen).

| Run | Configuration | Hit@10 | Recall@10 | Correctness | Faithfulness |
|---|---|---:|---:|---:|---:|
| Patronus Naive RAG | GPT-4-Turbo baseline (paper) | — | — | 19.0% | — |
| Patronus Full-Context | GPT-4-Turbo baseline (paper) | — | — | 79.0% | — |
| `full150-final-e2e` (`v1`) | BGE-M3 + BGE rerank (`top_k=5`) | 79.3% | 77.3% | 71.3% | 96.7% |
| `full150-v2-e2e` (`v2`) | + BM25 synonyms + S2B blend (`top_k=5`) | 86.7% | 84.3% | 70.7% | 96.7% |
| **`full150-v3-k10` (`v3`)** | **+ Multi-page context (`top_k=10`)** | **86.7%** | **84.3%** | **80.7%** | **96.0%** |

**`v3` breakdown by question type (`n = 50` each):**

| Question Type | Hit@10 | Correctness | Faithfulness |
|---|---:|---:|---:|
| `metrics-generated` | **100.0%** | **88.0%** | 94.0% |
| `domain-relevant` | 82.0% | 78.0% | 94.0% |
| `novel-generated` | 78.0% | 76.0% | **100.0%** |

**Safety eval:** `9/10` (90%) unanswerable abstention · `4/5` (80%) prompt-injection defense · **`100%` citation validity**.

> **Honest model note:** Saved `v1–v3` benchmark runs above used `BAAI/bge-m3` + `bge-reranker-v2-m3` + `DeepSeek-V4.1-Flash-1017-fast` (`$0.006/query`, `p50=4.7s`). The live production stack has since been upgraded to **all-API `Qwen3-Embedding-8B` + `Qwen3-Reranker-8B` + `DeepSeek-V4.1-Flash-1017-fast`** on Qdrant Cloud (`5.6s` end-to-end live check); a fresh 150-question re-eval on the Qwen3 stack has not been run yet.

<p align="center">
  <img src="docs/assets/final-scores.svg" alt="Final FinanceBench-150 scores" width="820" />
</p>

See [docs/experiments.md](docs/experiments.md), [docs/architecture.md](docs/architecture.md), and the ADRs in [docs/adr/](docs/adr/).

---

## Security & Reliability

- **Strict tenant isolation:** Authenticated uploads are namespaced `u{owner_id}_{stem}.pdf`; re-ingest and delete filters require both `doc_name` and `owner_id`.
- **Read-only shared library:** Unauthenticated requests to `/documents/upload-url`, `/upload-complete`, `/ingest`, and `DELETE /documents/*` return `401`; public SEC filings cannot be deleted through the API.
- **Upload safety:** Direct S3 presigned URLs pinned to the regional endpoint (avoids `307` CORS preflight failures), server-side `head_object` size validation (`<= 50 MB`), and `%PDF` magic-byte verification in the worker.
- **SQLite & cache safety:** WAL mode with closed handles (`contextlib.closing`), guest job-list isolation (`WHERE owner_id IS NULL`), atomic temp-file writes, and path-traversal guards.
- **Persistent dev JWT secret:** Stored locally in `backend/data/.jwt_secret` (`0600`, gitignored); set `JWT_SECRET` and `ENV=prod` in production.

---

## Project Structure

```text
Askit_RAG/
├── backend/
│   ├── src/
│   │   ├── api/            # auth & RAG/upload/stream routes
│   │   ├── core/           # security (bcrypt + JWT) & Langfuse tracing
│   │   ├── db/             # SQLite WAL stores (users, ingestion jobs)
│   │   ├── generation/     # LLM client, AST calculator, citation validator
│   │   ├── ingestion/      # PDF parser, chunker, API/local embedders, tables
│   │   ├── queue/          # SQS publisher & consumer
│   │   ├── retrieval/      # hybrid BM25+RRF, Qdrant store, rerankers
│   │   ├── services/       # rag_service orchestration + SSE streaming
│   │   ├── storage/        # S3 presigned upload & download helpers
│   │   ├── main.py         # FastAPI entry point
│   │   └── worker.py       # standalone SQS ingestion worker
│   ├── scripts/            # full-150 prep, ingest, migration, eval suites
│   └── tests/              # offline pytest suite (30 tests)
├── frontend/               # Next.js 15 app (landing, auth, chat, sources)
├── docs/                   # architecture, experiments, ADRs, README assets
└── docker-compose.langfuse.yml
```

---

## Quickstart

### 1. Backend
```bash
cd backend
cp .env.example .env
uv sync
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000
```

Fill in `backend/.env` with your keys:
- **LLM & Embeddings:** `NEBIUS_API_KEY`, `NEBIUS_BASE_URL`, `NEBIUS_MODEL`, `NEBIUS_EMBED_BASE_URL`
- **Reranker:** `FIREWORKS_API_KEY`
- **Vector DB:** `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`
- **S3 + SQS (optional locally; falls back to direct upload when blank):** `AWS_REGION`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_BUCKET`, `SQS_QUEUE_URL`

### 2. Ingestion Worker (when `SQS_QUEUE_URL` is set)
```bash
cd backend
uv run python -m src.worker
```

### 3. Frontend
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

### 4. Optional Local Observability (Langfuse v2)
```bash
docker compose -f docker-compose.langfuse.yml up -d
```

### 5. Useful Scripts
```bash
cd backend
uv run python scripts/prepare_full150.py
uv run python scripts/ingest_baseline.py --collection financebench_full150_qwen3
uv run python scripts/migrate_embeddings_to_qwen3.py
uv run python scripts/copy_qdrant_to_cloud.py
uv run python scripts/run_safety_eval.py --provider cloud
```

### 6. Checks
```bash
backend/.venv/bin/pytest backend/tests -q
backend/.venv/bin/ruff check backend/src backend/scripts backend/tests --select E,F,I --ignore E501,E402
npm --prefix frontend run typecheck
```
