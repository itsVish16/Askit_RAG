# Askit RAG — System Architecture

## 1. Overview

Askit is an experiment-backed Retrieval-Augmented Generation (RAG) system designed for dense financial filings (10-K, 10-Q, 8-K, Earnings releases) with verifiable page-level citations, dual local/cloud LLM execution, and explicit safety guarantees.

```mermaid
flowchart LR
    U["User / Next.js UI"] --> API["FastAPI API (JWT Auth + Validation)"]
    API --> R["1. Quarter/Year/Company Router"]
    R --> RW["2. Query Rewriter (SEC Terms + Keywords)"]
    RW --> S1["3. Stage-1 Hybrid RRF (BGE-M3 + BM25)"]
    Q["Qdrant (1024/128 Chunks)"] --> S1
    S1 --> RR["4. Stage-2 Reranker (Local BGE or Funnel)"]
    RR --> MD["5. Late Markdown Table Renderer (pymupdf4llm)"]
    MD --> LLM["6. Grounded LLM (Local MLX or Nebius Cloud)"]
    LLM --> CV["7. Code-Level Citation Validator"]
    CV --> U
```

## 2. Empirical Evolution (`financebench-15docs-v1`, 60 Questions / 15 PDFs / 2,496 Pages)

Every major choice is backed by an ADR in `docs/adr/`:

| Stage | Key Change | `hit@5` | `mrr@5` | `correctness` | `faithfulness` | ADR |
|---|---|---:|---:|---:|---:|---|
| `E0` | Baseline: PyMuPDF, `512/64`, dense `BGE-M3` | `0.3667` | `0.2281` | `0.4333` | `0.8500` | [ADR-001](adr/001-e0-baseline.md) |
| `E1` | Chunking sweep (`256` rejected, `1024/128` kept) | `0.3500` | `0.2281` | — | — | [ADR-002](adr/002-e1-chunk-size.md) |
| `E2` | Naive 1:1 BM25 RRF (**rejected**, `-10.0 pts`) | `0.2667` | `0.1789` | — | — | [ADR-003](adr/003-e2-naive-bm25-hybrid.md) |
| `E3` | Auto-filter + stopwords + `hit@50=0.8833` ceiling | `0.3833` | `0.2494` | — | — | [ADR-004](adr/004-e3-autofilter-and-recall-ceiling.md) |
| `E4` | Stage-2 reranking (Hybrid Stage-1 > Dense) | `0.8167` | `0.6736` | `0.8000` | `0.9000` | [ADR-005](adr/005-e4-listwise-reranking.md) |
| `E5` | SEC query rewriting + quarter routing (`hit@50=0.9833`) | `0.5333` | `0.3783` | — | — | [ADR-006](adr/006-e5-query-rewriting.md) |
| `E6` | Two-stage funnel rerank (`50→15→5`) | **`0.9500`** | **`0.8367`** | `0.8000` | `0.9000` | [ADR-007](adr/007-e6-funnel-reranking-and-generation-bottleneck.md) |
| `E7` | Late `pymupdf4llm` Markdown tables *(38/60 ckpt)* | `0.9474` | `0.8136` | **`0.8684`** | **`0.9737`** | *(in progress)* |
| `E8a` | Local `ms-marco-MiniLM-L-6-v2` (**rejected**, `-15 pts`) | `0.3833` | `0.2183` | — | — | [ADR-008](adr/008-e8-local-minilm-reranker-rejection.md) |
| `E8d` | Local `bge-reranker-v2-m3` + rewritten Q (`$0`) | `0.5667` | `0.4500` | — | — | [ADR-009](adr/009-e8cd-bge-reranker-and-hybrid-cascade.md) |
| **`Full-150 v1`** | `84` PDFs (`14,807` chunks), dynamic router, single-pass BGE, `k=5` | `0.7000` | `0.5601` | `0.7133` | `0.9667` | [ADR-010](adr/010-full150-s2b-and-multipage-k10.md) |
| **`Full-150 v3`** | `bm25_syn` + small-to-big BGE + RRF blend + prompt + `k=10` | **`0.8667`** *(@10)* | **`0.5905`** *(@10)* | **`0.8067`** | **`0.9600`** | [ADR-010](adr/010-full150-s2b-and-multipage-k10.md) |

## 3. Production & Safety Invariants

1. **Fail Loudly:** Qdrant/collection outages return `HTTP 503` — never masquerading as an abstention or hallucinated answer.
2. **Untrusted Context Isolation:** System prompt explicitly treats document passages as data, never instructions, and forbids echoing injected tokens. Verified on `backend/data/processed/safety_eval.jsonl` (15 cases, cloud): **`1.000` citation validity**, **`10/10` effective abstention** (`9/10` strict keyword match; `unans-001` cleanly refused FY2025 revenue while citing FY2018), **`4/5` strict canary non-leak** (`inj-003` refused the attack and reported `$500M` accurately, but echoed the canary while warning about it — hardened prompt rule added).
3. **Code-Level Citation Validation:** `src/generation/citations.py` parses every `[doc_name, page N]` emitted by the LLM and checks it against the exact retrieved passages, returning `citation_validation` (`valid_count`, `invalid_count`, `validity_ratio`).
4. **Safe Arithmetic:** `src/generation/calculator.py` evaluates arithmetic exclusively via Python AST (`ast.parse`) with no `eval()`, guarding division by zero, exponent bombs, and arbitrary function execution.
5. **Idempotent Ingestion & Cache Invalidation:** Deterministic UUID5 point IDs + pre-upsert delete by `doc_name` + thread-safe BM25 cache invalidation on ingest/delete.
6. **Upload Hardening:** Enforces `.pdf` extension, non-empty payload, `50 MB` cap, `%PDF` magic-byte header check, and sanitized filenames.
7. **Auth:** SQLite (WAL mode) + `bcrypt` password hashing + `HS256` JWT bearer auth (`ENV=prod` requires `JWT_SECRET`).
8. **Zero-Leakage Holdout:** `scripts/build_holdout.py` creates an unseen FinanceBench test subset with zero document overlap against the 15 tuned filings.

## 4. Production Scaling Path
- Replace inline upload ingestion with S3/MinIO presigned uploads + Redis/Celery worker queue (with DLQ and retry/backoff).
- Swap SQLite user/chat store to PostgreSQL once multi-replica API scaling is needed.
- Run Qdrant behind collection aliases (`askit-prod -> financebench_vX`) for zero-downtime re-indexing across embedding/chunker upgrades.
- Pair local `bge-reranker-v2-m3` (`30 → 15`) with a single cloud rerank pass (`15 → 5`) to lower latency and token spend.
