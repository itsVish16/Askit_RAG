# ADR-001: E0 Baseline on FinanceBench 15-PDF Subset

- **Date:** 2026-12-21
- **Status:** Recorded (Baseline Floor)
- **Dataset:** `financebench-15docs-v1` (60 questions, 15 PDFs, 2,496 pages; `backend/data/processed/subset_manifest.json`)
- **LangSmith Runs:**
  - `e0-baseline-retrieval-fee3236f` (retrieval-only)
  - `e0-baseline-ec8891dc` (full E2E with Nebius generation + LLM-as-judge)

## Configuration
- **Parser:** PyMuPDF plain page text (`backend/src/ingestion/parser.py`)
- **Chunking:** Fixed token window `chunk_size=512`, `overlap=64` using `BAAI/bge-m3` tokenizer (`backend/src/ingestion/chunker.py`)
- **Embeddings:** Local `BAAI/bge-m3` dense (1024-d, CLS pooling + L2 norm, `fp16` on Apple Silicon MPS)
- **Vector DB:** Qdrant (Docker, cosine distance, payload indexes on `doc_name` & `page_number`)
- **Retrieval:** Dense top-`5` (plus `fetch_k=10` for `hit@10`/`recall@10` diagnostics)
- **Generation & Judge:** Nebius Token Factory (OpenAI-compatible API)

## Results

| Metric | Unfiltered (`e0-baseline`) | Oracle `doc_name` Filter | Delta |
|---|---:|---:|---:|
| `hit@5` | `0.3667` | `0.4167` | `+0.0500` |
| `recall@5` | `0.3500` | `0.3917` | `+0.0417` |
| `precision@5` | `0.0933` | `0.1067` | `+0.0134` |
| `mrr@5` | `0.2281` | `0.2678` | `+0.0397` |
| `hit@10` | `0.5000` | `0.5833` | `+0.0833` |
| `recall@10` | `0.4833` | `0.5583` | `+0.0750` |
| `mrr@10` | `0.2458` | `0.2902` | `+0.0444` |
| `correctness` | `0.4333` | — | — |
| `faithfulness` | `0.8500` | — | — |

## Diagnosis & Next Experiment Hypothesis
- **Primary bottleneck is retrieval, not generation faithfulness:** The generator stays grounded (`0.8500` faithfulness) and answers correctly slightly more often than the exact target page appears in top-5 (`0.4333` vs `0.3667`).
- **Three clear failure sources to attack one variable at a time:**
  1. **Chunking (`E1`):** Fixed `512`-token windows split financial statements away from headers/years; test `1024/128` and full-page chunks (`BGE-M3` supports up to 8192 tokens).
  2. **Table Parsing (`E2`):** Plain PyMuPDF text flattens table columns; test `pymupdf4llm` Markdown tables.
  3. **Hybrid Retrieval (`E3`) & Metadata Filter (`E4`) & Reranking (`E5`):** Lexical matching for exact metrics/years, query-extracted `doc_name` filters (`+5.0` to `+8.3` pt headroom), and reranking (`+16.6` pt top-5 → top-10 gap).

## Interview Talking Points
- *"Why run an oracle `doc_name` filter right after baseline?"* — It separates **corpus-level routing errors** (wrong filing) from **within-document retrieval errors** (wrong page/table inside the right filing), so we spend effort where the real headroom is (`+41.7%` hard misses inside the right PDF vs `+5.0%` wrong-PDF misses at `k=5`).
