# ADR-002: E1 Chunk Size Sweep (256 vs 512 vs 1024)

- **Date:** 2026-12-21
- **Status:** Accepted (Keep **both `512/64` and `1024/128`** for hybrid/rerank comparison; **reject `256/32`**)
- **LangSmith Runs:**
  - `e1a-chunk-256-341bb0c4`
  - `e0-baseline-retrieval-fee3236f` (`512/64`)
  - `e1b-chunk-1024-04e171a8`

## Hypothesis
Fixed `512`-token windows split financial statements away from titles, units, and year headers. Larger windows (`1024/128`) should improve recall, while smaller windows (`256/32`) should hurt financial recall.

## Results (Unfiltered, Retrieval-Only)

| Chunk / Overlap | Chunks | Embed Time (MPS) | `hit@5` | `recall@5` | `hit@10` | `recall@10` | `mrr@10` | `precision@5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `256 / 32` | `9,024` | `691.7s` | `0.3167` | `0.2917` | `0.4167` | `0.4000` | `0.2376` | `0.0933` |
| **`512 / 64` (E0)** | — | — | **`0.3667`** | **`0.3500`** | `0.5000` | `0.4833` | `0.2458` | **`0.0933`** |
| **`1024 / 128`** | `2,980` | `1044.7s` | `0.3500` | `0.3250` | **`0.5333`** | **`0.5000`** | **`0.2536`** | `0.0733` |

## Analysis
1. **`256/32` clearly fails:** `-5.0 pts` `hit@5` and `-8.3 pts` `hit@10` vs `512`. Small chunks shred tables away from headers and footnotes.
2. **`512/64` vs `1024/128` is a precision-vs-recall trade-off:**
   - `512/64` keeps dense vectors focused → slightly higher `hit@5` (`0.3667` vs `0.3500`).
   - `1024/128` collapses most 10-K pages into ~1 chunk per page (`BOEING`: 190 pages → 190 chunks; `PEPSICO`: 503 pages → 506 chunks) → preserves whole statements → higher `hit@10` (`0.5333` vs `0.5000`) and `mrr@10`.
   - **Metric nuance:** `precision@5` is lower for `1024` (`0.0733` vs `0.0933`) partly because `1024` puts ~1 chunk per page, so only 1 chunk per target page *can* match. Use **`hit@k` / `recall@k` / `mrr@k`** as primary cross-chunk-size metrics.
3. **Performance finding:** Unsorted batches padded shorter pages up to `1024` tokens, making `2,980` chunks take `1044.7s` on MPS. Added length-sorted batching in `embedder.py` for future re-ingestion runs.

## Next Step
Before re-embedding anything, test **zero-re-embedding** levers against both existing collections (`512/64` and `1024/128`):
- **E2:** Hybrid Dense + BM25 (Reciprocal Rank Fusion)
- **E3:** Query-extracted `company` / `year` metadata filtering
- **E4:** Reranking (`pool=30 -> top_k=5`)
