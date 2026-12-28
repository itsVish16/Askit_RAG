# ADR-005: E4 Stage-2 Listwise LLM Reranking (Dense vs Hybrid Stage-1)

- **Date:** 2026-12-21
- **Status:** Accepted (Major accuracy win; **latency trade-off flagged for optimization**)
- **LangSmith Runs:**
  - `e4a-rerank-dense50-1024-f18e6684` (full E2E, `11:32`, `max_concurrency=2`)
  - `e4b-rerank-hybrid50-1024-809d6491` (retrieval+rerank, `10:12`, `max_concurrency=2`)

## Hypothesis
Because `E3` revealed a `+50.0 pt` gap between `hit@5` (`0.3833`) and `hit@50` (`0.8833`), adding a Stage-2 listwise LLM reranker over `top-50` candidates should dramatically lift `hit@5`, `mrr@5`, and end-to-end `correctness`. Weighted hybrid (`1.0 : 0.25`) should outperform dense-only as a Stage-1 candidate generator once reranked.

## Results

| Metric | `e0-baseline` | `e4a` (Dense-50 + Rerank) | **`e4b` (Hybrid-50 + Rerank)** | Gain vs `E0` |
|---|---:|---:|---:|---:|
| `hit@5` | `0.3667` | **`0.8167`** | **`0.8167`** | **`+0.4500`** |
| `recall@5` | `0.3500` | **`0.7889`** | **`0.7889`** | **`+0.4389`** |
| `precision@5` | `0.0933` | **`0.1833`** | **`0.1833`** | **`+0.0900`** |
| `mrr@5` | `0.2281` | `0.6392` | **`0.6736`** | **`+0.4455`** |
| `hit@10` | `0.5000` | `0.8333` | **`0.8500`** | **`+0.3500`** |
| `recall@10` | `0.4833` | `0.8139` | **`0.8306`** | **`+0.3473`** |
| `mrr@10` | `0.2458` | `0.6415` | **`0.6784`** | **`+0.4326`** |
| `correctness` | `0.4333` | **`0.8000`** | *(pending)* | **`+0.3667`** |
| `faithfulness` | `0.8500` | **`0.9000`** | *(pending)* | **`+0.0500`** |

## Key Findings
1. **Captured 92% of the theoretical `hit@50` ceiling (`0.8167 / 0.8833`):** Moving from 1-stage bi-encoder to 2-stage retrieve-then-rerank lifted `hit@5` from `36.7% → 81.7%` and nearly doubled end-to-end `correctness` (`43.3% → 80.0%`).
2. **Weighted Hybrid (`1.0:0.25`) beats Dense as a Stage-1 pool once reranked:**
   - Even though `e2e` lagged dense at Stage-1 `top-5`, after reranking `e4b` beat `e4a` on **`mrr@5` (`+0.0344`)**, **`hit@10` (`+0.0167`)**, **`recall@10` (`+0.0167`)**, and **`mrr@10` (`+0.0369`)**.
   - Lesson: evaluate Stage-1 retrievers on **pool recall (`@30/@50`)**, not only `top-5` precision, when a reranker follows!
3. **Production latency trade-off (`~10–11.5s / query`):** Listwise LLM reranking of 50×900-char snippets adds ~`10s` of wall-clock latency per query (`60it` took `10:12` at concurrency 2). For production serving, benchmark smaller pools (`pool_k=30`), shorter snippets (`500` chars), or a dedicated hosted rerank API (e.g., Qwen3/BGE reranker endpoint) to cut latency by ~5–10× while keeping accuracy.

## Decision
- **Adopt** `1024/128` + `auto-filter` + `weighted hybrid RRF (1.0:0.25)` + `Stage-2 reranking` as the winning FinanceBench architecture.
- **Next options:**
  1. Run full E2E (`correctness` + `faithfulness`) on `e4b` (and benchmark `pool=30, snippet=500` for latency vs accuracy).
  2. Wire the winning pipeline into **FastAPI endpoints** (`backend/src/api/`), then build the **frontend** and **production system design** layer.
  3. Expand modalities (table-aware parsing via `pymupdf4llm`, codebase AST search, images/scans).

## Interview Talking Point
*"On FinanceBench, naive 1:1 hybrid RRF hurt `Hit@5` by -10 points. After stripping stopwords, down-weighting BM25 to `0.25`, and adding a Stage-2 listwise reranker over `top-50` candidates, hybrid Stage-1 beat dense Stage-1 on `MRR@5` (`0.6736` vs `0.6392`) and `Hit@10` (`0.8500` vs `0.8333`). Overall `Hit@5` jumped from `36.7% → 81.7%`, `Correctness` from `43.3% → 80.0%`, and `Faithfulness` from `85.0% → 90.0%`. I also flagged the `~10s/query` LLM-reranker latency trade-off and planned a dedicated rerank endpoint / smaller pool for production."*
