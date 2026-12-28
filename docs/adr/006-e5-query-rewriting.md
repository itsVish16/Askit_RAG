# ADR-006: E5 Financial Query Rewriting & Quarter-Aware Routing

- **Date:** 2026-12-21
- **Status:** Accepted (Massive Stage-1 recall breakthrough: **`59/60` at `top-50`**)
- **LangSmith Run:** `e5-rewrite-stage1-1024-2b47df54`

## Problem Diagnosed
Zero-cost Stage-1 failure diagnosis (`backend/scripts/diagnose_failures.py`) revealed that nearly all `9` hard misses (`rank > 50`) were **vocabulary gaps between analyst questions and SEC filing terminology**, not bad embeddings or garbled tables:
- `"quick ratio"` → `Consolidated Balance Sheet`
- `"gross margin"` (Amex, Best Buy) → `Consolidated Statements of Income / Earnings`
- `"legal battles"` → `Item 3. Legal Proceedings`
- `"exclude impact of M&A"` → `Organic sales / Acquisitions / Divestitures`
- `"capital-intensive"` → Balance Sheet / Cash Flow / PP&E
- Router bug: `"Q2 of FY2023"` (`00807`) didn't match `3M_2023Q2_10Q`, searching all 3 3M filings.

## Change Made
1. **Quarter-aware routing** in `route_docs_from_query()` (`Q1`–`Q4` matching): exact single-doc routing jumped **`44/60 → 47/60`** while keeping **`60/60` (`100%`) recall**.
2. **Financial Query Rewriter** (`backend/src/retrieval/query_rewriter.py`): 1 cached LLM call produces:
   - `dense_query` (SEC filing section/statement terminology, persona filler removed)
   - `bm25_keywords` (`8–15` high-signal lexical tokens)
3. **3-way Weighted RRF (`rrf_k=60`):** `original dense (1.0)` + `rewritten dense (1.0)` + `keyword BM25 (0.35)`.

## Results (Stage-1 ONLY — No Reranker!)

| Metric | `e2e` *(no rewrite)* | **`e5-rewrite-stage1-1024`** | Delta |
|---|---:|---:|---:|
| `hit@5` | `0.3500` | **`0.5333`** | **`+0.1833`** |
| `recall@5` | `0.3333` | **`0.4972`** | **`+0.1639`** |
| `mrr@5` | `0.2325` | **`0.3783`** | **`+0.1458`** |
| `hit@10` | `0.5500` | **`0.7000`** | **`+0.1500`** |
| `recall@10` | `0.5000` | **`0.6806`** | **`+0.1806`** |
| `mrr@10` | `0.2607` | **`0.4011`** | **`+0.1404`** |
| `hit@20` | `0.7000` | **`0.8167`** | **`+0.1167`** |
| `hit@30` | `0.8000` | **`0.9333`** | **`+0.1333`** |
| **`hit@50`** | `0.8833` | **`0.9833` (`59/60`)** | **`+0.1000`** |
| **`recall@50`** | `0.8639` | **`0.9778`** | **`+0.1139`** |

## Operational Lesson (LangSmith Quota & Eval Resilience)
During `e6-rewrite-funnel-1024`, LangSmith returned `HTTP 429: Monthly unique traces usage limit exceeded` (free tier exhausted after ~15 experiment runs × nested traces). Upgraded `run_eval_v2.py` with **`--local-only`** mode (disables LangSmith upload, reads `financebench_subset.jsonl` directly, writes incremental per-question JSONL artifacts) so experimentation never stalls on third-party tracing quotas.

## Next Step
Run **`E6`** (`--use-rewrite --rerank-mode listwise|funnel`) in `--local-only` mode with `pool_k=50` (and benchmark `pool_k=30` for latency!) to capture the **`93.3%–98.3%`** Stage-1 ceiling into **`top-5` `hit@5` and E2E `correctness`**.

## Interview Talking Point
*"Instead of blindly swapping embedding models, I inspected the 9 queries missing `top-50` and saw they were all analyst-to-SEC terminology gaps (`quick ratio` vs `Balance Sheet`, `legal battles` vs `Legal Proceedings`). Adding a single cached query-rewriting step + quarter-aware routing + 3-way RRF jumped Stage-1 `Hit@50` from `88.3% → 98.3%` (`59/60`) and `Hit@5` from `35.0% → 53.3%` even before reranking. And hitting LangSmith's monthly trace limit prompted us to build a local-artifact eval mode with checkpointing so CI/experiments never block on vendor quotas."*
