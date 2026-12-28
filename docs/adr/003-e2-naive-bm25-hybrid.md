# ADR-003: E2 Naive BM25 + 1:1 Hybrid RRF Regression

- **Date:** 2026-12-21
- **Status:** Rejected (Naive 1:1 raw-query BM25 RRF)
- **LangSmith Runs:**
  - `e2a-bm25-512-adb65df2`
  - `e2b-hybrid-512-5caf8176`
  - `e2c-hybrid-1024-f48e950b`
  - `e3a-hybrid-512-autofilter-b911dccc`

## Hypothesis
Adding lexical BM25 retrieval fused with dense `BGE-M3` via Reciprocal Rank Fusion (`rrf_k=60`, weights `1.0 : 1.0`) should improve recall on exact financial terms, numbers, and years.

## Results (Unfiltered unless noted, Retrieval-Only)

| Exp | Retriever | Chunks | `hit@5` | `recall@5` | `hit@10` | `recall@10` | `mrr@10` | Delta `hit@5` vs Dense |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `e0-baseline` | Dense only | `512/64` | **`0.3667`** | **`0.3500`** | `0.5000` | `0.4833` | `0.2458` | — |
| `e1b-chunk-1024` | Dense only | `1024/128` | `0.3500` | `0.3250` | **`0.5333`** | **`0.5000`** | **`0.2536`** | — |
| `e2a-bm25-512` | BM25 only | `512/64` | `0.1500` | `0.1500` | `0.1833` | `0.1833` | `0.0937` | `-0.2167` |
| `e2b-hybrid-512` | 1:1 RRF | `512/64` | `0.2667` | `0.2583` | `0.4333` | `0.4167` | `0.1998` | **`-0.1000`** |
| `e2c-hybrid-1024` | 1:1 RRF | `1024/128` | `0.2500` | `0.2417` | `0.4333` | `0.4000` | `0.1678` | **`-0.1000`** |
| `e3a-hybrid-512-autofilter` | 1:1 RRF + filter | `512/64` | `0.2667` | `0.2500` | `0.4333` | `0.4083` | `0.2028` | `-0.1000` |

## Root Cause Analysis
1. **Huge quality asymmetry:** Raw `BM25` (`hit@5 = 0.1500`) is **2.4× weaker** than dense `BGE-M3` (`0.3667`). Equal `1.0 : 1.0` RRF weights let noisy rank-1/2/3 BM25 chunks outscore strong dense chunks!
2. **Why raw BM25 failed on FinanceBench:**
   - Questions contain heavy persona/instruction boilerplate (*"Assume that you are a public equities analyst. Answer the following question by primarily using information..."*, *"Answer in USD billions"*). Without stopword stripping or keyword extraction, BM25 scores generic phrasing instead of financial line items.
   - Financial terminology mismatch (e.g., `"PPNE"` vs `"Property, plant and equipment"`), where dense embeddings bridge synonyms naturally.
3. **Methodological catch:** Combining `hybrid + auto-filter` in `e3a` before isolating `dense + auto-filter` hid the gain from metadata routing behind BM25 noise.

## Decision & Next Steps
- **Reject** equal-weight raw-query BM25 RRF.
- **Next:**
  1. Isolate **`dense + --auto-filter`** cleanly on both `512/64` and `1024/128`, and measure `hit@20 / @30 / @50` to find the true **reranking ceiling**.
  2. Clean up BM25 tokenization (stopword removal + finance keyword query) and sweep **`sparse_weight`** (`0.2`, `0.3`) before deciding whether to keep hybrid BM25 or use `BGE-M3`'s native sparse weights / query rewriting.

## Interview Talking Point
*"Hybrid search isn't automatically better than dense search. When we added BM25 with equal 1:1 RRF weights on FinanceBench, Hit@5 dropped 10 points (36.7% → 26.7%) because persona-heavy questions and acronyms caused BM25 alone to hit only 15%. Measuring each retriever separately before fusing taught us to fix the sparse query and down-weight/tune fusion rather than blindly trusting boilerplate hybrid recipes."*
