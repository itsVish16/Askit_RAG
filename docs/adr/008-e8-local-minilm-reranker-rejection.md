# ADR-008: Reject Local `ms-marco-MiniLM-L-6-v2` Reranker (-15.0 pts `hit@5`)

- **Date:** 2026-12-23
- **Status:** Rejected (Wrong domain & 512-token truncation hurt retrieval severely)
- **Artifacts:** `backend/data/runs/e8a-local-minilm-rerank-60.json`, `backend/data/runs/e8b-local-smoke10.json`

## Hypothesis
To eliminate the `~19k`-token/query cost of the Stage-2 LLM funnel reranker, test a tiny (`~90 MB`), free local cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) over the exact same `E5` Stage-1 pool (`hit@50 = 0.9833`).

## Results (Same `E5` Stage-1 Pool: `hit@50 = 0.9833`)

| Exp | Stage-2 Reranker | Cost | `hit@5` | `hit@10` | `hit@20` | `hit@30` | `mrr@5` | `mrr@10` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `e5-rewrite-stage1-1024` | **None** *(raw RRF!)* | `$0.00` | `0.5333` | `0.7000` | `0.8167` | `0.9333` | `0.3783` | `0.4011` |
| **`e8a-local-minilm-rerank-60`** | **`ms-marco-MiniLM-L-6-v2`** | **`$0.00`** | **`0.3833`** | **`0.4833`** | **`0.6833`** | **`0.8333`** | **`0.2183`** | **`0.2331`** |
| `e6-rewrite-funnel-1024` | LLM Funnel (`50→15→5`) | Cloud | **`0.9500`** | **`0.9667`** | **`0.9667`** | **`0.9667`** | **`0.8367`** | **`0.8387`** |

## Root Cause (Confirmed in Isolation — Zero Code Bug)
Reproduced on `3M_2018_10K` (`financebench_id_03029`, FY2018 CapEx from Cash Flow Statement) in `float32` on CPU:
- `page 46` (MD&A prose mentioning `"capital spending"`): logit **`-1.2573`** → **rank #1**
- `page 59` (actual Consolidated Statement of Cash Flows table): logit **`-4.7163`** → **rank #2**

Why it failed:
1. **Domain mismatch:** `ms-marco-MiniLM-L-6-v2` is trained on short Bing web-search prose snippets, so it strongly prefers narrative MD&A prose over dense numeric SEC financial tables.
2. **512-token truncation:** Drops the second half of our `1024`-token financial statements.

## Additional Observation (`lfm2.5-2.6b-mlx` on Bionic)
On the 10-question smoke test (`e8b-local-smoke10`):
- Latency was `p50=238.7s / q` (`~950–1,600` completion tokens × 3 sequential calls: generate + 2 judge calls on a single 2.6B model).
- Small model also misdefined domain acronym `PPNE` as `"Net Profit Before Interest and Taxes"`.
- **Takeaway:** Use `lfm2.5-2.6b-mlx` strictly for quick functional/API/UI smoke checks (1 query at a time), NOT for multi-step financial math eval or LLM-as-judge grading.

## Decision & Next Step
- **Reject** `ms-marco-MiniLM-L-6-v2` for FinanceBench.
- **Next:** Test **`BAAI/bge-reranker-v2-m3`** (same model family as `BGE-M3`, supports `8192`-token context, ~2.2 GB — fits inside `11 GiB` free disk) with `--retrieval-only --rerank-max-length 1024` (+ optional `--rerank-use-rewrite`), and compare directly against `e5` (`0.5333`) and `e6` (`0.9500`) for **`$0.00`**!

## Interview Talking Point
*"Not all cross-encoders help RAG. Swapping our LLM funnel reranker for a free 90 MB `ms-marco-MiniLM-L-6-v2` cross-encoder actually dropped `Hit@5` by **-15 points** vs no reranker at all (`0.533 → 0.383`). Root-cause inspection proved it wasn't a bug: MS MARCO's web-prose reranker scored narrative MD&A text 3.46 logits higher than the actual Cash Flow Statement table, and truncated our 1024-token pages at 512 tokens. That's why we match reranker architecture and context length to the document domain before shipping."*
