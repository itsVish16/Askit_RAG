# ADR-004: E3 Metadata Routing, Clean BM25, and Reranking Ceiling Analysis

- **Date:** 2026-12-21
- **Status:** Accepted (`1024/128 + auto-filter` is the new Stage-1 champion; proceed to `E4` reranking)
- **LangSmith Runs:**
  - `e3b-dense-512-autofilter-014be5d7`
  - `e3c-dense-1024-autofilter-4df13b77`
  - `e2d-bm25-clean-1024-d1e7c5ca`
  - `e2e-hybrid-w025-1024-autofilter-9854d6cb`

## Hypothesis
1. Removing BM25 noise lets deterministic `auto-filter` (`route_docs_from_query`, 60/60 recall) capture most of the oracle `doc_name` gap measured in `E0`.
2. Measuring `hit@20 / @30 / @50` quantifies the exact headroom available to a Stage-2 reranker before paying any reranker compute/disk cost.
3. Stripping English stopwords and lowering `sparse_weight` to `0.25` recovers BM25 recall without drowning dense rankings.

## Results (`fetch_k=50`, Retrieval-Only)

| Exp | `hit@5` | `hit@10` | `hit@20` | `hit@30` | `hit@50` | `recall@50` | `mrr@10` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `e3b-dense-512-autofilter` | `0.3833` | `0.5667` | `0.6500` | `0.7667` | `0.8167` | `0.7972` | `0.2579` |
| **`e3c-dense-1024-autofilter`** | **`0.3833`** | **`0.6000`** | **`0.7000`** | `0.7667` | **`0.8833`** | **`0.8639`** | **`0.2787`** |
| `e2d-bm25-clean-1024` | `0.2833` | `0.3833` | `0.5167` | `0.5667` | `0.6500` | `0.6083` | `0.1987` |
| `e2e-hybrid-w025-1024-autofilter` | `0.3500` | `0.5500` | **`0.7000`** | **`0.8000`** | **`0.8833`** | **`0.8639`** | `0.2607` |

## Key Findings
1. **Huge reranking ceiling (`+50.0` pts!):** On `1024/128 + auto-filter`, `hit@5` is **`0.3833`** while **`hit@50` is `0.8833`** (`53/60` questions!). That means **half of the entire benchmark (`30/60`) is already retrieved** — just ranked at positions `#6–#50`.
2. **`1024/128` wins decisively over `512/64`:** `+3.3 pts` at `hit@10`, `+5.0 pts` at `hit@20`, **`+6.7 pts` at `hit@50`**, and `+0.0208` `mrr@10`.
3. **Stopwords + auto-filter fixed BM25 dramatically:** `hit@5` jumped `0.1500 → 0.2833` (`+13.3 pts`) and `hit@10` jumped `0.1833 → 0.3833` (`+20.0 pts`).
4. **Hybrid RRF helps Stage-1 recall, not Stage-1 top-5 precision:** Weighted RRF (`1.0 : 0.25`) boosted **`hit@30` from `0.7667 → 0.8000`** (`+3.3 pts`), tying `hit@50 = 0.8833`, while slightly trailing dense-only at `hit@5` (`0.3500` vs `0.3833`).

## Decision & Next Step
- Adopt **`1024/128` + `auto-filter`** as Stage-1 base.
- **Next (`E4`):** Add **Stage-2 Listwise LLM Reranking** via Nebius Token Factory (`0 MB` extra local disk — critical with `5.5 GiB` free!) over `pool=50` (and compare `dense` vs `hybrid w=0.25` as Stage-1 pools!). Measure both retrieval lift (`hit@5`, `mrr@5`) and full E2E `correctness` + `faithfulness` vs `e0-baseline` (`0.4333` / `0.8500`).

## Interview Talking Point
*"Before adding a reranker, I measured `Hit@50` and saw 88.3% vs 38.3% at `Hit@5` — proving a 50-point ranking gap existed inside our retrieved candidates. That quantitative bottleneck justified Stage-2 reranking far better than guessing, and led us to compare pure dense vs weighted hybrid as Stage-1 candidate generators."*
