# ADR-009: `BAAI/bge-reranker-v2-m3` (Raw vs Rewritten) & Two-Tier Cost Cascade

- **Date:** 2026-12-25
- **Status:** Accepted (Free local reranker tier; informs cost-optimized production cascade)
- **Artifacts:**
  - `backend/data/runs/e8c-bge-reranker-v2-m3-30.json` / `.jsonl`
  - `backend/data/runs/e8d-bge-reranker-v2-m3-rewritten.json` / `.jsonl`

## Optimization Applied First
- Two-phase MPS execution (retrieve all 60 Stage-1 pools with `BGE-M3` in **`4.2–5.0s`**, unload `BGE-M3` + `empty_cache()`, then load `bge-reranker-v2-m3` alone in RAM) + length-sorted batching (`batch_size=4`).
- Cut total 60-question wall-clock time from **`>1 hour` → `4.0 minutes` (`p50 = 3.9–4.0s/q`, `p95 = 4.5s/q`)**.

## Results (`E5` Stage-1 `pool_k=30`, `max_length=512`, `$0.00`)

| Exp | Reranker Query | `hit@5` | `hit@10` | `hit@20` | `hit@30` | `mrr@5` | `mrr@10` |
|---|---|---:|---:|---:|---:|---:|---:|
| `e5-rewrite-stage1-1024` | *(no reranker)* | `0.5333` | `0.7000` | `0.8167` | `0.9333` | `0.3783` | `0.4011` |
| `e8a-local-minilm-rerank-60` | `MiniLM` (raw Q) | `0.3833` | `0.4833` | `0.6833` | `0.8333` | `0.2183` | `0.2331` |
| `e8c-bge-reranker-v2-m3-30` | `bge-reranker-v2-m3` (raw Q) | `0.4833` | `0.6833` | `0.8333` | `0.9667` | `0.3100` | `0.3360` |
| **`e8d-bge-reranker-v2-m3-rewritten`** | **`bge-reranker-v2-m3` (SEC rewrite)** | **`0.5667`** | **`0.7167`** | **`0.8667`** | **`0.9667`** | **`0.4500`** | **`0.4677`** |
| `e6-rewrite-funnel-1024` | Cloud LLM Funnel (`50→15→5`) | **`0.9500`** | **`0.9667`** | **`0.9667`** | **`0.9667`** | **`0.8367`** | **`0.8387`** |

## Complementary Signal Discovery (`e8c` vs `e8d`)
- Both hit `@5`: `22 / 60`
- Only `e8c` *(raw Q)* hit `@5`: **`7 / 60`** (preserves exact wording/entities)
- Only `e8d` *(SEC rewrite)* hit `@5`: **`12 / 60`** (bridges analyst terms like `quick ratio` / `capital-intensive`)
- **Union `hit@5` = `41 / 60` (`0.6833`)** · **Union `hit@10` = `48 / 60` (`0.8000`)**
- Simple simulated RRF over just the `top-5` outputs already lifted `hit@5` to **`0.5833` (`35/60`)**.

## Architectural Takeaway (3-Tier Cost/Accuracy Curve)
1. **Free Dev / Testing (`$0.00`, `~4s/q`):** `bge-reranker-v2-m3` on rewritten queries gives `0.5667 Hit@5` / `0.4500 MRR@5` / **`0.8667 Hit@20`**.
2. **Production Cost-Optimized Cascade:** Use local `bge-reranker-v2-m3` (`$0`) to shrink `30–50 → 12–15`, then run **one** cloud LLM rerank pass over just those `12–15` candidates (eliminates Pass 1 completely, cutting cloud rerank tokens heavily!).
3. **Max-Accuracy Cloud Reference (`e6` / `e7`):** Full LLM Funnel (`50→15→5`) + late `pymupdf4llm` Markdown tables (`0.9500 Hit@5`, `0.8367 MRR@5`, `0.8684 Correctness`, `0.9737 Faithfulness` on `38/60` checkpoint).
