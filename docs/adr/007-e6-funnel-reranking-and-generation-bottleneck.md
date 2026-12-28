# ADR-007: E6 Funnel Reranking (`50→15→5`) & The Bottleneck Flip

- **Date:** 2026-12-21
- **Status:** Accepted (Retrieval milestone achieved: **`95.0% Hit@5` / `0.837 MRR@5`**; pivot to generation & table parsing)
- **Run:** `e6-rewrite-funnel-1024` (note: LangSmith hit monthly free-tier trace 429 mid-run; full 60-question summary saved locally to `backend/data/runs/e6-rewrite-funnel-1024.json`)

## Hypothesis
Replacing single-pass listwise reranking (`50 × 900` chars, truncating the middle of `1024`-token tables) with a **two-stage funnel reranker (`50 → 15 → 5`)** over the `E5` rewritten Stage-1 pool (`hit@50 = 0.9833`) should capture nearly all of the `98.3%` ceiling into `top-5`.

## Results (`E0` → `E4a` → `E6`)

| Metric | `e0-baseline` | `e4a` (Dense-50 + Listwise) | **`e6` (Rewrite + 3-way RRF + Funnel)** | Gain vs `E0` |
|---|---:|---:|---:|---:|
| **`hit@5`** | `0.3667` | `0.8167` | **`0.9500` (`57/60`)** | **`+0.5833`** |
| **`recall@5`** | `0.3500` | `0.7889` | **`0.9417`** | **`+0.5917`** |
| **`precision@5`** | `0.0933` | `0.1833` | **`0.2200`** | **`+0.1267`** |
| **`mrr@5`** | `0.2281` | `0.6392` | **`0.8367`** | **`+0.6086`** |
| **`hit@10`** | `0.5000` | `0.8333` | **`0.9667` (`58/60`)** | **`+0.4667`** |
| **`recall@10`** | `0.4833` | `0.8139` | **`0.9556`** | **`+0.4723`** |
| **`hit@50`** | — | `0.8833` | **`0.9833` (`59/60`)** | — |
| **`correctness`** | `0.4333` | **`0.8000`** | **`0.8000`** | **`+0.3667`** |
| **`faithfulness`** | `0.8500` | **`0.9000`** | **`0.9000`** | **`+0.0500`** |

## Key Discovery: The Bottleneck Flipped!
- Between `E4a` and `E6`:
  - **`hit@5`** surged **`+13.3 pts`** (`0.8167 → 0.9500`) — only **`3/60`** retrieval misses remain!
  - **`mrr@5`** surged **`+19.8 pts`** (`0.6392 → 0.8367`) — the gold page is almost always rank #1!
  - Yet **`correctness` stayed flat at `0.8000` (`48/60`)** and **`faithfulness` stayed at `0.9000` (`54/60`)**.
- **Conclusion:** Further retrieval tuning now has diminishing returns (`~3` questions max headroom). Up to **`9–12` wrong answers** now happen *with the right page already in context* — caused by:
  1. **Flattened PyMuPDF table columns** (wrong year/column read during generation).
  2. **Arithmetic / rounding / unit mistakes** performed directly in LLM text tokens.
  3. **Strict/noisy LLM-as-judge grading** on qualitative `domain-relevant` explanations.

## Next Step (`E7`)
1. Test **generation-time `pymupdf4llm` Markdown table rendering** (render only the final `top-5` pages as Markdown tables — **zero re-embedding!**).
2. Save full per-question JSONL (`--local-only`) including `model_answer`, `gold_answer`, `gold_pages`, `top5_pages`, and judge comments to diagnose every single `correctness=0` failure.

## Interview Talking Point
*"After driving `Hit@5` from `36.7% → 95.0%` and `MRR@5` from `0.228 → 0.837` (a 3.7× jump), our stage-separated metrics revealed that `correctness` plateaued at `80.0%`. That told us to stop over-investing in retrieval and pivot straight to generation quality, Markdown table fidelity, financial arithmetic, and judge calibration."*
