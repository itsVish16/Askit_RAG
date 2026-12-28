# Experiment Log — Askit RAG (FinanceBench 15-PDF Subset)

Dataset: `financebench-15docs-v1` (60 verified questions across 15 filings / 2,496 pages; 0-indexed PyMuPDF page matching; `73/73` evidence entries verified).

| Exp | Config | Collection | `hit@5` | `recall@5` | `precision@5` | `mrr@5` | `hit@10` | `recall@10` | `hit@50` | `correctness` | `faithfulness` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `e0-baseline` | Dense `512/64`, unfiltered | `e0_baseline` | `0.3667` | `0.3500` | `0.0933` | `0.2281` | `0.5000` | `0.4833` | — | `0.4333` | `0.8500` |
| `e0-oracle-doc-filter` | Dense `512/64`, oracle `doc_name` | `e0_baseline` | `0.4167` | `0.3917` | `0.1067` | `0.2678` | `0.5833` | `0.5583` | — | — | — |
| `e1a-chunk-256` | Dense `256/32`, unfiltered | `e1_256` | `0.3167` | `0.2917` | `0.0933` | `0.2236` | `0.4167` | `0.4000` | — | — | — |
| `e1b-chunk-1024` | Dense `1024/128`, unfiltered | `e1_1024` | `0.3500` | `0.3250` | `0.0733` | `0.2281` | `0.5333` | `0.5000` | — | — | — |
| `e2a-bm25-512` | Raw BM25 only (no filter/stopwords) | `e0_baseline` | `0.1500` | `0.1500` | `0.0400` | `0.0894` | `0.1833` | `0.1833` | — | — | — |
| `e2b-hybrid-512` | 1:1 RRF (`dense + raw BM25`) | `e0_baseline` | `0.2667` | `0.2583` | `0.0667` | `0.1789` | `0.4333` | `0.4167` | — | — | — |
| `e2c-hybrid-1024` | 1:1 RRF (`dense + raw BM25`) | `e1_1024` | `0.2500` | `0.2417` | `0.0500` | `0.1422` | `0.4333` | `0.4000` | — | — | — |
| `e2d-bm25-clean-1024` | Stopwords BM25 + auto-filter | `e1_1024` | `0.2833` | `0.2750` | `0.0567` | `0.1850` | `0.3833` | `0.3750` | `0.6500` | — | — |
| `e3a-hybrid-512-autofilter` | 1:1 RRF + auto-filter | `e0_baseline` | `0.2667` | `0.2500` | `0.0667` | `0.1825` | `0.4333` | `0.4083` | — | — | — |
| `e3b-dense-512-autofilter` | Dense `512/64` + auto-filter | `e0_baseline` | `0.3833` | `0.3583` | `0.0967` | `0.2336` | `0.5667` | `0.5417` | `0.8167` | — | — |
| `e3c-dense-1024-autofilter` | Dense `1024/128` + auto-filter | `e1_1024` | `0.3833` | `0.3500` | `0.0800` | `0.2494` | `0.6000` | `0.5667` | `0.8833` | — | — |
| `e2e-hybrid-w025-1024-autofilter` | Weighted RRF (`1.0:0.25`) + auto-filter | `e1_1024` | `0.3500` | `0.3333` | `0.0767` | `0.2325` | `0.5500` | `0.5000` | `0.8833` | — | — |
| `e4a-rerank-dense50-1024` | Stage-1 dense (`pool=50`) + listwise rerank | `e1_1024` | `0.8167` | `0.7889` | `0.1833` | `0.6392` | `0.8333` | `0.8139` | `0.8833` | `0.8000` | `0.9000` |
| `e4b-rerank-hybrid50-1024` | Stage-1 hybrid (`1.0:0.25`, `pool=50`) + listwise rerank | `e1_1024` | `0.8167` | `0.7889` | `0.1833` | `0.6736` | `0.8500` | `0.8306` | `0.8833` | — | — |
| `e5-rewrite-stage1-1024` | Quarter filter + SEC query rewrite + 3-way RRF (no rerank) | `e1_1024` | `0.5333` | `0.4972` | `0.1167` | `0.3783` | `0.7000` | `0.6806` | `0.9833` | — | — |
| `e6-rewrite-funnel-1024` | Rewrite + 3-way RRF + funnel rerank (`50→15→5`) | `e1_1024` | **`0.9500`** | **`0.9417`** | **`0.2200`** | **`0.8367`** | **`0.9667`** | **`0.9556`** | **`0.9833`** | `0.8000` | `0.9000` |
| `e7-rewrite-funnel-mdtables` *(38/60 checkpoint)* | Same as `e6` + late `pymupdf4llm` Markdown tables | `e1_1024` | `0.9474` | `0.9474` | — | `0.8136` | `0.9737` | — | `1.0000` | **`0.8684`** | **`0.9737`** |
| `e8a-local-minilm-rerank-60` | `E5` Stage-1 + `ms-marco-MiniLM-L-6-v2` (90 MB, 512-tok) | `e1_1024` | `0.3833` | `0.3500` | `0.0767` | `0.2183` | `0.4833` | `0.4500` | `0.9833` | — | — |
| `e8c-bge-reranker-v2-m3-30` | `E5` Stage-1 (`pool=30`) + `bge-reranker-v2-m3` (raw Q, `512` tok, `3.9s/q`) | `e1_1024` | `0.4833` | `0.4833` | `0.1033` | `0.3100` | `0.6833` | `0.6472` | `0.9667` *(at @30)* | — | — |
| **`e8d-bge-reranker-v2-m3-rewritten`** | `E5` Stage-1 (`pool=30`) + `bge-reranker-v2-m3` (**SEC-rewritten Q**, `512` tok, `4.0s/q`) | `e1_1024` | **`0.5667`** | **`0.5278`** | **`0.1233`** | **`0.4500`** | **`0.7167`** | **`0.6833`** | **`0.9667`** *(at @30)* | — | — |

## Full-150 Open-Source FinanceBench Benchmark (`84` PDFs, `32` Companies, `12,013` Pages, `14,807` Chunks)

Collection: `financebench_full150_1024` (`1024/128` chunks, `BAAI/bge-m3`, dynamic 32-company router with `150/150` recall; `0/189` gold evidence pages have `<100` chars).

| Run | Config | `k` | `hit@k` | `recall@k` | `mrr@10` | `correctness` | `faithfulness` | `tuned` (`60`) | `unseen` (`90`) | Gen cost | `p50` / `p95` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full150-final-e2e` (v1) | Rewrite + RRF (`1.0:1.0:0.35`) + single-pass `bge-reranker-v2-m3` + MD tables | `5` | `0.7000` | `0.6778` | `0.5717` | `0.7133` | **`0.9667`** | `0.5833` | `0.8000` | **`$0.49`** | `11.8s` / `34.7s` |
| `replay: bm25_syn_only` | Financial synonym BM25 only (no dense, no rerank) | `5` | `0.6733` | — | — | — | — | `0.5500` *(h@5)* | `0.7600` *(h@5)* | `$0` | `<1s` |
| `replay: d05_dr10_bsyn10_k30` | Weighted RRF (`0.5:1.0:1.0`, `k=30`), no rerank (`hit@50=0.9867`) | `5` | `0.7533` | — | — | — | — | `0.6300` *(h@5)* | `0.8300` *(h@5)* | `$0` | `<1s` |
| `s2b: s2b_max_only` | Small-to-big `bge-reranker-v2-m3` (1400-char windows, max pool) | `5` | `0.7400` | — | — | — | — | `0.6500` *(h@5)* | `0.8000` *(h@5)* | `$0` | local MPS |
| `full150-v2-e2e` (v2) | `bm25_syn` + `s2b` RRF blend (`1.0:0.7`) + tightened prompt + MD tables | `5` | `0.7867` | `0.7478` | `0.5905` | `0.7067` | `0.9667` | `0.6333` | `0.7556` | `$0.51` | `5.3s` / `22.7s` |
| **`full150-v3-k10` (v3)** | **Same as v2, `top_k=10` (deduped MD pages)** | **`10`** | **`0.8667`** | **`0.8433`** | **`0.5905`** | **`0.8067`** | `0.9600` | **`0.7500`** | **`0.8444`** | `$0.90` | **`4.7s` / `8.6s`** |

### Diagnostic Findings on `full150`
- **Error taxonomy (`full150-final-e2e`, `43` errors):** `18` `ranking_failure` (`41.9%`), `11` `numerical_reasoning` (`25.6%`), `6` `candidate_retrieval` (`14.0%`), `4` `eval_or_rounding`, `3` `generation_or_definition`, `1` `generation_unfaithful`, `0` `document_routing`.
- **Oracle eval (`19` `hit@5=1, corr=0` misses, `$0.023`):** `12/19` (`63.2%`) flipped to correct with clean gold evidence.
- **`v3` by question type (`n=50` each):** `metrics-generated` **`100%` Hit@10 / `88%` corr**, `domain-relevant` **`82%` / `78%`**, `novel-generated` **`78%` / `76%`** (`100%` faithfulness).
- **See:** [ADR-010](adr/010-full150-s2b-and-multipage-k10.md).

## Key Phase Transition After `E6` (60-q Subset)
- **Retrieval is now solved on this benchmark:**
  - `hit@5`: `0.3667` → **`0.9500`** (`57/60`, **`+58.3 pts`**, `2.6×`)
  - `recall@5`: `0.3500` → **`0.9417`** (**`+59.2 pts`**)
  - `mrr@5`: `0.2281` → **`0.8367`** (**`+60.9 pts`**, **`3.7×`**)
  - `hit@10`: `0.5000` → **`0.9667`** (`58/60`, **`+46.7 pts`**)
  - `precision@5`: `0.0933` → **`0.2200`** (**`2.4×`**)
- **The bottleneck flipped 180° from retrieval to generation / table parsing / arithmetic / judge:** Retrieval jumped `+13.3 pts` (`e4a 0.8167 → e6 0.9500`), yet `correctness` plateaued at `0.8000` (`48/60`).
- **`E7` confirmed the hypothesis:** late `pymupdf4llm` Markdown tables lifted correctness from `0.8000 → 0.8684` (`38/60` checkpoint) and faithfulness from `0.9000 → 0.9737`.
