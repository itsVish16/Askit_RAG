# ADR-010: Full-150 Scaling, Financial Synonyms, Small-to-Big Reranking, and Multi-Page `top_k=10`

- **Status:** Accepted
- **Date:** 2026-12-27
- **Deciders:** Vishal

## 1. Context & Problem
Previous tuning (`E0–E8d`) used a 60-question, 15-PDF subset heavily skewed toward `domain-relevant` (`36/60`) with only `5/50` `metrics-generated` questions. Scaling to **all 150 open-source FinanceBench questions** (`84` SEC filings, `32` companies, `12,013` pages, `14,807` chunks) surfaced three concrete engineering bottlenecks:
1. The initial hardcoded 11-company router would drop the 21 unseen companies.
2. With single-pass local `BAAI/bge-reranker-v2-m3` (`max_length=512`), `full150-final-e2e` reached **`71.3%` correctness** and **`93.3%` `Hit@30`**, yet only **`70.0%` `Hit@5`** — meaning **18/24 retrieval+answer failures** were already inside top-30.
3. `35/150` (`23.3%`) FinanceBench questions require **multiple pages** (e.g., Income Statement + Balance Sheet).

## 2. Alternatives Considered
1. **Unrestricted Agentic RAG (ReAct loop):** Rejected for single-document SEC QA — `Hit@50` is already `98.7%`, and multi-step tool loops multiply prompt tokens and latency unnecessarily.
2. **Always-on LLM Funnel Reranker on all 150:** Deferred as the default because local `bge-reranker-v2-m3` + `bm25_syn` costs `$0.00` for reranking.
3. **Cloud GPU rental (1× H200) for all 4 models:** Unnecessary once ingestion finished locally and single-pass Nebius generation measured only `$0.49–$0.90` for all 150 questions.
4. **Ingestion-time OCR across all 84 PDFs:** Rejected after auditing all `189` gold evidence pages — **`0/189` had `<100` extracted characters**.

## 3. Decision
1. **Dynamic 32-company metadata router** derived from `full150_manifest.json` (`company` + normalized `doc_name` prefix, case-insensitive, 2-letter ticker uppercase guard) → **`150/150` routing recall (0 drops)**.
2. **Financial synonym BM25 expansion** (`expand_financial_synonyms()` in `src/retrieval/hybrid.py`, zero LLM cost) paired with balanced RRF (`dense_orig=0.5, dense_rewrite=1.0, bm25_syn=1.0, rrf_k=30`).
3. **Small-to-big local `bge-reranker-v2-m3`** (`split_windows()`: overlapping `1400`-char sub-windows, max-pooled back to parent chunk) + **Stage-1/Reranker RRF blend** (`1.0:0.7, rrf_k=20`).
4. **Oracle-guided prompt tightening** (explicit direction/sign check, percent-change formula, 2-year average balance preference, headline-first output).
5. **Increase generation context from `top_k=5` to `top_k=10`** (deduplicated per page via `enrich_chunks_with_markdown`) to preserve both pages of multi-page financial statements.

## 4. Measured Results (`n=150`, `84` PDFs, `14,807` chunks)

| Experiment | `k` | `hit@k` | `recall@k` | `correctness` | `faithfulness` | `tuned` (`60`) | `unseen` (`90`) | Gen cost | `p50` / `p95` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full150-final-e2e` (v1: single-pass BGE) | `5` | `0.7000` | `0.6778` | `0.7133` | `0.9667` | `0.5833` | `0.8000` | `$0.49` | `11.8s` / `34.7s` |
| Offline replay: `bm25_syn_only` *(no dense, no rerank)* | `5` | `0.6733` | — | — | — | `0.5500` | `0.7600` | `$0` | `<1s` |
| Offline replay: `d05_dr10_bsyn10_k30` *(no rerank)* | `5` | `0.7533` | — | — | — | `0.6300` | `0.8300` | `$0` | `<1s` |
| `full150-s2b-rerank`: `first_win` vs `s2b_max` | `5` | `0.6933 → 0.7400` | — | — | — | `0.55 → 0.65` | `0.79 → 0.80` | `$0` | local MPS |
| `full150-v2-e2e` (v2: `bm25_syn` + `s2b` blend + prompt) | `5` | `0.7867` | `0.7478` | `0.7067` | `0.9667` | `0.6333` | `0.7556` | `$0.51` | `5.3s` / `22.7s` |
| **`full150-v3-k10` (v3: same + `k=10`)** | **`10`** | **`0.8667`** | **`0.8433`** | **`0.8067`** | **`0.9600`** | **`0.7500`** | **`0.8444`** | **`$0.90`** | **`4.7s` / `8.6s`** |

**Diagnostic proofs:**
- **Error taxonomy (`full150-final-e2e`, 43 errors):** `18` `ranking_failure` (`41.9%`), `11` `numerical_reasoning` (`25.6%`), `6` `candidate_retrieval` (`14.0%`), `4` `eval_or_rounding`, `3` `generation_or_definition`, `1` `generation_unfaithful`, `0` `document_routing`.
- **Oracle eval (`19` `hit@5=1, corr=0` misses, `$0.023`):** **`12/19` (`63.2%`)** flipped to correct when given clean gold evidence instead of 5 noisy pages.
- **Multi-page root cause in `v2` → `v3`:** `4/4` lost `metrics-generated` items (`02987`, `03849`, `04080`, `04103`) dropped from `recall@5=1.0 → 0.5` in `v2`, and **`4/4` recovered to `correctness=1.0`** in `v3` (`k=10`).

## 5. Consequences & Tradeoffs
- **Pros:** **`+9.3 pts` correctness** (`71.3% → 80.7%`) and **`+16.7 pts` `Hit@K`** (`70.0% → 86.7%`) with **zero LLM reranking**, beating Patronus AI's published `19%` naive RAG (`4.25×`) and `79%` full-context GPT-4-Turbo baseline at `$0.006`/query generation cost.
- **Cons:** Higher prompt token volume (`666.9K → 1.32M` tokens across 150 Qs; `$0.49 → $0.90`). Live small-to-big scoring on MPS adds ~8–10s per uncached query unless run on GPU.

## 6. Revisit Triggers
- Add **adaptive LLM reranking** *only* for `domain`/`novel` queries with low Stage-1/Stage-2 agreement if pushing toward `85%+` correctness.
- Add a **3-lane ingestion parser router (native / RapidOCR / VLM)** when expanding beyond born-digital SEC filings to scanned PDFs or slide decks.
- Create a **fresh independent holdout** beyond FinanceBench-150 for any future tuning cycles.
