# COVID-QA evaluation

The current runner uses Opik. Starting the API does not run evaluations. The manual command can incur provider charges and replaces the contents of the named Opik dataset.

Run from `backend/` with a dedicated benchmark Qdrant collection, a separate working data directory and a dedicated `EVAL_DATASET_NAME`. The evaluator searches the entire configured collection and uses a global BM25 cache under `data/bm25_cache/`. Sharing either with the app can include user uploads in the results. Use a separate checkout with its own `.env` and `data/` for the benchmark.

Place the RAGBench COVID-QA train and test parquet files under `data/ragbench/covidqa/` or set `INGEST_PARQUET_PATH` and `EVAL_PARQUET_PATH`. Seed an empty collection once. Repeated seeding can duplicate points.

```sh
uv run --frozen python -m app.ingestion.indexing
uv run --frozen python -m app.evaluation.evals
```

The results API reads the latest local SQLite summary. The app and evaluator must read the same `EVAL_DB_PATH` to display that summary. Use a shared results file only, keeping the benchmark index and cache separate.

## Historical scores

The original 50-question sample used the first test rows. These numbers predate the cleanup and lack a versioned corpus or run manifest. The current runner uses model-generated reference responses. Review source coverage and response quality before comparing experiments.

| Stage | ContextRecall | ContextPrecision | AnswerRelevance | Hallucination |
|---|---|---|---|---|
| BM25 baseline | 0.354 | — | 0.659 | — |
| + Dense embeddings | 0.500 | — | 0.829 | — |
| + Reranker | 0.517 | — | 0.859 | — |
| + Keyword BM25 extraction | **0.587** | **0.544** | **0.844** | **0.085** |
