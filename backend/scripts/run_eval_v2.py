"""Evaluate E5 (Query Rewriting) & E6 (Listwise / Funnel Reranking).

Supports both LangSmith cloud tracking and --local-only mode (no cloud trace quota
needed, writes per-question JSONL artifacts with incremental checkpointing).
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from src.config import (
    FULL150_MANIFEST_PATH,
    FULL150_PATH,
    LANGSMITH_DATASET_NAME,
    LLM_PROVIDER,
    LOCAL_RERANKER_MODEL,
    MANIFEST_PATH,
    PROCESSED_DIR,
    QDRANT_COLLECTION,
    QDRANT_URL,
    RERANKER_MODE,
    RUNS_DIR,
    SUBSET_PATH,
    TOP_K,
)
from src.eval.metrics import compute_retrieval_metrics
from src.generation.llm import check_provider_config, generate_answer
from src.ingestion.embedder import clear_embedder_cache, get_embedder
from src.ingestion.table_renderer import enrich_chunks_with_markdown
from src.retrieval.hybrid import (
    BM25Index,
    expand_financial_synonyms,
    load_chunks_from_qdrant,
    route_docs_from_query,
    search_dense_multi_doc,
)
from src.retrieval.qdrant_store import get_client
from src.retrieval.query_rewriter import load_or_build_rewrite_cache
from src.retrieval.reranker import (
    blend_stage1_and_rerank,
    rerank_funnel,
    rerank_listwise,
    rerank_local,
    rerank_local_s2b,
)

REWRITE_CACHE_PATH = PROCESSED_DIR / "query_rewrites_cache.json"


def multi_rrf(
    ranked_lists: list[tuple[list[dict], float]],
    rrf_k: int = 60,
    top_k: int = 50,
) -> list[dict]:
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for results, weight in ranked_lists:
        if weight <= 0:
            continue
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + weight / (rrf_k + rank)
            items.setdefault(cid, item)

    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    fused = []
    for rank, cid in enumerate(ranked_ids, start=1):
        base = dict(items[cid])
        base["rank"] = rank
        base["score"] = float(scores[cid])
        fused.append(base)
    return fused


def _compact_evidence(row: dict) -> list[dict]:
    return [
        {
            "doc_name": ev["doc_name"],
            "page_number": ev["evidence_page_num"],
            "evidence_text": ev["evidence_text"],
        }
        for ev in row.get("evidence", [])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E5 (rewrite) / E6 (funnel rerank) eval.")
    default_manifest = str(FULL150_MANIFEST_PATH if FULL150_MANIFEST_PATH.exists() else MANIFEST_PATH)
    default_questions = str(FULL150_PATH if FULL150_PATH.exists() else SUBSET_PATH)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--dataset", default=LANGSMITH_DATASET_NAME)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
    parser.add_argument("--manifest", default=default_manifest)
    parser.add_argument("--questions", default=default_questions)
    parser.add_argument("--use-rewrite", action="store_true")
    parser.add_argument("--pool-k", type=int, default=50)
    parser.add_argument("--dense-orig-weight", type=float, default=1.0)
    parser.add_argument("--dense-rewrite-weight", type=float, default=1.0)
    parser.add_argument("--sparse-weight", type=float, default=0.35)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--use-synonyms", action="store_true", help="Expand BM25 query with financial synonyms ($0).")
    parser.add_argument("--precomputed-s2b", default="", help="Optional JSONL from eval_small_to_big_rerank.py to skip re-scoring on MPS.")
    parser.add_argument("--blend-rr-weight", type=float, default=0.7)
    parser.add_argument("--provider", choices=["local", "cloud"], default=LLM_PROVIDER, help="LLM backend: local ($0 Bionic) or cloud (Nebius final eval).")
    parser.add_argument("--rerank-mode", choices=["none", "local", "local_s2b", "listwise", "funnel"], default=RERANKER_MODE)
    parser.add_argument("--local-reranker-model", default=LOCAL_RERANKER_MODEL)
    parser.add_argument("--rerank-max-length", type=int, default=512)
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--rerank-use-rewrite", action="store_true", help="Pass rewritten dense_query to local cross-encoder.")
    parser.add_argument("--mid-k", type=int, default=12)
    parser.add_argument("--pass1-chars", type=int, default=700)
    parser.add_argument("--pass2-chars", type=int, default=3200)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of questions (e.g. --limit 10 smoke test).")
    parser.add_argument("--use-markdown-tables", action="store_true", help="Late-render top-k pages via pymupdf4llm.")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--local-only", action="store_true", help="Skip LangSmith cloud; save JSONL locally with resume.")
    parser.add_argument("--max-concurrency", type=int, default=2)
    args = parser.parse_args()

    if args.local_only:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
    elif not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY is missing in backend/.env (or pass --local-only).")

    needs_llm = args.use_rewrite or args.rerank_mode in {"listwise", "funnel"} or not args.retrieval_only
    if needs_llm:
        check_provider_config(args.provider)
    print(f"Config: provider={args.provider} | rerank_mode={args.rerank_mode} | use_rewrite={args.use_rewrite} | md_tables={args.use_markdown_tables}")

    # Import evaluators after potentially disabling LangSmith tracing env vars.
    from scripts.run_eval import (
        correctness_evaluator,
        faithfulness_evaluator,
        make_retrieval_evaluator,
    )

    qdrant = get_client(QDRANT_URL)
    if not qdrant.collection_exists(args.collection):
        raise RuntimeError(f"Collection '{args.collection}' does not exist at {QDRANT_URL}.")

    manifest_docs = json.loads(Path(args.manifest).read_text())["documents"]
    rows = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip()]
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]
        print(f"Limiting evaluation to first {len(rows)} questions.")

    rewrite_cache: dict[str, dict[str, str]] = {}
    if args.use_rewrite:
        rewrite_cache = load_or_build_rewrite_cache(
            [r["question"] for r in rows],
            REWRITE_CACHE_PATH,
            provider=args.provider,
        )

    chunks_all = load_chunks_from_qdrant(qdrant, args.collection)
    text_by_cid = {c["chunk_id"]: c["text"] for c in chunks_all}
    precomputed_s2b: dict[str, dict] = {}
    if args.precomputed_s2b:
        for line in Path(args.precomputed_s2b).read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                precomputed_s2b[rec["financebench_id"]] = rec
        print(f"Loaded {len(precomputed_s2b)} precomputed small-to-big rerank rankings.")
    bm25_index = BM25Index(chunks_all)
    embedder = None if precomputed_s2b else get_embedder()
    embed_lock = threading.Lock()

    def stage1_retrieve(question: str, allowed_docs: list[str] | None) -> list[dict]:
        allowed_set = set(allowed_docs) if allowed_docs else None
        with embed_lock:
            qvec_orig = embedder.embed_query(question)
        dense_orig = search_dense_multi_doc(
            qdrant,
            query_vector=qvec_orig,
            top_k=args.pool_k,
            collection_name=args.collection,
            allowed_docs=allowed_docs,
        )

        ranked_lists: list[tuple[list[dict], float]] = [(dense_orig, args.dense_orig_weight)]
        bm25_query = question

        if args.use_rewrite:
            rw = rewrite_cache.get(question, {"dense_query": question, "bm25_keywords": question})
            with embed_lock:
                qvec_rw = embedder.embed_query(rw["dense_query"])
            dense_rw = search_dense_multi_doc(
                qdrant,
                query_vector=qvec_rw,
                top_k=args.pool_k,
                collection_name=args.collection,
                allowed_docs=allowed_docs,
            )
            ranked_lists.append((dense_rw, args.dense_rewrite_weight))
            bm25_query = rw["bm25_keywords"]

        if args.use_synonyms:
            bm25_query = expand_financial_synonyms(bm25_query)
        sparse_res = bm25_index.search(bm25_query, top_k=args.pool_k, allowed_docs=allowed_set)
        ranked_lists.append((sparse_res, args.sparse_weight))

        return multi_rrf(ranked_lists, rrf_k=args.rrf_k, top_k=args.pool_k)

    def rerank_step(question: str, candidates: list[dict]) -> list[dict]:
        if args.rerank_mode == "none":
            return candidates
        if args.rerank_mode == "local_s2b":
            rerank_q = question
            if args.rerank_use_rewrite and question in rewrite_cache:
                rerank_q = rewrite_cache[question]["dense_query"]
            return rerank_local_s2b(
                rerank_q,
                candidates,
                model_name=args.local_reranker_model,
                batch_size=args.rerank_batch_size,
                max_length=min(args.rerank_max_length, 416),
                rerank_weight=args.blend_rr_weight,
            )
        if args.rerank_mode == "local":
            rerank_q = question
            if args.rerank_use_rewrite and question in rewrite_cache:
                rerank_q = rewrite_cache[question]["dense_query"]
            return rerank_local(
                rerank_q,
                candidates,
                model_name=args.local_reranker_model,
                batch_size=args.rerank_batch_size,
                max_length=args.rerank_max_length,
            )
        if args.rerank_mode == "listwise":
            return rerank_listwise(
                question, candidates, top_n=10, snippet_chars=900, provider=args.provider
            )
        return rerank_funnel(
            question,
            candidates,
            mid_k=args.mid_k,
            top_n=10,
            pass1_chars=args.pass1_chars,
            pass2_chars=args.pass2_chars,
            provider=args.provider,
        )

    cutoffs = sorted({k for k in (args.top_k, 10, 20, 30, 50) if k <= args.pool_k})
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, list[float]] = {}

    if args.local_only:
        details_path = RUNS_DIR / f"{args.experiment_name}.jsonl"
        completed: dict[str, dict] = {}
        if details_path.exists():
            for line in details_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    completed[rec["financebench_id"]] = rec
            print(f"Resuming '{args.experiment_name}': {len(completed)}/{len(rows)} already done.")

        pending = [r for r in rows if r["financebench_id"] not in completed]

        def run_one(r: dict) -> dict:
            t0 = time.time()
            q = r["question"]
            allowed_docs = route_docs_from_query(q, manifest_docs)
            if precomputed_s2b and r["financebench_id"] in precomputed_s2b:
                cands_raw = precomputed_s2b[r["financebench_id"]]["candidates"]
                hydrated = [
                    {
                        "chunk_id": c["chunk_id"],
                        "doc_name": c["doc_name"],
                        "page_number": int(c["page_number"]),
                        "text": text_by_cid.get(c["chunk_id"], ""),
                        "score": float(c["stage1_score"]),
                        "s2b_max": float(c["s2b_max"]),
                    }
                    for c in cands_raw
                ]
                by_s1 = sorted(hydrated, key=lambda x: x["score"], reverse=True)
                by_rr = sorted(hydrated, key=lambda x: x["s2b_max"], reverse=True)
                ranked = blend_stage1_and_rerank(
                    by_s1, by_rr, stage1_weight=1.0, rerank_weight=args.blend_rr_weight, rrf_k=20
                )
            else:
                candidates = stage1_retrieve(q, allowed_docs=allowed_docs)
                ranked = rerank_step(q, candidates)
            top_chunks = ranked[: args.top_k]

            ev = _compact_evidence(r)
            scores: dict[str, float | None] = {}
            for k in cutoffs:
                m = compute_retrieval_metrics(ranked, ev, k=k)
                scores[f"hit_at_{k}"] = m["hit_at_k"]
                scores[f"recall_at_{k}"] = m["recall_at_k"]
                scores[f"precision_at_{k}"] = m["precision_at_k"]
                scores[f"mrr_at_{k}"] = m["mrr_at_k"]

            answer, usage = "", {}
            comments: dict[str, str] = {}
            if not args.retrieval_only:
                gen_chunks = (
                    enrich_chunks_with_markdown(top_chunks)
                    if args.use_markdown_tables
                    else top_chunks
                )
                answer, usage = generate_answer(q, gen_chunks, provider=args.provider)
                c_res = correctness_evaluator(
                    {"question": q},
                    {"answer": answer, "chunks": gen_chunks},
                    {"answer": r["answer"]},
                    provider=args.provider,
                )
                f_res = faithfulness_evaluator(
                    {"question": q},
                    {"answer": answer, "chunks": gen_chunks},
                    {"answer": r["answer"]},
                    provider=args.provider,
                )
                scores["correctness"] = c_res["score"]
                scores["faithfulness"] = f_res["score"]
                comments["correctness"] = c_res.get("comment", "")
                comments["faithfulness"] = f_res.get("comment", "")

            return {
                "financebench_id": r["financebench_id"],
                "doc_name": r["doc_name"],
                "question_type": r["question_type"],
                "split": r.get("split", "all"),
                "question": q,
                "gold_answer": r["answer"],
                "gold_pages": sorted({e["page_number"] for e in ev}),
                "top5_pages": [(c["doc_name"], c["page_number"]) for c in top_chunks],
                "model_answer": answer,
                "scores": scores,
                "comments": comments,
                "latency_sec": round(time.time() - t0, 2),
                "usage": usage,
            }

        t_start = time.time()
        done_count = len(completed)
        if pending:
            # Two-phase path for local cross-encoder + retrieval-only:
            # retrieve ALL Stage-1 pools first, unload BGE-M3 from MPS unified RAM,
            # then load the reranker alone to avoid 16 GB swap thrashing.
            if args.retrieval_only and args.rerank_mode == "local":
                print(f"Phase 1/2: retrieving Stage-1 pools for {len(pending)} questions ...")
                stage1_pools: list[tuple[dict, list[dict]]] = []
                for i, r in enumerate(pending, start=1):
                    q = r["question"]
                    allowed_docs = route_docs_from_query(q, manifest_docs)
                    cands = stage1_retrieve(q, allowed_docs=allowed_docs)
                    stage1_pools.append((r, cands))
                print(f"Phase 1/2 done in {time.time() - t_start:.1f}s. Unloading BGE-M3 from MPS ...")
                clear_embedder_cache()

                print(f"Phase 2/2: reranking {len(stage1_pools)} pools with {args.local_reranker_model} "
                      f"(max_length={args.rerank_max_length}, batch_size={args.rerank_batch_size}) ...")
                with details_path.open("a") as out_f:
                    for r, candidates in stage1_pools:
                        t0 = time.time()
                        q = r["question"]
                        ranked = rerank_step(q, candidates)
                        top_chunks = ranked[: args.top_k]
                        ev = _compact_evidence(r)
                        scores: dict[str, float | None] = {}
                        for k in cutoffs:
                            m = compute_retrieval_metrics(ranked, ev, k=k)
                            scores[f"hit_at_{k}"] = m["hit_at_k"]
                            scores[f"recall_at_{k}"] = m["recall_at_k"]
                            scores[f"precision_at_{k}"] = m["precision_at_k"]
                            scores[f"mrr_at_{k}"] = m["mrr_at_k"]
                        rec = {
                            "financebench_id": r["financebench_id"],
                            "doc_name": r["doc_name"],
                            "question_type": r["question_type"],
                            "split": r.get("split", "all"),
                            "question": q,
                            "gold_answer": r["answer"],
                            "gold_pages": sorted({e["page_number"] for e in ev}),
                            "top5_pages": [(c["doc_name"], c["page_number"]) for c in top_chunks],
                            "model_answer": "",
                            "scores": scores,
                            "comments": {},
                            "latency_sec": round(time.time() - t0, 2),
                            "usage": {},
                        }
                        completed[rec["financebench_id"]] = rec
                        out_f.write(json.dumps(rec) + "\n")
                        out_f.flush()
                        done_count += 1
                        h5 = scores.get(f"hit_at_{args.top_k}")
                        elapsed = time.time() - t_start
                        print(
                            f"  [{done_count:>2}/{len(rows)}] {rec['financebench_id']} "
                            f"hit@{args.top_k}={h5} ({rec['latency_sec']:.1f}s | total {elapsed:.0f}s)",
                            flush=True,
                        )
            else:
                with details_path.open("a") as out_f:
                    with ThreadPoolExecutor(max_workers=max(1, args.max_concurrency)) as pool:
                        futures = {pool.submit(run_one, r): r["financebench_id"] for r in pending}
                        for fut in as_completed(futures):
                            rec = fut.result()
                            completed[rec["financebench_id"]] = rec
                            out_f.write(json.dumps(rec) + "\n")
                            out_f.flush()
                            done_count += 1
                            h5 = rec["scores"].get(f"hit_at_{args.top_k}")
                            corr = rec["scores"].get("correctness")
                            extra = f" corr={corr}" if corr is not None else ""
                            elapsed = time.time() - t_start
                            print(
                                f"  [{done_count:>2}/{len(rows)}] {rec['financebench_id']} "
                                f"hit@{args.top_k}={h5}{extra} ({rec['latency_sec']:.1f}s | total {elapsed:.0f}s)",
                                flush=True,
                            )

        latencies = []
        split_buckets: dict[str, dict[str, list[float]]] = {}
        type_buckets: dict[str, dict[str, list[float]]] = {}
        for rec in completed.values():
            latencies.append(rec.get("latency_sec", 0.0))
            sp = rec.get("split", "all")
            qt = rec.get("question_type", "unknown")
            for k, v in rec["scores"].items():
                if v is not None:
                    fv = float(v)
                    summary.setdefault(k, []).append(fv)
                    split_buckets.setdefault(sp, {}).setdefault(k, []).append(fv)
                    type_buckets.setdefault(qt, {}).setdefault(k, []).append(fv)
        if latencies:
            latencies.sort()
            p50 = latencies[len(latencies) // 2]
            p95 = latencies[min(int(len(latencies) * 0.95), len(latencies) - 1)]
            print(f"Latency: p50={p50:.1f}s | p95={p95:.1f}s")
    else:
        from langsmith import evaluate, traceable

        @traceable(name="stage1_v2")
        def traced_stage1(q: str, docs: list[str] | None) -> list[dict]:
            return stage1_retrieve(q, docs)

        @traceable(name=f"rerank_{args.rerank_mode}")
        def traced_rerank(q: str, cands: list[dict]) -> list[dict]:
            return rerank_step(q, cands)

        def target(inputs: dict) -> dict:
            t0 = time.time()
            allowed_docs = route_docs_from_query(inputs["question"], manifest_docs)
            candidates = traced_stage1(inputs["question"], allowed_docs)
            ranked = traced_rerank(inputs["question"], candidates)
            top_chunks = ranked[: args.top_k]
            answer, usage = (
                ("", {})
                if args.retrieval_only
                else generate_answer(inputs["question"], top_chunks, provider=args.provider)
            )
            return {
                "answer": answer,
                "chunks": ranked,
                "routed_docs": allowed_docs,
                "latency_sec": round(time.time() - t0, 3),
                "usage": usage,
            }

        evaluators = [make_retrieval_evaluator(k) for k in cutoffs]
        if not args.retrieval_only:
            evaluators.extend([
                lambda i, o, r: correctness_evaluator(i, o, r, provider=args.provider),
                lambda i, o, r: faithfulness_evaluator(i, o, r, provider=args.provider),
            ])

        results = evaluate(
            target,
            data=args.dataset,
            evaluators=evaluators,
            experiment_prefix=args.experiment_name,
            max_concurrency=args.max_concurrency,
            metadata={
                "collection": args.collection,
                "use_rewrite": args.use_rewrite,
                "pool_k": args.pool_k,
                "rerank_mode": args.rerank_mode,
                "mid_k": args.mid_k,
                "top_k": args.top_k,
                "retrieval_only": args.retrieval_only,
            },
        )
        for row in results:
            for res in row["evaluation_results"]["results"]:
                if res.score is not None:
                    summary.setdefault(res.key, []).append(float(res.score))

    avg_scores = {k: round(sum(v) / len(v), 4) for k, v in sorted(summary.items()) if v}
    breakdown_splits = {}
    breakdown_types = {}
    if args.local_only:
        breakdown_splits = {
            sp: {k: round(sum(vs) / len(vs), 4) for k, vs in sorted(metrics.items()) if vs}
            for sp, metrics in sorted(split_buckets.items())
        }
        breakdown_types = {
            qt: {k: round(sum(vs) / len(vs), 4) for k, vs in sorted(metrics.items()) if vs}
            for qt, metrics in sorted(type_buckets.items())
        }
    out_path = RUNS_DIR / f"{args.experiment_name}.json"
    out_path.write_text(
        json.dumps(
            {
                "experiment_name": args.experiment_name,
                "dataset": args.dataset,
                "collection": args.collection,
                "questions_path": args.questions,
                "provider": args.provider,
                "use_rewrite": args.use_rewrite,
                "pool_k": args.pool_k,
                "rerank_mode": args.rerank_mode,
                "local_reranker_model": args.local_reranker_model if args.rerank_mode == "local" else None,
                "mid_k": args.mid_k,
                "top_k": args.top_k,
                "use_markdown_tables": args.use_markdown_tables,
                "local_only": args.local_only,
                "retrieval_only": args.retrieval_only,
                "avg_scores": avg_scores,
                "by_split": breakdown_splits,
                "by_question_type": breakdown_types,
            },
            indent=2,
        )
    )
    print(f"\n=== {args.experiment_name} summary ===")
    for k, v in avg_scores.items():
        print(f"  {k:<18}: {v:.4f}")
    if breakdown_splits and len(breakdown_splits) > 1:
        print("\n--- Breakdown by split ---")
        for sp, metrics in breakdown_splits.items():
            h5 = metrics.get(f"hit_at_{args.top_k}")
            corr = metrics.get("correctness")
            faith = metrics.get("faithfulness")
            print(f"  {sp:<10}: hit@{args.top_k}={h5} | correctness={corr} | faithfulness={faith}")
    if breakdown_types:
        print("\n--- Breakdown by question_type ---")
        for qt, metrics in breakdown_types.items():
            h5 = metrics.get(f"hit_at_{args.top_k}")
            corr = metrics.get("correctness")
            faith = metrics.get("faithfulness")
            print(f"  {qt:<18}: hit@{args.top_k}={h5} | correctness={corr} | faithfulness={faith}")
    print(f"Saved local summary: {out_path}")


if __name__ == "__main__":
    main()
