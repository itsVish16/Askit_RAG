"""Run a FinanceBench evaluation experiment against LangSmith."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from langsmith import evaluate, traceable

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from src.config import (
    LANGSMITH_DATASET_NAME,
    NEBIUS_API_KEY,
    NEBIUS_JUDGE_MODEL,
    NEBIUS_MODEL,
    QDRANT_COLLECTION,
    QDRANT_URL,
    RUNS_DIR,
    TOP_K,
)
from src.eval.metrics import compute_retrieval_metrics
from src.generation.llm import call_judge, format_context, generate_answer
from src.ingestion.embedder import get_embedder
from src.retrieval.qdrant_store import get_client, search_dense


def _parse_judge_score(text: str) -> tuple[float, str]:
    match = re.search(r'"score"\s*:\s*([01](?:\.\d+)?)', text)
    if not match:
        return 0.0, text.strip()[:300]
    score = float(match.group(1))
    reason_match = re.search(r'"reason"\s*:\s*"([^"]*)"', text)
    reason = reason_match.group(1) if reason_match else text.strip()[:300]
    return score, reason


def correctness_evaluator(
    inputs: dict, outputs: dict, reference_outputs: dict, provider: str | None = None
) -> dict:
    model_answer = outputs.get("answer")
    if model_answer is None:
        return {"key": "correctness", "score": None, "comment": "missing model answer (target failed)"}
    prompt = f"""You are grading a financial QA answer against a reference answer.
Question: {inputs['question']}
Reference Answer: {reference_outputs['answer']}
Model Answer: {model_answer}

Return ONLY a JSON object: {{"score": 0 or 1, "reason": "short explanation"}}.
Score 1 if the model answer matches the reference value/conclusion within reasonable rounding and unit equivalence (e.g., $1,577 million == $1.58 billion). Score 0 otherwise."""
    raw = call_judge(prompt, provider=provider)
    score, reason = _parse_judge_score(raw)
    return {"key": "correctness", "score": score, "comment": reason}


def faithfulness_evaluator(
    inputs: dict, outputs: dict, reference_outputs: dict, provider: str | None = None
) -> dict:
    model_answer = outputs.get("answer")
    if model_answer is None:
        return {"key": "faithfulness", "score": None, "comment": "missing model answer (target failed)"}
    context = format_context(outputs.get("chunks", []))
    prompt = f"""You are checking whether a model answer is fully supported by the retrieved context.
Retrieved Context:
{context}

Model Answer:
{model_answer}

Return ONLY a JSON object: {{"score": 0 or 1, "reason": "short explanation"}}.
Score 1 if every factual claim and number in the answer is supported by (or correctly computed from) the retrieved context. Score 0 if any claim/number is unsupported or hallucinated."""
    raw = call_judge(prompt, provider=provider)
    score, reason = _parse_judge_score(raw)
    return {"key": "faithfulness", "score": score, "comment": reason}


def make_retrieval_evaluator(k: int):
    def _eval(inputs: dict, outputs: dict, reference_outputs: dict) -> list[dict]:
        metrics = compute_retrieval_metrics(
            outputs.get("chunks", []),
            reference_outputs.get("evidence", []),
            k=k,
        )
        return [
            {"key": f"hit_at_{k}", "score": metrics["hit_at_k"]},
            {"key": f"recall_at_{k}", "score": metrics["recall_at_k"]},
            {"key": f"precision_at_{k}", "score": metrics["precision_at_k"]},
            {"key": f"mrr_at_{k}", "score": metrics["mrr_at_k"]},
        ]

    return _eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinanceBench eval on LangSmith.")
    parser.add_argument("--experiment-name", default="e0-baseline")
    parser.add_argument("--dataset", default=LANGSMITH_DATASET_NAME)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--fetch-k", type=int, default=10, help="Chunks retrieved for recall@10 diagnostics.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM generation & judge (zero API cost).")
    parser.add_argument("--use-doc-filter", action="store_true", help="Filter Qdrant by ground-truth doc_name (oracle test).")
    parser.add_argument("--max-concurrency", type=int, default=1)
    args = parser.parse_args()

    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY is missing in backend/.env.")

    if not args.retrieval_only:
        missing = [
            name
            for name, val in [
                ("NEBIUS_API_KEY", NEBIUS_API_KEY),
                ("NEBIUS_MODEL", NEBIUS_MODEL),
                ("NEBIUS_JUDGE_MODEL", NEBIUS_JUDGE_MODEL),
            ]
            if not val
        ]
        if missing:
            raise RuntimeError(
                f"Missing required env var(s) in backend/.env: {', '.join(missing)}. "
                "Add them or run with --retrieval-only."
            )

    qdrant = get_client(QDRANT_URL)
    if not qdrant.collection_exists(args.collection):
        raise RuntimeError(
            f"Qdrant collection '{args.collection}' does not exist at {QDRANT_URL}. "
            "Make sure Qdrant is running and run scripts/ingest_baseline.py first."
        )
    embedder = get_embedder()
    fetch_k = max(args.fetch_k, args.top_k)

    @traceable(name="retrieve")
    def retrieve_step(question: str, doc_name: str | None = None) -> list[dict]:
        qvec = embedder.embed_query(question)
        return search_dense(
            qdrant,
            query_vector=qvec,
            top_k=fetch_k,
            collection_name=args.collection,
            doc_name=doc_name,
        )

    def target(inputs: dict) -> dict:
        t0 = time.time()
        doc_filter = inputs.get("doc_name") if args.use_doc_filter else None
        chunks = retrieve_step(inputs["question"], doc_name=doc_filter)
        top_chunks = chunks[: args.top_k]

        if args.retrieval_only:
            answer = ""
            usage = {}
        else:
            answer, usage = generate_answer(inputs["question"], top_chunks)

        return {
            "answer": answer,
            "chunks": chunks,
            "latency_sec": round(time.time() - t0, 3),
            "usage": usage,
        }

    evaluators = [make_retrieval_evaluator(args.top_k)]
    if fetch_k != args.top_k:
        evaluators.append(make_retrieval_evaluator(fetch_k))
    if not args.retrieval_only:
        evaluators.extend([correctness_evaluator, faithfulness_evaluator])

    results = evaluate(
        target,
        data=args.dataset,
        evaluators=evaluators,
        experiment_prefix=args.experiment_name,
        max_concurrency=args.max_concurrency,
        metadata={
            "collection": args.collection,
            "top_k": args.top_k,
            "fetch_k": fetch_k,
            "retrieval_only": args.retrieval_only,
            "use_doc_filter": args.use_doc_filter,
        },
    )

    # Save local summary JSON for easy side-by-side comparison.
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, list[float]] = {}
    for row in results:
        for res in row["evaluation_results"]["results"]:
            if res.score is not None:
                summary.setdefault(res.key, []).append(float(res.score))

    avg_scores = {k: round(sum(v) / len(v), 4) for k, v in sorted(summary.items()) if v}
    out_path = RUNS_DIR / f"{args.experiment_name}.json"
    out_path.write_text(
        json.dumps(
            {
                "experiment_name": args.experiment_name,
                "dataset": args.dataset,
                "collection": args.collection,
                "top_k": args.top_k,
                "fetch_k": fetch_k,
                "retrieval_only": args.retrieval_only,
                "use_doc_filter": args.use_doc_filter,
                "avg_scores": avg_scores,
            },
            indent=2,
        )
    )
    print(f"\n=== {args.experiment_name} summary ===")
    for k, v in avg_scores.items():
        print(f"  {k:<18}: {v:.4f}")
    print(f"Saved local summary: {out_path}")


if __name__ == "__main__":
    main()
