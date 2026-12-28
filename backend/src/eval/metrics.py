"""Deterministic page-level retrieval metrics (zero LLM cost)."""


def gold_pages(evidence: list[dict]) -> set[tuple[str, int]]:
    return {(ev["doc_name"], int(ev["page_number"])) for ev in evidence}


def retrieved_pages_ordered(chunks: list[dict], k: int) -> list[tuple[str, int]]:
    """Return deduplicated (doc_name, page_number) pairs in rank order from top-k chunks."""
    seen: set[tuple[str, int]] = set()
    ordered: list[tuple[str, int]] = []
    for c in chunks[:k]:
        key = (c["doc_name"], int(c["page_number"]))
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def compute_retrieval_metrics(
    chunks: list[dict],
    evidence: list[dict],
    k: int = 5,
) -> dict[str, float]:
    """Compute Hit@k, Recall@k, Precision@k (chunk-level), and MRR@k for one question."""
    target = gold_pages(evidence)
    if not target:
        return {"hit_at_k": 0.0, "recall_at_k": 0.0, "precision_at_k": 0.0, "mrr_at_k": 0.0}

    top_chunks = chunks[:k]
    unique_pages = set(retrieved_pages_ordered(chunks, k))
    matched_pages = target & unique_pages

    hit = 1.0 if matched_pages else 0.0
    recall = len(matched_pages) / len(target)

    relevant_chunks = sum(
        1 for c in top_chunks if (c["doc_name"], int(c["page_number"])) in target
    )
    precision = relevant_chunks / max(len(top_chunks), 1)

    mrr = 0.0
    for rank, c in enumerate(top_chunks, start=1):
        if (c["doc_name"], int(c["page_number"])) in target:
            mrr = 1.0 / rank
            break

    return {
        "hit_at_k": hit,
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr_at_k": mrr,
    }
