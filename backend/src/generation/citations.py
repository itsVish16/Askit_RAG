"""Code-level citation validator to catch hallucinated [doc_name, page N] references."""

import re

_CITATION_RE = re.compile(r"\[([A-Za-z0-9._-]+),\s*(?:page\s*)?(\d+)\]", re.IGNORECASE)


def extract_citations(answer: str) -> list[tuple[str, int]]:
    """Extract deduplicated (doc_name, page_number) references from model output."""
    seen: set[tuple[str, int]] = set()
    extracted: list[tuple[str, int]] = []
    for match in _CITATION_RE.finditer(answer):
        key = (match.group(1), int(match.group(2)))
        if key not in seen:
            seen.add(key)
            extracted.append(key)
    return extracted


def validate_citations(answer: str, retrieved_chunks: list[dict]) -> dict:
    """Verify every cited (doc_name, page_number) actually exists in retrieved_chunks.

    Returns deterministic validity metrics with zero LLM cost.
    """
    allowed = {
        (str(c["doc_name"]), int(c["page_number"]))
        for c in retrieved_chunks
        if "doc_name" in c and "page_number" in c
    }
    cited = extract_citations(answer)

    valid = [
        {"doc_name": doc, "page_number": page}
        for doc, page in cited
        if (doc, page) in allowed
    ]
    invalid = [
        {"doc_name": doc, "page_number": page}
        for doc, page in cited
        if (doc, page) not in allowed
    ]
    ratio = round(len(valid) / len(cited), 4) if cited else 1.0

    return {
        "total_cited": len(cited),
        "valid_count": len(valid),
        "invalid_count": len(invalid),
        "validity_ratio": ratio,
        "valid_citations": valid,
        "invalid_citations": invalid,
    }
