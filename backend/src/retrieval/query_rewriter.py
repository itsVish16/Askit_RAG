"""General-purpose financial query rewriter/expander for Stage-1 retrieval."""

import json
import re
from pathlib import Path

from src.generation.llm import call_judge

_REWRITE_PROMPT = """You are a search query optimizer for corporate SEC filings (10-K, 10-Q, 8-K, Earnings releases).
Given a user's question, produce concise search queries that match the EXACT section headers, financial statement names, and line items used in filings.

Guidelines:
- Strip persona/instruction filler (e.g. "Assume you are an analyst", "Answer in USD millions").
- Translate high-level financial concepts into actual filing statement/section terms (e.g. liquidity/quick ratio -> Consolidated Balance Sheet current assets cash marketable securities accounts receivable current liabilities; gross margin -> Consolidated Statements of Income/Earnings revenue cost of sales; legal battles -> Item 3 Legal Proceedings; M&A -> acquisitions divestitures organic sales; capital-intensive -> property plant and equipment capital expenditures depreciation total assets).
- Keep company names, years, quarters, and concrete metrics intact.

Question: {question}

Return ONLY a JSON object with this exact shape:
{{
  "dense_query": "concise semantic query using SEC filing terminology",
  "bm25_keywords": "8 to 15 high-signal filing keywords separated by spaces"
}}"""


def _parse_rewrite_json(raw: str, fallback: str) -> dict[str, str]:
    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            data = json.loads(match.group(0))
            dense_q = str(data.get("dense_query", "")).strip()
            bm25_kw = str(data.get("bm25_keywords", "")).strip()
            if dense_q or bm25_kw:
                return {
                    "dense_query": dense_q or fallback,
                    "bm25_keywords": bm25_kw or fallback,
                }
        except (ValueError, TypeError):
            pass
    return {"dense_query": fallback, "bm25_keywords": fallback}


def rewrite_query(question: str, provider: str | None = None) -> dict[str, str]:
    raw = call_judge(_REWRITE_PROMPT.format(question=question), provider=provider)
    return _parse_rewrite_json(raw, fallback=question)


def load_or_build_rewrite_cache(
    questions: list[str],
    cache_path: Path,
    provider: str | None = None,
) -> dict[str, dict[str, str]]:
    """Cache query rewrites on disk so subsequent fusion/rerank experiments cost $0."""
    cache: dict[str, dict[str, str]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())

    missing = [q for q in questions if q not in cache]
    if missing:
        print(f"Generating {len(missing)} query rewrite(s) ({provider or 'default'}) -> {cache_path.name} ...")
        for i, q in enumerate(missing, start=1):
            cache[q] = rewrite_query(q, provider=provider)
            if i % 10 == 0 or i == len(missing):
                print(f"  rewrote {i}/{len(missing)}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2))
    else:
        print(f"Loaded all {len(questions)} query rewrites from cache ({cache_path.name}).")
    return cache
