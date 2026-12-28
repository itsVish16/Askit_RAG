"""BM25 sparse retrieval, Reciprocal Rank Fusion (RRF), and lightweight metadata routing."""

import re

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
from rank_bm25 import BM25Okapi
from src.config import QDRANT_COLLECTION

# Strip thousands-separator commas inside numbers (e.g. "1,577" -> "1577").
_COMMA_NUM_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Optional extra ticker/nickname aliases merged with aliases derived dynamically from manifest_docs.
COMPANY_ALIASES: dict[str, list[str]] = {
    "3M": ["3m", "mmm"],
    "ACTIVISIONBLIZZARD": ["activision", "blizzard", "atvi"],
    "ADOBE": ["adbe"],
    "AES": ["aes"],
    "AMAZON": ["amzn"],
    "AMCOR": ["amcor"],
    "AMD": ["amd", "advanced micro devices"],
    "AMERICANEXPRESS": ["american express", "amex", "axp"],
    "AMERICANWATERWORKS": ["american water works", "american water", "awk"],
    "BESTBUY": ["best buy", "bestbuy", "bby"],
    "BLOCK": ["block", "square"],
    "BOEING": ["boeing", "ba"],
    "COCACOLA": ["coca-cola", "coca cola", "coke", "ko"],
    "CORNING": ["corning", "glw"],
    "COSTCO": ["costco", "cost"],
    "CVSHEALTH": ["cvs health", "cvs"],
    "FOOTLOCKER": ["foot locker", "footlocker"],
    "GENERALMILLS": ["general mills", "gis"],
    "JOHNSON_JOHNSON": ["johnson & johnson", "johnson and johnson", "j&j", "jnj"],
    "JPMORGAN": ["jpmorgan", "jp morgan", "jpmorgan chase", "jpm", "chase"],
    "KRAFTHEINZ": ["kraft heinz", "kraft", "khc"],
    "LOCKHEEDMARTIN": ["lockheed martin", "lockheed", "lmt"],
    "MGMRESORTS": ["mgm resorts", "mgm"],
    "MICROSOFT": ["microsoft", "msft"],
    "NETFLIX": ["netflix", "nflx"],
    "NIKE": ["nike", "nke"],
    "PAYPAL": ["paypal", "pypl"],
    "PEPSICO": ["pepsico", "pepsi", "pep"],
    "PFIZER": ["pfizer", "pfe"],
    "ULTABEAUTY": ["ulta beauty", "ulta"],
    "VERIZON": ["verizon", "vz"],
    "WALMART": ["walmart", "wal-mart", "wmt"],
}

_CORPORATE_SUFFIX_RE = re.compile(
    r"\b(?:corporation|corp|incorporated|inc|company|co|limited|ltd|plc|holdings?)\b\.?$",
    re.IGNORECASE,
)


def _doc_company_key(doc: dict) -> str:
    """Extract canonical uppercase company key from a doc_name (e.g. Pfizer_2023Q2_10Q -> PFIZER)."""
    name = doc.get("doc_name", "")
    # Split before the first _YYYY year marker.
    m = re.match(r"^([A-Za-z0-9_]+?)_20\d{2}", name)
    if m:
        return m.group(1).upper()
    return name.split("_", 1)[0].upper()


def _build_dynamic_aliases(manifest_docs: list[dict]) -> dict[str, set[str]]:
    """Build company_key -> alias set dynamically from manifest docs + optional extras."""
    alias_map: dict[str, set[str]] = {}
    for doc in manifest_docs:
        key = _doc_company_key(doc)
        if not key:
            continue
        aliases = alias_map.setdefault(key, set())
        # Add optional hand-curated abbreviations/nicknames if present.
        for extra in COMPANY_ALIASES.get(key, []):
            aliases.add(extra.lower())
        # Derive aliases from manifest `company` field (handles any unseen company automatically).
        company = (doc.get("company") or "").strip()
        if company:
            c_low = company.lower()
            aliases.add(c_low)
            stripped = _CORPORATE_SUFFIX_RE.sub("", c_low).strip(" ,.")
            if len(stripped) >= 2:
                aliases.add(stripped)
            if "-" in stripped:
                aliases.add(stripped.replace("-", " "))
                aliases.add(stripped.replace("-", ""))
            if "&" in stripped:
                aliases.add(stripped.replace("&", "and"))
        # Derive space-normalized alias from the doc_name prefix itself.
        prefix_words = key.lower().replace("_", " ").strip()
        if len(prefix_words) >= 2:
            aliases.add(prefix_words)
    return alias_map


# Standard English stopwords (general-purpose, not dataset-specific).
STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
    "might", "more", "most", "no", "not", "of", "on", "or", "other", "our",
    "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "to", "too",
    "under", "up", "us", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "will", "with", "would", "you", "your",
})


def tokenize_for_bm25(text: str, remove_stopwords: bool = True) -> list[str]:
    cleaned = _COMMA_NUM_RE.sub("", text.lower())
    tokens = _TOKEN_RE.findall(cleaned)
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


# Domain-specific financial terminology aliases for zero-cost BM25 recall expansion.
FINANCIAL_SYNONYMS: dict[str, list[str]] = {
    "capex": ["capital expenditures", "purchases of property plant equipment", "additions to property"],
    "capital expenditure": ["capital expenditures", "purchases of property plant equipment"],
    "capital expenditures": ["purchases of property plant equipment", "additions to property"],
    "pp&e": ["property plant and equipment", "property plant equipment net"],
    "ppne": ["property plant and equipment", "property plant equipment net"],
    "cogs": ["cost of goods sold", "cost of sales", "cost of products sold", "cost of revenue"],
    "cost of goods sold": ["cost of sales", "cost of products sold", "cost of revenue"],
    "operating profit": ["operating income", "income from operations", "earnings from operations"],
    "operating income": ["operating profit", "income from operations"],
    "operating margin": ["operating income", "net sales", "total revenues"],
    "gross margin": ["gross profit", "net sales", "cost of goods sold", "cost of sales"],
    "accounts receivable": ["trade receivables", "receivables net", "accounts and notes receivable"],
    "ar": ["accounts receivable", "trade receivables"],
    "ap": ["accounts payable", "trade payables"],
    "d&a": ["depreciation and amortization", "depreciation depletion amortization"],
    "depreciation": ["depreciation and amortization"],
    "revenue": ["net sales", "total revenues", "net revenue", "total net sales"],
    "sales": ["net sales", "total revenues"],
    "net income": ["net earnings", "net income attributable"],
    "fcf": ["free cash flow", "operating activities", "capital expenditures"],
    "free cash flow": ["net cash provided by operating activities", "capital expenditures"],
    "quick ratio": ["cash and cash equivalents", "marketable securities", "accounts receivable", "current liabilities"],
    "liquidity": ["cash and cash equivalents", "current assets", "current liabilities", "working capital"],
    "current ratio": ["total current assets", "total current liabilities"],
    "inventory turnover": ["cost of goods sold", "cost of sales", "inventories"],
    "receivables turnover": ["net sales", "total revenues", "accounts receivable"],
    "fixed asset turnover": ["net sales", "total revenues", "property plant and equipment"],
    "ebitda": ["operating income", "depreciation and amortization", "earnings before interest"],
    "ebit": ["operating income", "income from operations", "earnings before interest"],
    "roic": ["operating income", "income tax", "total debt", "stockholders equity"],
    "roe": ["net income", "stockholders equity", "shareholders equity"],
    "roa": ["net income", "total assets"],
    "dividend": ["cash dividends", "dividends paid", "dividends declared"],
    "effective tax rate": ["provision for income taxes", "income before income taxes", "tax rate"],
    "sg&a": ["selling general and administrative", "selling and administrative"],
    "r&d": ["research and development"],
    "cash flow": ["consolidated statements of cash flows", "operating activities", "investing activities", "financing activities"],
    "balance sheet": ["consolidated balance sheets", "total assets", "total liabilities", "stockholders equity"],
    "income statement": ["consolidated statements of income", "consolidated statements of earnings", "consolidated statements of operations"],
    "primary customers": ["customer concentration", "major customers", "significant customers", "largest customer"],
    "cyclicality": ["cyclical", "seasonality", "economic downturn", "risk factors"],
    "acquisitions": ["business combinations", "acquired", "acquisition of"],
    "legal battles": ["legal proceedings", "commitments and contingencies", "litigation"],
    "geographies": ["geographic", "segment", "international", "united states"],
    "debt": ["long-term debt", "short-term debt", "borrowings", "notes payable"],
    "working capital": ["current assets", "current liabilities", "accounts receivable", "inventories", "accounts payable"],
    "interest expense": ["interest expense", "financing costs"],
    "retained earnings": ["retained earnings", "accumulated deficit"],
    "restructuring": ["restructuring", "severance", "exit activities"],
    "segment": ["segment information", "reportable segments", "business segment"],
}


def expand_financial_synonyms(query: str) -> str:
    """Append domain-specific financial synonyms to boost lexical BM25 recall ($0 LLM cost)."""
    q_low = query.lower()
    expansions: list[str] = []
    for term, syns in FINANCIAL_SYNONYMS.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", q_low):
            expansions.extend(syns)
    if not expansions:
        return query
    dedup = list(dict.fromkeys(expansions))
    return f"{query} {' '.join(dedup)}"


def load_chunks_from_qdrant(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION,
    page_size: int = 512,
) -> list[dict]:
    """Scroll all stored chunk payloads from Qdrant (no vectors needed)."""
    chunks: list[dict] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            chunks.append({
                "chunk_id": payload.get("chunk_id"),
                "doc_name": payload.get("doc_name"),
                "page_number": payload.get("page_number"),
                "text": payload.get("text", ""),
                "token_count": payload.get("token_count", 0),
                "owner_id": str(payload.get("owner_id") or "public"),
            })
        if offset is None:
            break
    return chunks


class BM25Index:
    """In-memory BM25Okapi index with lazy per-doc sub-indexes for <1ms routed search."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.corpus_tokens = [tokenize_for_bm25(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        self._doc_buckets: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            self._doc_buckets.setdefault(c["doc_name"], []).append(i)
        self._sub_cache: dict[tuple[str, ...], tuple[list[dict], BM25Okapi]] = {}

    def _get_sub_index(self, allowed_docs: set[str]) -> tuple[list[dict], BM25Okapi] | None:
        if len(allowed_docs) > 4:
            return None
        key = tuple(sorted(allowed_docs))
        cached = self._sub_cache.get(key)
        if cached is not None:
            return cached
        idxs: list[int] = []
        for doc in key:
            idxs.extend(self._doc_buckets.get(doc, []))
        if not idxs:
            return None
        sub_chunks = [self.chunks[i] for i in idxs]
        sub_tokens = [self.corpus_tokens[i] for i in idxs]
        sub_bm25 = BM25Okapi(sub_tokens)
        self._sub_cache[key] = (sub_chunks, sub_bm25)
        return sub_chunks, sub_bm25

    def search(
        self,
        query: str,
        top_k: int = 30,
        allowed_docs: set[str] | None = None,
    ) -> list[dict]:
        q_tokens = tokenize_for_bm25(query)

        # Fast path: score only the routed filing(s) (~0.3 ms vs ~47 ms across 14,807 chunks).
        if allowed_docs is not None and 0 < len(allowed_docs) <= 4:
            sub = self._get_sub_index(allowed_docs)
            if sub is None:
                return []
            sub_chunks, sub_bm25 = sub
            scores = sub_bm25.get_scores(q_tokens)
            top_local = sorted(range(len(sub_chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
            return [
                {
                    "rank": rank,
                    "score": float(scores[idx]),
                    "chunk_id": sub_chunks[idx]["chunk_id"],
                    "doc_name": sub_chunks[idx]["doc_name"],
                    "page_number": sub_chunks[idx]["page_number"],
                    "text": sub_chunks[idx]["text"],
                }
                for rank, idx in enumerate(top_local, start=1)
            ]

        scores = self.bm25.get_scores(q_tokens)
        if allowed_docs is not None:
            indices = [i for i, c in enumerate(self.chunks) if c["doc_name"] in allowed_docs]
        else:
            indices = list(range(len(self.chunks)))

        indices.sort(key=lambda i: scores[i], reverse=True)
        top_indices = indices[:top_k]

        return [
            {
                "rank": rank,
                "score": float(scores[idx]),
                "chunk_id": self.chunks[idx]["chunk_id"],
                "doc_name": self.chunks[idx]["doc_name"],
                "page_number": self.chunks[idx]["page_number"],
                "text": self.chunks[idx]["text"],
            }
            for rank, idx in enumerate(top_indices, start=1)
        ]


def search_dense_multi_doc(
    client: QdrantClient,
    query_vector: list[float],
    top_k: int = 30,
    collection_name: str = QDRANT_COLLECTION,
    allowed_docs: list[str] | None = None,
) -> list[dict]:
    query_filter = None
    if allowed_docs:
        query_filter = Filter(
            must=[FieldCondition(key="doc_name", match=MatchAny(any=allowed_docs))]
        )

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    )

    results = []
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        results.append({
            "rank": rank,
            "score": float(point.score),
            "chunk_id": payload.get("chunk_id"),
            "doc_name": payload.get("doc_name"),
            "page_number": payload.get("page_number"),
            "text": payload.get("text", ""),
        })
    return results


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    rrf_k: int = 60,
    top_k: int = 10,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[dict]:
    """Fuse ranked lists using weighted Reciprocal Rank Fusion (scale-invariant)."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + dense_weight / (rrf_k + rank)
        items.setdefault(cid, item)

    for rank, item in enumerate(sparse_results, start=1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + sparse_weight / (rrf_k + rank)
        items.setdefault(cid, item)

    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    fused = []
    for rank, cid in enumerate(ranked_ids, start=1):
        base = dict(items[cid])
        base["rank"] = rank
        base["score"] = float(scores[cid])
        fused.append(base)
    return fused


def route_docs_from_query(question: str, manifest_docs: list[dict]) -> list[str] | None:
    """Deterministically narrow Qdrant search to matching company/year/filing docs.

    Derives aliases dynamically from manifest_docs (company + doc_name prefix) so
    unseen companies are supported automatically. Returns None (search all docs)
    when no confident match is found so we never silently drop relevant filings.
    """
    q = question.lower()
    alias_map = _build_dynamic_aliases(manifest_docs)

    # 1. Match company key via dynamic aliases (word-boundary, case-insensitive).
    matched_keys: set[str] = set()
    for key, aliases in alias_map.items():
        for alias in aliases:
            if len(alias) <= 2:
                # Short tickers (e.g. "ba", "ko", "vz") require exact uppercase token
                # or exact match with ticker-style context to avoid false positives
                # like matching "ba" inside casual text.
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(alias.upper())}(?![A-Za-z0-9])", question):
                    matched_keys.add(key)
                    break
            elif re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", q):
                matched_keys.add(key)
                break

    if not matched_keys:
        return None

    candidates = [
        d["doc_name"]
        for d in manifest_docs
        if _doc_company_key(d) in matched_keys
    ]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates

    # 2. If multiple filings exist for that company, narrow by explicit filing type / year / quarter.
    narrowed = list(candidates)
    if "10-k" in q or "10k" in q:
        typed = [d for d in narrowed if "10K" in d.upper()]
        if typed:
            narrowed = typed
    elif "10-q" in q or "10q" in q:
        typed = [d for d in narrowed if "10Q" in d.upper()]
        if typed:
            narrowed = typed
    elif "8-k" in q or "8k" in q:
        typed = [d for d in narrowed if "8K" in d.upper()]
        if typed:
            narrowed = typed
    elif "earnings" in q:
        typed = [d for d in narrowed if "EARNINGS" in d.upper()]
        if typed:
            narrowed = typed

    years = re.findall(r"\b(20\d{2})\b", q)
    if len(years) == 1 and len(narrowed) > 1:
        yr = years[0]
        by_year = [d for d in narrowed if yr in d]
        if by_year:
            narrowed = by_year

    # Narrow by explicit quarter tag (e.g., "Q2" -> "2023Q2_10Q") when unambiguous.
    quarters = re.findall(r"\b(q[1-4])\b", q)
    if len(quarters) == 1 and len(narrowed) > 1:
        qtag = quarters[0].upper()
        by_quarter = [d for d in narrowed if qtag in d.upper()]
        if by_quarter:
            narrowed = by_quarter

    return narrowed
