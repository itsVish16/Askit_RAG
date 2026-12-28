"""Core RAG service for Askit RAG.

Pipeline:
  1. Deterministic ACL (owner_id) + company/year metadata routing
  2. Hybrid retrieval: Qwen3-Embedding-8B (or local BGE-M3) + synonym-expanded BM25 (RRF)
  3. Stage-2 reranking: Fireworks Qwen3-Reranker-8B (default), local cross-encoder, or LLM
  4. Optional bounded single-turn tool calling (parallel search_filings + AST-safe calculate)
  5. Late Markdown table rendering + grounded answer generation (sync or SSE streaming)
"""

import json
import math
import re
import threading
import time
from collections import Counter
from pathlib import Path

from langsmith import traceable
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    FULL150_MANIFEST_PATH,
    LLM_PROVIDER,
    LOCAL_RERANKER_MODEL,
    MANIFEST_PATH,
    POOL_K,
    QDRANT_COLLECTION,
    QDRANT_URL,
    RERANK_SNIPPET_CHARS,
    RERANKER_MODE,
    SPARSE_WEIGHT,
    TOP_K,
    USE_MARKDOWN_TABLES,
)
from src.core.tracing import record_generation_usage, trace_step
from src.generation.calculator import safe_eval_expr
from src.generation.citations import validate_citations
from src.generation.llm import (
    _call_with_retry,
    _thinking_extra_body,
    check_provider_config,
    format_context,
    generate_answer,
    get_llm_client,
    get_system_prompt,
    resolve_model,
)
from src.ingestion.chunker import chunk_pages
from src.ingestion.embedder import get_embedder
from src.ingestion.parser import parse_pdf
from src.ingestion.table_renderer import enrich_chunks_with_markdown
from src.retrieval.hybrid import (
    BM25Index,
    expand_financial_synonyms,
    load_chunks_from_qdrant,
    reciprocal_rank_fusion,
    route_docs_from_query,
    search_dense_multi_doc,
)
from src.retrieval.qdrant_store import ensure_collection, get_client, upsert_chunks
from src.retrieval.reranker import (
    rerank_fireworks,
    rerank_funnel,
    rerank_listwise,
    rerank_local,
    rerank_local_s2b,
)

_GREETING_RE = re.compile(
    r"^(?:hi+|hey+|hello+|yo+|hola|sup|namaste|good\s+(?:morning|afternoon|evening)|"
    r"thanks?(?:\s+you)?|thank\s+you|thx|ok(?:ay)?|cool|nice|great|awesome|"
    r"bye|goodbye|see\s+ya|who\s+are\s+you|what\s+can\s+you\s+do|help)"
    r"[\s!?.]*$",
    re.IGNORECASE,
)


def _fast_path_reply(question: str, doc_count: int, search_scope: str = "public") -> str | None:
    """Handle simple greetings/meta-messages deterministically (<1ms, 0 tokens, no RAG)."""
    q = question.strip()
    if not _GREETING_RE.match(q):
        return None
    low = q.lower()
    if any(k in low for k in ("thank", "thx")):
        return "You're welcome! Let me know if you want to check another filing, ratio, or comparison."
    if any(k in low for k in ("bye", "goodbye", "see ya")):
        return "Goodbye! Feel free to come back anytime you want to analyze a filing."
    if (search_scope or "").strip().lower() == "mine":
        scope_hint = f"your **{doc_count}** private uploaded PDFs" if doc_count else "your private uploaded PDFs"
        return (
            f"Hey! You're in **Personal Mode** — I'll search strictly inside {scope_hint} "
            "(isolated from other users and the shared SEC benchmark library). "
            "Upload a PDF or ask a question about your documents!"
        )
    scope = f"the **{doc_count}** shared SEC filings" if doc_count else "the shared SEC filings"
    return (
        f"Hey! You're in **General Mode** — I'm ready to analyze {scope}. "
        "Try asking about a specific metric, year, or filing — for example:\n"
        "- *\"What was 3M's FY2018 capital expenditure?\"*\n"
        "- *\"Did Microsoft increase its debt between FY2022 and FY2023?\"*\n"
        "- *\"Has PepsiCo reported any material legal proceedings in FY2022?\"*"
    )


_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_filings",
        "description": (
            "Search the indexed SEC filings (10-K, 10-Q, 8-K, Earnings) for passages, tables, "
            "and figures. ALWAYS call this tool whenever the question mentions a company, "
            "ticker, fiscal year/quarter, filing, number, or asks to compare companies. "
            "You may emit up to 3 parallel calls in one turn for multi-company or multi-part questions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dense_query": {
                    "type": "string",
                    "description": "Concise SEC-style semantic search query (include company, year, metric/topic).",
                },
                "bm25_keywords": {
                    "type": "string",
                    "description": "Exact SEC line-item keywords, numbers, company name, and year for lexical search.",
                },
                "doc_name": {
                    "type": "string",
                    "description": "Optional exact filing doc_name if explicitly known.",
                },
            },
            "required": ["dense_query", "bm25_keywords"],
        },
    },
}

_CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Safely evaluate exact arithmetic expressions (ratios, margins, percent changes, sums). "
            "Supports +, -, *, /, abs(), round(), min(), max(). Always use this for financial calculations."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Pure arithmetic expression, e.g. '(15754 - 10936) / 10936 * 100'.",
                },
            },
            "required": ["expression"],
        },
    },
}

def _build_tool_system_prompt(search_scope: str) -> str:
    base = get_system_prompt(search_scope)
    if (search_scope or "").strip().lower() == "mine":
        return (
            base
            + "\n\nTool policy (Personal Mode — user's private uploaded PDFs):\n"
            "- Answer greetings directly without calling search_filings.\n"
            "- For ANY question about the user's documents, ALWAYS call search_filings first (emit up to 3 parallel calls for multi-part questions).\n"
            "- Use calculate for non-trivial arithmetic instead of mental math."
        )
    return (
        base
        + "\n\nTool policy (General Mode — shared SEC filings benchmark library):\n"
        "- Answer greetings or pure general finance definitions directly without calling search_filings.\n"
        "- For ANY question about a specific company, filing, year, metric, event, or comparison, ALWAYS call search_filings first (emit up to 3 parallel calls for multiple companies/sub-questions).\n"
        "- Use calculate for non-trivial arithmetic, ratios, margins, and percent changes instead of mental math."
    )

_MAX_PARALLEL_SEARCHES = 3


def _merge_round_robin(result_lists: list[list[dict]], limit: int) -> list[dict]:
    """Merge multiple sub-query hit lists fairly, deduplicating by (doc_name, page_number)."""
    merged: list[dict] = []
    seen_pages: set[tuple[str, int]] = set()
    max_len = max((len(lst) for lst in result_lists), default=0)
    for idx in range(max_len):
        for lst in result_lists:
            if idx >= len(lst):
                continue
            item = lst[idx]
            key = (item["doc_name"], int(item["page_number"]))
            if key in seen_pages:
                continue
            seen_pages.add(key)
            merged.append(item)
            if len(merged) >= limit:
                return merged
    return merged


def _accumulate_usage(total: dict[str, int], resp_usage) -> None:
    if not resp_usage:
        return
    total["prompt_tokens"] = total.get("prompt_tokens", 0) + (resp_usage.prompt_tokens or 0)
    total["completion_tokens"] = total.get("completion_tokens", 0) + (resp_usage.completion_tokens or 0)
    total["total_tokens"] = total.get("total_tokens", 0) + (resp_usage.total_tokens or 0)


_EMPTY_CITATION_CHECK = {
    "total_cited": 0,
    "valid_count": 0,
    "invalid_count": 0,
    "validity_ratio": 1.0,
    "invalid_citations": [],
}


def _format_citation_validation(check: dict) -> dict:
    return {
        "total_cited": check["total_cited"],
        "valid_count": check["valid_count"],
        "invalid_count": check["invalid_count"],
        "validity_ratio": check["validity_ratio"],
        "invalid_citations": check["invalid_citations"],
    }


def _format_citations(chunks: list[dict]) -> list[dict]:
    return [
        {
            "rank": i,
            "doc_name": c["doc_name"],
            "page_number": int(c["page_number"]),
            "score": round(float(c.get("score", 0.0)), 4),
            "biencoder_rank": c.get("biencoder_rank"),
            "snippet": " ".join(c.get("text", "").split())[:280],
        }
        for i, c in enumerate(chunks, start=1)
    ]


# --- LangSmith/Langfuse traceable step wrappers (tiny args ONLY — never serialize Qdrant/BM25 objects!) ---

def _compact_hits(items: list[dict]) -> list[dict]:
    return [
        {"doc": x.get("doc_name"), "page": x.get("page_number"), "score": round(float(x.get("score", 0.0)), 4)}
        for x in items[:10]
    ]


@traceable(name="render_markdown_tables", run_type="tool")
@trace_step(name="render_markdown_tables")
def _traced_render_md(chunks: list[dict]) -> list[dict]:
    return enrich_chunks_with_markdown(chunks) if (USE_MARKDOWN_TABLES and chunks) else chunks


@traceable(name="tool_calculate", run_type="tool")
@trace_step(name="tool_calculate")
def _traced_calc(expression: str) -> str:
    try:
        val = safe_eval_expr(expression)
        return json.dumps({"expression": expression, "result": val})
    except Exception as exc:
        return json.dumps({"expression": expression, "error": str(exc)})


def _traced_validate_citations(answer: str, _chunk_count: int, chunks_ref: list[dict]) -> dict:
    # Keep only tiny summary inputs/outputs in Langfuse (never dump full PDF pages into trace args).
    result = validate_citations(answer, chunks_ref)

    @traceable(name="validate_citations", run_type="chain")
    @trace_step(name="validate_citations")
    def _log(cited_count: int, valid_count: int, invalid_count: int, validity_ratio: float) -> dict:
        return {
            "total_cited": cited_count,
            "valid_count": valid_count,
            "invalid_count": invalid_count,
            "validity_ratio": validity_ratio,
        }

    _log(result["total_cited"], result["valid_count"], result["invalid_count"], result["validity_ratio"])
    return result


class RAGService:
    """Thread-safe lazy holder for Qdrant client and in-memory BM25 index cache."""

    def __init__(
        self,
        qdrant_url: str = QDRANT_URL,
        collection_name: str = QDRANT_COLLECTION,
    ):
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self._lock = threading.Lock()
        self._qdrant: QdrantClient | None = None
        self._bm25: BM25Index | None = None
        self._doc_counts: dict[str, int] = {}
        self._doc_owners: dict[str, str] = {}

    @property
    def qdrant(self) -> QdrantClient:
        if self._qdrant is None:
            self._qdrant = get_client(self.qdrant_url)
        return self._qdrant

    def invalidate_cache(self) -> None:
        """Invalidate in-memory BM25 index and doc catalog after ingest/delete."""
        with self._lock:
            self._bm25 = None
            self._doc_counts = {}
            self._doc_owners = {}

    def _ensure_bm25(self) -> BM25Index:
        if self._bm25 is None:
            with self._lock:
                if self._bm25 is None:
                    chunks = load_chunks_from_qdrant(self.qdrant, self.collection_name)
                    self._bm25 = BM25Index(chunks)
                    self._doc_counts = dict(Counter(c["doc_name"] for c in chunks))
                    self._doc_owners = {
                        c["doc_name"]: str(c.get("owner_id") or "public")
                        for c in chunks
                    }
        return self._bm25

    def _accessible_docs(self, owner_id: int | None = None, search_scope: str = "all") -> set[str]:
        """Return doc_names accessible to owner_id scoped by visibility ('all' | 'mine' | 'public')."""
        scope_mode = (search_scope or "all").strip().lower()
        user_scope = str(owner_id) if owner_id is not None else None
        if scope_mode == "mine":
            if user_scope is None:
                return set()
            return {doc for doc, sc in self._doc_owners.items() if sc == user_scope}
        if scope_mode == "public":
            return {doc for doc, sc in self._doc_owners.items() if sc == "public"}
        return {
            doc
            for doc, sc in self._doc_owners.items()
            if sc == "public" or (user_scope is not None and sc == user_scope)
        }

    def _catalog_docs(self) -> list[dict]:
        """Build document catalog from full-150/subset manifest + live Qdrant doc names."""
        seen: set[str] = set()
        docs: list[dict] = []
        manifest_path = FULL150_MANIFEST_PATH if FULL150_MANIFEST_PATH.exists() else MANIFEST_PATH
        if manifest_path.exists():
            for d in json.loads(manifest_path.read_text()).get("documents", []):
                docs.append(d)
                seen.add(d["doc_name"])
        for doc_name in self._doc_counts:
            if doc_name not in seen:
                docs.append({"doc_name": doc_name})
        return docs

    def check_readiness(self) -> int:
        if not self.qdrant.collection_exists(self.collection_name):
            raise RuntimeError(f"Qdrant collection '{self.collection_name}' does not exist.")
        info = self.qdrant.get_collection(self.collection_name)
        return int(info.points_count or 0)

    def list_documents(self, owner_id: int | None = None) -> list[dict]:
        # Detect writes made by an out-of-process SQS worker via cheap point-count check.
        if self._bm25 is not None:
            live_points = int(self.qdrant.get_collection(self.collection_name).points_count or 0)
            if live_points != len(self._bm25.chunks):
                self.invalidate_cache()
        self._ensure_bm25()
        allowed = self._accessible_docs(owner_id, search_scope="all")
        return [
            {
                "doc_name": name,
                "chunk_count": count,
                "scope": "public" if self._doc_owners.get(name, "public") == "public" else "private",
            }
            for name, count in sorted(self._doc_counts.items())
            if name in allowed
        ]

    def ingest_pdf(
        self,
        pdf_path: Path,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
        batch_size: int = 8,
        owner_id: int | None = None,
        on_stage=None,
    ) -> dict:
        t0 = time.perf_counter()
        if on_stage:
            on_stage("parsing")
        pages = parse_pdf(pdf_path)
        if on_stage:
            on_stage("chunking", pages=len(pages))
        chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError(f"No extractable text found in {pdf_path.name}.")

        doc_name = pdf_path.stem
        if on_stage:
            on_stage("embedding", pages=len(pages), chunks=len(chunks))
        embedder = get_embedder()
        vectors = embedder.embed_texts(
            [c["text"] for c in chunks],
            batch_size=batch_size,
            max_length=min(max(chunk_size, 512), 8192),
        )

        if on_stage:
            on_stage("indexing", pages=len(pages), chunks=len(chunks))
        ensure_collection(self.qdrant, collection_name=self.collection_name, dim=len(vectors[0]))
        scope = str(owner_id) if owner_id is not None else "public"
        # Re-ingest replaces only chunks owned by the same user scope.
        self.qdrant.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(key="doc_name", match=MatchValue(value=doc_name)),
                    FieldCondition(key="owner_id", match=MatchValue(value=scope)),
                ]
            ),
            wait=True,
        )
        count = upsert_chunks(
            self.qdrant,
            chunks,
            vectors,
            collection_name=self.collection_name,
            owner_id=scope,
        )
        self.invalidate_cache()
        return {
            "doc_name": doc_name,
            "pages": len(pages),
            "chunks": count,
            "collection": self.collection_name,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    def delete_document(self, doc_name: str, owner_id: int | None = None) -> bool:
        self._ensure_bm25()
        if doc_name not in self._doc_counts:
            return False
        doc_scope = self._doc_owners.get(doc_name, "public")
        # Shared public filings are read-only via the user API.
        if doc_scope == "public" or owner_id is None or doc_scope != str(owner_id):
            return False
        self.qdrant.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(key="doc_name", match=MatchValue(value=doc_name)),
                    FieldCondition(key="owner_id", match=MatchValue(value=doc_scope)),
                ]
            ),
            wait=True,
        )
        self.invalidate_cache()
        return True

    def _resolve_allowed_docs(
        self,
        question: str,
        owner_id: int | None,
        search_scope: str,
        doc_name: str | None,
        use_auto_filter: bool,
    ) -> tuple[list[str], list[str] | None]:
        """Return (acl_filtered_docs, display_routed_docs_or_None)."""
        accessible = self._accessible_docs(owner_id, search_scope=search_scope)
        if doc_name:
            allowed = [doc_name] if doc_name in accessible else []
            return allowed, allowed
        if use_auto_filter:
            catalog = [d for d in self._catalog_docs() if d["doc_name"] in accessible]
            routed = route_docs_from_query(question, catalog)
            if routed is not None:
                allowed = [d for d in routed if d in accessible]
                return allowed, allowed
        return sorted(accessible), None

    def _retrieve_single(
        self,
        dense_query: str,
        bm25_query: str,
        bm25: BM25Index | None,
        allowed_docs: list[str] | None,
        top_k: int,
        pool_k: int,
        use_hybrid: bool,
        use_rerank: bool,
        active_rerank: str,
        active_provider: str,
    ) -> tuple[list[dict], float, float]:
        t1 = time.perf_counter()
        fetch_limit = max(pool_k, top_k) if use_rerank else top_k

        # Capture non-serializable clients/indexes in closures so tracers only log tiny strings & counts.
        @traceable(name="stage1_dense", run_type="retriever")
        @trace_step(name="stage1_dense")
        def _run_dense(query_text: str, limit: int, docs: list[str] | None) -> list[dict]:
            qvec = get_embedder().embed_query(query_text)
            return search_dense_multi_doc(
                self.qdrant,
                query_vector=qvec,
                top_k=limit,
                collection_name=self.collection_name,
                allowed_docs=docs,
            )

        @traceable(name="stage1_bm25_syn", run_type="retriever")
        @trace_step(name="stage1_bm25_syn")
        def _run_bm25(query_text: str, limit: int, docs: list[str] | None) -> list[dict]:
            assert bm25 is not None
            allowed_set = set(docs) if docs is not None else None
            expanded = expand_financial_synonyms(query_text)
            return bm25.search(expanded, top_k=limit, allowed_docs=allowed_set)

        @traceable(name="tool_search_filings", run_type="retriever")
        @trace_step(name="tool_search_filings")
        def _run_search(dq: str, bq: str, limit: int, rerank_mode: str, docs: list[str] | None) -> dict:
            dense_res = _run_dense(dq, limit, docs)
            if use_hybrid and bm25 is not None:
                sparse_res = _run_bm25(bq, limit, docs)
                candidates = reciprocal_rank_fusion(
                    dense_res,
                    sparse_res,
                    rrf_k=30,
                    top_k=limit,
                    dense_weight=1.0,
                    sparse_weight=SPARSE_WEIGHT,
                )
            else:
                sparse_res = []
                candidates = dense_res
            s1_done = time.perf_counter()

            @traceable(name="stage2_rerank", run_type="chain")
            @trace_step(name="stage2_rerank")
            def _run_rerank(q_text: str, mode: str, n_cands: int) -> list[dict]:
                if mode == "none" or n_cands <= 1:
                    return candidates
                if mode == "fireworks":
                    return rerank_fireworks(q_text, candidates, top_n=max(top_k, 10))
                if mode == "local_s2b":
                    return rerank_local_s2b(
                        q_text,
                        candidates,
                        model_name=LOCAL_RERANKER_MODEL,
                        batch_size=16,
                        max_length=384,
                        max_windows=3,
                    )
                if mode == "local":
                    return rerank_local(q_text, candidates, model_name=LOCAL_RERANKER_MODEL)
                if mode == "funnel":
                    return rerank_funnel(q_text, candidates, top_n=max(top_k, 10), provider=active_provider)
                return rerank_listwise(
                    q_text, candidates, top_n=max(top_k, 10), snippet_chars=RERANK_SNIPPET_CHARS, provider=active_provider
                )

            ranked = _run_rerank(dq, rerank_mode, len(candidates))
            rr_done = time.perf_counter()
            return {
                "hits": ranked[:top_k],
                "summary": _compact_hits(ranked[:top_k]),
                "s1_ms": (s1_done - t1) * 1000,
                "rr_ms": (rr_done - s1_done) * 1000,
                "dense_n": len(dense_res),
                "sparse_n": len(sparse_res),
            }

        out = _run_search(
            dense_query,
            bm25_query,
            fetch_limit,
            active_rerank if use_rerank else "none",
            allowed_docs,
        )
        return out["hits"], out["s1_ms"], out["rr_ms"]

    def _answer_with_tools(
        self,
        question: str,
        top_k: int,
        pool_k: int,
        use_hybrid: bool,
        use_auto_filter: bool,
        use_rerank: bool,
        active_rerank: str,
        active_provider: str,
        doc_name: str | None,
        search_scope: str,
        owner_id: int | None,
        t_total: float,
    ) -> dict:
        p = check_provider_config(active_provider)
        model = resolve_model(p, role="generation")
        client = get_llm_client(p)
        extra_body = _thinking_extra_body(p)
        timings: dict[str, float] = {}
        usage_total: dict[str, int] = {}
        logged_calls: list[dict] = []

        messages: list[dict] = [
            {"role": "system", "content": _build_tool_system_prompt(search_scope)},
            {"role": "user", "content": question},
        ]

        @traceable(name="llm_call", run_type="llm")
        @trace_step(name="llm_call", as_type="generation")
        def _llm_turn(tools: list[dict] | None, tool_choice: str = "auto"):
            kw: dict = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "messages": messages,
            }
            if tools:
                kw["tools"] = tools
                kw["tool_choice"] = tool_choice
            if extra_body:
                kw["extra_body"] = extra_body
            resp = _call_with_retry(lambda: client.chat.completions.create(**kw), max_retries=4)
            _accumulate_usage(usage_total, resp.usage)
            if resp.usage:
                record_generation_usage(
                    model,
                    {
                        "prompt_tokens": resp.usage.prompt_tokens or 0,
                        "completion_tokens": resp.usage.completion_tokens or 0,
                        "total_tokens": resp.usage.total_tokens or 0,
                    },
                )
            return resp.choices[0].message

        # Turn 1: LLM decides whether to answer directly, call search_filings (1-3 parallel), or calculate.
        t_plan = time.perf_counter()
        msg1 = _llm_turn([_SEARCH_TOOL, _CALC_TOOL], tool_choice="auto")
        timings["plan_ms"] = round((time.perf_counter() - t_plan) * 1000, 1)

        if not msg1.tool_calls:
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
            return {
                "answer": msg1.content or "",
                "citations": [],
                "citation_validation": {
                    "total_cited": 0,
                    "valid_count": 0,
                    "invalid_count": 0,
                    "validity_ratio": 1.0,
                    "invalid_citations": [],
                },
                "routed_docs": None,
                "tool_calls": [],
                "timings_ms": timings,
                "usage": usage_total,
                "collection": self.collection_name,
            }

        # Execute Turn 1 tool calls (capped at _MAX_PARALLEL_SEARCHES).
        messages.append(
            {
                "role": "assistant",
                "content": msg1.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg1.tool_calls
                ],
            }
        )

        search_results: list[list[dict]] = []
        all_shown_chunks: list[dict] = []
        routed_union: set[str] = set()
        used_narrow_route = False
        total_s1_ms = 0.0
        total_rr_ms = 0.0
        calc_ms = 0.0
        searches_run = 0
        bm25 = self._ensure_bm25()
        accessible = self._accessible_docs(owner_id, search_scope=search_scope)
        catalog = [d for d in self._catalog_docs() if d["doc_name"] in accessible]

        # Scale per-query top_k and rerank pool down when running multiple parallel
        # searches so total context stays near `top_k` (prevents 2-3x token bloat & slow MPS reranks).
        planned_searches = min(
            _MAX_PARALLEL_SEARCHES,
            sum(1 for tc in msg1.tool_calls if tc.function.name == "search_filings"),
        )
        per_query_k = max(3, math.ceil(top_k / planned_searches) + 1) if planned_searches > 1 else top_k
        per_query_pool = min(pool_k, 18) if (planned_searches > 1 and active_rerank == "local_s2b") else pool_k
        seen_tool_pages: set[tuple[str, int]] = set()

        for tc in msg1.tool_calls:
            fn_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except ValueError:
                args = {}

            if fn_name == "search_filings" and searches_run < _MAX_PARALLEL_SEARCHES:
                searches_run += 1
                dq = str(args.get("dense_query") or question)
                bq = str(args.get("bm25_keywords") or dq)
                explicit_doc = doc_name or args.get("doc_name")
                if explicit_doc:
                    allowed = [explicit_doc] if explicit_doc in accessible else []
                    used_narrow_route = True
                elif use_auto_filter:
                    routed = route_docs_from_query(dq, catalog) or route_docs_from_query(question, catalog)
                    if routed is not None:
                        allowed = [d for d in routed if d in accessible]
                        used_narrow_route = True
                    else:
                        allowed = sorted(accessible)
                else:
                    allowed = sorted(accessible)

                if used_narrow_route:
                    routed_union.update(allowed)

                if allowed:
                    hits, s1_ms, rr_ms = self._retrieve_single(
                        dense_query=dq,
                        bm25_query=bq,
                        bm25=bm25 if use_hybrid else None,
                        allowed_docs=allowed,
                        top_k=per_query_k,
                        pool_k=per_query_pool,
                        use_hybrid=use_hybrid,
                        use_rerank=use_rerank,
                        active_rerank=active_rerank,
                        active_provider=active_provider,
                    )
                    total_s1_ms += s1_ms
                    total_rr_ms += rr_ms
                else:
                    hits = []

                search_results.append(hits)
                # Deduplicate pages across parallel tool calls before sending context to LLM.
                fresh_hits = []
                for h in hits:
                    pkey = (h["doc_name"], int(h["page_number"]))
                    if pkey not in seen_tool_pages:
                        seen_tool_pages.add(pkey)
                        fresh_hits.append(h)
                logged_calls.append({"name": fn_name, "args": {"dense_query": dq, "bm25_keywords": bq}, "hits": len(hits)})
                gen_hits = _traced_render_md(fresh_hits)
                all_shown_chunks.extend(gen_hits)
                if gen_hits:
                    tool_body = format_context(gen_hits)
                elif not allowed:
                    tool_body = "No documents are available in the user's selected search scope. Tell them clearly to upload a private PDF or switch scope to Shared/All."
                else:
                    tool_body = "Already shown in an earlier search result."
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_body})

            elif fn_name == "calculate":
                t_c = time.perf_counter()
                expr = str(args.get("expression") or "")
                result_str = _traced_calc(expr)
                calc_ms += (time.perf_counter() - t_c) * 1000
                logged_calls.append({"name": fn_name, "args": {"expression": expr}, "result": result_str})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
            else:
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": "Skipped (limit reached or unsupported tool)."})

        if total_s1_ms:
            timings["stage1_ms"] = round(total_s1_ms, 1)
        if total_rr_ms:
            timings["rerank_ms"] = round(total_rr_ms, 1)
        if calc_ms:
            timings["calc_ms"] = round(calc_ms, 1)

        # Turn 2: allow calculate() only (no more searches -> strictly bounded!)
        t_gen = time.perf_counter()
        msg2 = _llm_turn([_CALC_TOOL] if searches_run > 0 else None, tool_choice="auto")
        if msg2.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg2.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in msg2.tool_calls
                    ],
                }
            )
            for tc in msg2.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except ValueError:
                    args = {}
                expr = str(args.get("expression") or "")
                if tc.function.name == "calculate":
                    result_str = _traced_calc(expr)
                else:
                    result_str = "Additional searches are disabled after turn 1."
                logged_calls.append({"name": tc.function.name, "args": {"expression": expr}, "result": result_str})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
            msg_final = _llm_turn(None)
            final_answer = msg_final.content or ""
        else:
            final_answer = msg2.content or ""
        timings["generate_ms"] = round((time.perf_counter() - t_gen) * 1000, 1)

        merged_chunks = _merge_round_robin(search_results, limit=top_k) if search_results else []
        refs = all_shown_chunks or merged_chunks
        citation_check = _traced_validate_citations(final_answer, len(refs), refs)
        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
        return {
            "answer": final_answer,
            "citations": _format_citations(merged_chunks),
            "citation_validation": {
                "total_cited": citation_check["total_cited"],
                "valid_count": citation_check["valid_count"],
                "invalid_count": citation_check["invalid_count"],
                "validity_ratio": citation_check["validity_ratio"],
                "invalid_citations": citation_check["invalid_citations"],
            },
            "routed_docs": sorted(routed_union) if (used_narrow_route and routed_union) else None,
            "tool_calls": logged_calls,
            "timings_ms": timings,
            "usage": usage_total,
            "collection": self.collection_name,
        }

    @traceable(name="askit_query")
    @trace_step(name="askit_query")
    def answer_query(
        self,
        question: str,
        top_k: int = TOP_K,
        pool_k: int = POOL_K,
        use_hybrid: bool = True,
        use_auto_filter: bool = True,
        use_rerank: bool = True,
        use_tools: bool = True,
        rerank_mode: str | None = None,
        provider: str | None = None,
        doc_name: str | None = None,
        search_scope: str = "all",
        owner_id: int | None = None,
    ) -> dict:
        t_total = time.perf_counter()
        timings: dict[str, float] = {}
        active_provider = provider or LLM_PROVIDER
        active_rerank = (rerank_mode or RERANKER_MODE) if use_rerank else "none"

        # 0. Zero-cost chitchat / greeting fast-path (skip Qdrant, BM25, reranking & LLM!)
        t0 = time.perf_counter()
        mode_doc_count = (
            len(self._accessible_docs(owner_id, search_scope=search_scope))
            if self._doc_owners
            else 0
        )
        fast_reply = _fast_path_reply(question, mode_doc_count, search_scope=search_scope)
        if fast_reply is not None:
            ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "answer": fast_reply,
                "citations": [],
                "citation_validation": _EMPTY_CITATION_CHECK,
                "routed_docs": None,
                "tool_calls": [],
                "timings_ms": {"intent_ms": ms, "total_ms": ms},
                "usage": {},
                "collection": self.collection_name,
            }

        # 0.5 Bounded single-turn tool-calling path (cloud LLM only; parallel search + calculator)
        if use_tools and active_provider == "cloud":
            return self._answer_with_tools(
                question=question,
                top_k=top_k,
                pool_k=pool_k,
                use_hybrid=use_hybrid,
                use_auto_filter=use_auto_filter,
                use_rerank=use_rerank,
                active_rerank=active_rerank,
                active_provider=active_provider,
                doc_name=doc_name,
                search_scope=search_scope,
                owner_id=owner_id,
                t_total=t_total,
            )

        # 1. Deterministic ACL + routing metadata filter (mandatory owner_id boundary)
        bm25 = self._ensure_bm25() if use_hybrid else None
        if not use_hybrid:
            self._ensure_bm25()
        allowed_docs, display_routed = self._resolve_allowed_docs(
            question,
            owner_id=owner_id,
            search_scope=search_scope,
            doc_name=doc_name,
            use_auto_filter=use_auto_filter,
        )
        timings["route_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # Fail closed: never allow an empty ACL list to fall through to unfiltered search.
        if not allowed_docs:
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
            return {
                "answer": "The provided documents do not contain enough evidence (or you do not have access to the requested document).",
                "citations": [],
                "citation_validation": _EMPTY_CITATION_CHECK,
                "routed_docs": [],
                "tool_calls": [],
                "timings_ms": timings,
                "usage": {},
                "collection": self.collection_name,
            }

        # 2-3. Stage-1 retrieval + Stage-2 reranking
        top_chunks, s1_ms, rr_ms = self._retrieve_single(
            dense_query=question,
            bm25_query=question,
            bm25=bm25,
            allowed_docs=allowed_docs,
            top_k=top_k,
            pool_k=pool_k,
            use_hybrid=use_hybrid,
            use_rerank=use_rerank,
            active_rerank=active_rerank,
            active_provider=active_provider,
        )
        timings["stage1_ms"] = round(s1_ms, 1)
        timings["rerank_ms"] = round(rr_ms, 1)

        # 4. Late Markdown table rendering on final top-k pages + grounded generation
        t3 = time.perf_counter()
        gen_chunks = _traced_render_md(top_chunks)
        answer, usage = generate_answer(
            question,
            gen_chunks,
            provider=active_provider,
            system_prompt=get_system_prompt(search_scope),
        )
        citation_check = _traced_validate_citations(answer, len(gen_chunks), gen_chunks)
        timings["generate_ms"] = round((time.perf_counter() - t3) * 1000, 1)
        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)

        return {
            "answer": answer,
            "citations": _format_citations(top_chunks),
            "citation_validation": _format_citation_validation(citation_check),
            "routed_docs": display_routed,
            "tool_calls": [],
            "timings_ms": timings,
            "usage": usage,
            "collection": self.collection_name,
        }

    def stream_query(
        self,
        question: str,
        top_k: int = TOP_K,
        pool_k: int = POOL_K,
        use_hybrid: bool = True,
        use_auto_filter: bool = True,
        use_rerank: bool = True,
        use_tools: bool = True,
        rerank_mode: str | None = None,
        provider: str | None = None,
        doc_name: str | None = None,
        search_scope: str = "public",
        owner_id: int | None = None,
    ):
        """Yield SSE-ready event dicts: status, token, meta, done (or error)."""
        t_total = time.perf_counter()
        timings: dict[str, float] = {}
        active_provider = provider or LLM_PROVIDER
        active_rerank = (rerank_mode or RERANKER_MODE) if use_rerank else "none"

        # 0. Tier-0 greeting fast-path (instant, 0 tokens)
        mode_doc_count = (
            len(self._accessible_docs(owner_id, search_scope=search_scope))
            if self._doc_owners
            else 0
        )
        fast_reply = _fast_path_reply(question, mode_doc_count, search_scope=search_scope)
        if fast_reply is not None:
            ms = round((time.perf_counter() - t_total) * 1000, 1)
            yield {"type": "token", "text": fast_reply}
            yield {
                "type": "meta",
                "citations": [],
                "citation_validation": {
                    "total_cited": 0,
                    "valid_count": 0,
                    "invalid_count": 0,
                    "validity_ratio": 1.0,
                    "invalid_citations": [],
                },
                "routed_docs": None,
                "tool_calls": [],
                "timings_ms": {"intent_ms": ms, "total_ms": ms},
                "usage": {},
                "collection": self.collection_name,
            }
            yield {"type": "done"}
            return

        p = check_provider_config(active_provider)
        model = resolve_model(p, role="generation")
        client = get_llm_client(p)
        extra_body = _thinking_extra_body(p)
        usage_total: dict[str, int] = {}
        logged_calls: list[dict] = []

        def _stream_completion(messages: list[dict]):
            kw: dict = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if extra_body:
                kw["extra_body"] = extra_body
            stream = client.chat.completions.create(**kw)
            parts: list[str] = []
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    _accumulate_usage(usage_total, chunk.usage)
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    piece = getattr(delta, "content", None) if delta else None
                    if piece:
                        parts.append(piece)
                        yield {"type": "token", "text": piece}
            return "".join(parts)

        # Tool-calling streaming path (cloud only)
        if use_tools and active_provider == "cloud":
            messages: list[dict] = [
                {"role": "system", "content": _build_tool_system_prompt(search_scope)},
                {"role": "user", "content": question},
            ]
            yield {"type": "status", "stage": "planning", "detail": "Thinking…"}
            t_plan = time.perf_counter()
            kw1: dict = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "messages": messages,
                "tools": [_SEARCH_TOOL, _CALC_TOOL],
                "tool_choice": "auto",
            }
            if extra_body:
                kw1["extra_body"] = extra_body
            resp1 = _call_with_retry(lambda: client.chat.completions.create(**kw1), max_retries=4)
            _accumulate_usage(usage_total, resp1.usage)
            msg1 = resp1.choices[0].message
            timings["plan_ms"] = round((time.perf_counter() - t_plan) * 1000, 1)

            if not msg1.tool_calls:
                text = msg1.content or ""
                if text:
                    yield {"type": "token", "text": text}
                timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
                yield {
                    "type": "meta",
                    "citations": [],
                    "citation_validation": {
                        "total_cited": 0,
                        "valid_count": 0,
                        "invalid_count": 0,
                        "validity_ratio": 1.0,
                        "invalid_citations": [],
                    },
                    "routed_docs": None,
                    "tool_calls": [],
                    "timings_ms": timings,
                    "usage": usage_total,
                    "collection": self.collection_name,
                }
                yield {"type": "done"}
                return

            messages.append({
                "role": "assistant",
                "content": msg1.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg1.tool_calls
                ],
            })

            bm25 = self._ensure_bm25()
            accessible = self._accessible_docs(owner_id, search_scope=search_scope)
            catalog = [d for d in self._catalog_docs() if d["doc_name"] in accessible]
            planned_searches = min(
                _MAX_PARALLEL_SEARCHES,
                sum(1 for tc in msg1.tool_calls if tc.function.name == "search_filings"),
            )
            per_query_k = max(3, math.ceil(top_k / planned_searches) + 1) if planned_searches > 1 else top_k
            per_query_pool = min(pool_k, 18) if (planned_searches > 1 and active_rerank == "local_s2b") else pool_k

            search_results: list[list[dict]] = []
            all_shown_chunks: list[dict] = []
            seen_tool_pages: set[tuple[str, int]] = set()
            routed_union: set[str] = set()
            used_narrow_route = False
            total_s1_ms = 0.0
            total_rr_ms = 0.0
            searches_run = 0

            for tc in msg1.tool_calls:
                fn_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except ValueError:
                    args = {}

                if fn_name == "search_filings" and searches_run < _MAX_PARALLEL_SEARCHES:
                    searches_run += 1
                    dq = str(args.get("dense_query") or question)
                    bq = str(args.get("bm25_keywords") or dq)
                    yield {"type": "status", "stage": "searching", "detail": "Searching…"}
                    explicit_doc = doc_name or args.get("doc_name")
                    if explicit_doc:
                        allowed = [explicit_doc] if explicit_doc in accessible else []
                        used_narrow_route = True
                    elif use_auto_filter:
                        routed = route_docs_from_query(dq, catalog) or route_docs_from_query(question, catalog)
                        if routed is not None:
                            allowed = [d for d in routed if d in accessible]
                            used_narrow_route = True
                        else:
                            allowed = sorted(accessible)
                    else:
                        allowed = sorted(accessible)
                    if used_narrow_route:
                        routed_union.update(allowed)

                    if allowed:
                        hits, s1_ms, rr_ms = self._retrieve_single(
                            dense_query=dq,
                            bm25_query=bq,
                            bm25=bm25 if use_hybrid else None,
                            allowed_docs=allowed,
                            top_k=per_query_k,
                            pool_k=per_query_pool,
                            use_hybrid=use_hybrid,
                            use_rerank=use_rerank,
                            active_rerank=active_rerank,
                            active_provider=active_provider,
                        )
                        total_s1_ms += s1_ms
                        total_rr_ms += rr_ms
                    else:
                        hits = []

                    search_results.append(hits)
                    fresh_hits = []
                    for h in hits:
                        pkey = (h["doc_name"], int(h["page_number"]))
                        if pkey not in seen_tool_pages:
                            seen_tool_pages.add(pkey)
                            fresh_hits.append(h)
                    logged_calls.append({"name": fn_name, "args": {"dense_query": dq, "bm25_keywords": bq}, "hits": len(hits)})
                    gen_hits = _traced_render_md(fresh_hits)
                    all_shown_chunks.extend(gen_hits)
                    if gen_hits:
                        tool_body = format_context(gen_hits)
                    elif not allowed:
                        tool_body = "No documents are available in the user's selected search scope. Tell them clearly to upload a private PDF or switch mode to General."
                    else:
                        tool_body = "Already shown in an earlier search result."
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_body})
                elif fn_name == "calculate":
                    expr = str(args.get("expression") or "")
                    yield {"type": "status", "stage": "calculating", "detail": "Calculating…"}
                    result_str = _traced_calc(expr)
                    logged_calls.append({"name": fn_name, "args": {"expression": expr}, "result": result_str})
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
                else:
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": "Skipped."})

            if total_s1_ms:
                timings["stage1_ms"] = round(total_s1_ms, 1)
            if total_rr_ms:
                timings["rerank_ms"] = round(total_rr_ms, 1)

            yield {"type": "status", "stage": "generating", "detail": "Generating…"}
            t_gen = time.perf_counter()
            # Stream final answer (allow 1 optional calculate turn first via stream delta tool_calls).
            kw2: dict = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if searches_run > 0:
                kw2["tools"] = [_CALC_TOOL]
                kw2["tool_choice"] = "auto"
            if extra_body:
                kw2["extra_body"] = extra_body

            text_parts: list[str] = []
            tc_buf: dict[int, dict[str, str]] = {}
            for chunk in client.chat.completions.create(**kw2):
                if getattr(chunk, "usage", None):
                    _accumulate_usage(usage_total, chunk.usage)
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                if not delta:
                    continue
                if getattr(delta, "content", None):
                    text_parts.append(delta.content)
                    yield {"type": "token", "text": delta.content}
                for tc_delta in getattr(delta, "tool_calls", None) or []:
                    idx = tc_delta.index
                    entry = tc_buf.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if getattr(tc_delta, "id", None):
                        entry["id"] = tc_delta.id
                    fn = getattr(tc_delta, "function", None)
                    if fn:
                        if getattr(fn, "name", None):
                            entry["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            entry["arguments"] += fn.arguments

            if tc_buf:
                ordered_tcs = [tc_buf[i] for i in sorted(tc_buf)]
                messages.append({
                    "role": "assistant",
                    "content": "".join(text_parts),
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]},
                        }
                        for tc in ordered_tcs
                    ],
                })
                for tc in ordered_tcs:
                    try:
                        cargs = json.loads(tc["arguments"] or "{}")
                    except ValueError:
                        cargs = {}
                    expr = str(cargs.get("expression") or "")
                    if tc["name"] == "calculate":
                        yield {"type": "status", "stage": "calculating", "detail": "Calculating…"}
                        result_str = _traced_calc(expr)
                    else:
                        result_str = "Additional searches are disabled after turn 1."
                    logged_calls.append({"name": tc["name"], "args": {"expression": expr}, "result": result_str})
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result_str})
                yield {"type": "status", "stage": "generating", "detail": "Generating…"}
                tail_text = yield from _stream_completion(messages)
                final_answer = "".join(text_parts) + tail_text
            else:
                final_answer = "".join(text_parts)

            timings["generate_ms"] = round((time.perf_counter() - t_gen) * 1000, 1)
            merged_chunks = _merge_round_robin(search_results, limit=top_k) if search_results else []
            refs = all_shown_chunks or merged_chunks
            citation_check = _traced_validate_citations(final_answer, len(refs), refs)
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
            yield {
                "type": "meta",
                "citations": _format_citations(merged_chunks),
                "citation_validation": {
                    "total_cited": citation_check["total_cited"],
                    "valid_count": citation_check["valid_count"],
                    "invalid_count": citation_check["invalid_count"],
                    "validity_ratio": citation_check["validity_ratio"],
                    "invalid_citations": citation_check["invalid_citations"],
                },
                "routed_docs": sorted(routed_union) if (used_narrow_route and routed_union) else None,
                "tool_calls": logged_calls,
                "timings_ms": timings,
                "usage": usage_total,
                "collection": self.collection_name,
            }
            yield {"type": "done"}
            return

        # Deterministic streaming path (use_tools=False or provider='local')
        yield {"type": "status", "stage": "searching", "detail": "Searching…"}
        t0 = time.perf_counter()
        bm25 = self._ensure_bm25()
        allowed_docs, display_routed = self._resolve_allowed_docs(
            question,
            owner_id=owner_id,
            search_scope=search_scope,
            doc_name=doc_name,
            use_auto_filter=use_auto_filter,
        )
        timings["route_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if not allowed_docs:
            msg = "No documents are available in the selected mode. Upload a private PDF or switch to General Mode."
            yield {"type": "token", "text": msg}
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
            yield {
                "type": "meta",
                "citations": [],
                "citation_validation": _EMPTY_CITATION_CHECK,
                "routed_docs": [],
                "tool_calls": [],
                "timings_ms": timings,
                "usage": {},
                "collection": self.collection_name,
            }
            yield {"type": "done"}
            return

        top_chunks, s1_ms, rr_ms = self._retrieve_single(
            dense_query=question,
            bm25_query=question,
            bm25=bm25 if use_hybrid else None,
            allowed_docs=allowed_docs,
            top_k=top_k,
            pool_k=pool_k,
            use_hybrid=use_hybrid,
            use_rerank=use_rerank,
            active_rerank=active_rerank,
            active_provider=active_provider,
        )
        timings["stage1_ms"] = round(s1_ms, 1)
        timings["rerank_ms"] = round(rr_ms, 1)
        gen_chunks = _traced_render_md(top_chunks)

        yield {"type": "status", "stage": "generating", "detail": "Generating…"}
        t3 = time.perf_counter()
        messages_det = [
            {"role": "system", "content": get_system_prompt(search_scope)},
            {"role": "user", "content": f"Context:\n{format_context(gen_chunks)}\n\nQuestion: {question}\n\nAnswer:"},
        ]
        final_answer = yield from _stream_completion(messages_det)
        timings["generate_ms"] = round((time.perf_counter() - t3) * 1000, 1)
        citation_check = _traced_validate_citations(final_answer, len(gen_chunks), gen_chunks)
        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
        yield {
            "type": "meta",
            "citations": _format_citations(top_chunks),
            "citation_validation": {
                "total_cited": citation_check["total_cited"],
                "valid_count": citation_check["valid_count"],
                "invalid_count": citation_check["invalid_count"],
                "validity_ratio": citation_check["validity_ratio"],
                "invalid_citations": citation_check["invalid_citations"],
            },
            "routed_docs": display_routed,
            "tool_calls": [],
            "timings_ms": timings,
            "usage": usage_total,
            "collection": self.collection_name,
        }
        yield {"type": "done"}


rag_service = RAGService()
