"""Offline unit and API test suite for Askit RAG (zero network, zero GPU, zero API cost)."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from src.config import FULL150_MANIFEST_PATH, FULL150_PATH, MANIFEST_PATH, SUBSET_PATH
from src.eval.metrics import compute_retrieval_metrics
from src.generation.calculator import (
    detect_table_scale,
    percent_change,
    ratio,
    safe_eval_expr,
)
from src.generation.citations import extract_citations, validate_citations
from src.ingestion.chunker import chunk_pages
from src.retrieval.hybrid import (
    expand_financial_synonyms,
    reciprocal_rank_fusion,
    route_docs_from_query,
    tokenize_for_bm25,
)
from src.retrieval.reranker import (
    _parse_ranked_indices,
    _truncate_snippet,
    blend_stage1_and_rerank,
    split_windows,
)


# --- Citation validation ---
def test_citation_extraction_and_validation():
    chunks = [
        {"doc_name": "3M_2018_10K", "page_number": 59, "text": "..."},
        {"doc_name": "3M_2023Q2_10Q", "page_number": 4, "text": "..."},
    ]
    answer = (
        "CapEx was $1,577M [3M_2018_10K, page 59]. "
        "Cash was $4,258M [3M_2023Q2_10Q, 4]. "
        "Fake claim [3M_2018_10K, page 999]."
    )
    extracted = extract_citations(answer)
    assert ("3M_2018_10K", 59) in extracted
    assert ("3M_2023Q2_10Q", 4) in extracted
    assert ("3M_2018_10K", 999) in extracted

    check = validate_citations(answer, chunks)
    assert check["total_cited"] == 3
    assert check["valid_count"] == 2
    assert check["invalid_count"] == 1
    assert check["invalid_citations"] == [{"doc_name": "3M_2018_10K", "page_number": 999}]
    assert check["validity_ratio"] == pytest.approx(2 / 3, abs=1e-3)


def test_citation_validation_no_citations_is_valid():
    check = validate_citations("Insufficient evidence in the documents.", [])
    assert check["total_cited"] == 0
    assert check["validity_ratio"] == 1.0


# --- Safe AST calculator ---
def test_calculator_arithmetic_and_helpers():
    assert safe_eval_expr("(15,754 - 5,280) / 10,936") == pytest.approx(0.957754, abs=1e-4)
    assert safe_eval_expr("round(abs(-3.456), 2)") == 3.46
    assert percent_change(100, 125) == 25.0
    assert percent_change(200, 150) == -25.0
    assert ratio(9261, 10936) == 0.8468


def test_calculator_detects_table_scales():
    assert detect_table_scale("(Dollars in millions, except per share)") == ("millions", 1e6)
    assert detect_table_scale("Values reported in billions") == ("billions", 1e9)
    assert detect_table_scale("(in thousands)") == ("thousands", 1e3)
    assert detect_table_scale("No unit header") == ("units", 1.0)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd').read()",
        "2 ** 10000",
        "1 / 0",
    ],
)
def test_calculator_blocks_unsafe_or_invalid_expressions(expr):
    with pytest.raises((ValueError, ZeroDivisionError)):
        safe_eval_expr(expr)


# --- Chunker & Retrieval ---
def test_chunker_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=512, overlap=600)
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=512, overlap=-1)


def test_bm25_tokenizer_strips_commas_and_stopwords():
    toks = tokenize_for_bm25("What was the FY2018 CapEx of $1,577 million for 3M?")
    assert toks == ["fy2018", "capex", "1577", "million", "3m"]


def test_rrf_fuses_ranks_without_scale_bias():
    dense = [
        {"chunk_id": "c1", "doc_name": "A", "page_number": 1, "score": 0.90},
        {"chunk_id": "c2", "doc_name": "A", "page_number": 2, "score": 0.85},
    ]
    sparse = [
        {"chunk_id": "c2", "doc_name": "A", "page_number": 2, "score": 40.0},
        {"chunk_id": "c3", "doc_name": "A", "page_number": 3, "score": 10.0},
    ]
    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=3)
    assert fused[0]["chunk_id"] == "c2"


def test_retrieval_metrics_math():
    chunks = [
        {"doc_name": "A", "page_number": 1},
        {"doc_name": "A", "page_number": 5},
        {"doc_name": "A", "page_number": 5},
        {"doc_name": "B", "page_number": 2},
        {"doc_name": "A", "page_number": 9},
    ]
    ev = [{"doc_name": "A", "page_number": 5}, {"doc_name": "A", "page_number": 7}]
    m = compute_retrieval_metrics(chunks, ev, k=5)
    assert m == {"hit_at_k": 1.0, "recall_at_k": 0.5, "precision_at_k": 0.4, "mrr_at_k": 0.5}


def test_router_perfect_recall_on_financebench_subset():
    if not (MANIFEST_PATH.exists() and SUBSET_PATH.exists()):
        pytest.skip("FinanceBench subset files not present.")
    manifest_docs = json.loads(MANIFEST_PATH.read_text())["documents"]
    rows = [json.loads(line) for line in SUBSET_PATH.read_text().splitlines() if line.strip()]
    for r in rows:
        routed = route_docs_from_query(r["question"], manifest_docs)
        assert routed is None or r["doc_name"] in routed, f"Dropped {r['doc_name']} for {r['financebench_id']}"


def test_router_dynamic_unseen_company_and_full150():
    # Dynamic unseen company (not in COMPANY_ALIASES) should route via manifest `company`.
    fake_docs = [
        {"doc_name": "STARBUCKS_2023_10K", "company": "Starbucks Corporation"},
        {"doc_name": "TESLA_2022_10K", "company": "Tesla Inc."},
    ]
    assert route_docs_from_query("What was Starbucks revenue in 2023?", fake_docs) == [
        "STARBUCKS_2023_10K"
    ]
    assert route_docs_from_query("What was Tesla's cash flow?", fake_docs) == [
        "TESLA_2022_10K"
    ]

    if not (FULL150_MANIFEST_PATH.exists() and FULL150_PATH.exists()):
        return
    manifest_docs = json.loads(FULL150_MANIFEST_PATH.read_text())["documents"]
    rows = [json.loads(line) for line in FULL150_PATH.read_text().splitlines() if line.strip()]
    for r in rows:
        routed = route_docs_from_query(r["question"], manifest_docs)
        assert routed is None or r["doc_name"] in routed, f"Dropped {r['doc_name']} for {r['financebench_id']}"


def test_reranker_helpers():
    assert _parse_ranked_indices("[4, 1, 4, 99, 0]", 10) == [4, 1, 0]
    snip = _truncate_snippet("A" * 500 + "M" * 500 + "Z" * 500, max_chars=200)
    assert snip.startswith("AAAA") and snip.endswith("ZZZZ")


def test_synonyms_windows_and_rrf_blend():
    expanded = expand_financial_synonyms("What was FY22 CapEx and COGS?")
    assert "capital expenditures" in expanded
    assert "cost of goods sold" in expanded

    long_text = " ".join([f"line{i}" for i in range(1000)])
    wins = split_windows(long_text, win_chars=1400, overlap_chars=250, max_windows=4)
    assert 2 <= len(wins) <= 4
    assert wins[-1].endswith("line999")

    s1 = [{"chunk_id": "c1", "doc_name": "A", "page_number": 1}, {"chunk_id": "c2", "doc_name": "A", "page_number": 2}]
    rr = [{"chunk_id": "c2", "doc_name": "A", "page_number": 2}, {"chunk_id": "c1", "doc_name": "A", "page_number": 1}]
    blended = blend_stage1_and_rerank(s1, rr, stage1_weight=1.0, rerank_weight=0.7, rrf_k=20)
    assert blended[0]["chunk_id"] == "c1"


# --- Auth & API validation ---
def test_auth_and_api_validation(tmp_path, monkeypatch):
    db_file = tmp_path / "test_users.sqlite"
    monkeypatch.setenv("AUTH_DB_PATH", str(db_file))
    monkeypatch.setenv("JWT_SECRET", "test-secret-key-for-pytest-only-32bytes")

    # Reload modules so AUTH_DB_PATH points at the isolated temp DB.
    import importlib

    import src.api.auth as auth_mod
    import src.db.users as users_mod
    import src.main as main_mod

    importlib.reload(users_mod)
    importlib.reload(auth_mod)
    importlib.reload(main_mod)

    client = TestClient(main_mod.app)

    # Health
    assert client.get("/api/health").status_code == 200

    # Register
    reg = client.post(
        "/api/auth/register",
        json={"name": "Ada Lovelace", "email": "ada@example.com", "password": "StrongPassword!1"},
    )
    assert reg.status_code == 201, reg.text
    token = reg.json()["access_token"]
    assert token

    # Duplicate email -> 409
    dup = client.post(
        "/api/auth/register",
        json={"name": "Ada Two", "email": "ada@example.com", "password": "StrongPassword!1"},
    )
    assert dup.status_code == 409

    # Login success & failure
    bad = client.post(
        "/api/auth/login",
        json={"email": "ada@example.com", "password": "wrong-password"},
    )
    assert bad.status_code == 401
    ok = client.post(
        "/api/auth/login",
        json={"email": "ada@example.com", "password": "StrongPassword!1"},
    )
    assert ok.status_code == 200

    # /me requires valid bearer token
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer bad.jwt"}).status_code == 401
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "ada@example.com"

    # Uploads require auth (users cannot upload anonymously into the shared General corpus)
    assert client.post("/api/documents/ingest", files={"file": ("notes.txt", b"hi", "text/plain")}).status_code == 401
    assert client.post(
        "/api/documents/upload-url",
        json={"filename": "report.pdf", "content_type": "application/pdf", "size_bytes": 1024},
    ).status_code == 401

    auth_hdr = {"Authorization": f"Bearer {token}"}
    r_ext = client.post("/api/documents/ingest", headers=auth_hdr, files={"file": ("notes.txt", b"hi", "text/plain")})
    assert r_ext.status_code == 400
    r_magic = client.post("/api/documents/ingest", headers=auth_hdr, files={"file": ("fake.pdf", b"nope", "application/pdf")})
    assert r_magic.status_code == 400

    # Empty query rejected
    assert client.post("/api/query", json={"question": ""}).status_code == 422

    # X-Request-ID middleware propagates client ID and generates one when omitted
    h1 = client.get("/api/health", headers={"X-Request-ID": "trace-abc-123"})
    assert h1.headers.get("X-Request-ID") == "trace-abc-123"
    h2 = client.get("/api/health")
    assert len(h2.headers.get("X-Request-ID", "")) >= 8

    # REQUIRE_AUTH_FOR_RAG=true rejects unauthenticated RAG access with 401
    monkeypatch.setenv("REQUIRE_AUTH_FOR_RAG", "true")
    assert client.get("/api/documents").status_code == 401
    assert client.post("/api/query", json={"question": "test"}).status_code == 401
    monkeypatch.setenv("REQUIRE_AUTH_FOR_RAG", "false")


def test_async_job_store_and_tenant_acl(tmp_path, monkeypatch):
    import importlib

    import src.db.jobs as jobs_mod
    from src.services.rag_service import RAGService

    db_file = tmp_path / "test_jobs.sqlite"
    monkeypatch.setenv("AUTH_DB_PATH", str(db_file))
    importlib.reload(jobs_mod)

    job = jobs_mod.create_job(doc_name="PRIVATE_DOC", filename="PRIVATE_DOC.pdf", collection="c1", owner_id=1)
    assert job["status"] == "queued"
    updated = jobs_mod.update_job(job["job_id"], status="parsing")
    assert updated is not None and updated["status"] == "parsing"
    done = jobs_mod.update_job(job["job_id"], status="ready", pages=10, chunks=12)
    assert done is not None and done["status"] == "ready" and done["chunks"] == 12
    assert len(jobs_mod.list_jobs(owner_id=1)) == 1
    assert len(jobs_mod.list_jobs(owner_id=2)) == 0

    # ACL isolation check: user 1 sees public + own, never user 2's private doc
    svc = RAGService(collection_name="dummy")
    svc._doc_owners = {"PUB_10K": "public", "U1_DOC": "1", "U2_SECRET": "2"}
    assert svc._accessible_docs(owner_id=None) == {"PUB_10K"}
    assert svc._accessible_docs(owner_id=1) == {"PUB_10K", "U1_DOC"}
    assert svc._accessible_docs(owner_id=2) == {"PUB_10K", "U2_SECRET"}
    assert svc._accessible_docs(owner_id=1, search_scope="mine") == {"U1_DOC"}
    assert svc._accessible_docs(owner_id=1, search_scope="public") == {"PUB_10K"}
    assert svc._accessible_docs(owner_id=None, search_scope="mine") == set()


def test_greeting_fast_path_skips_rag():
    from src.services.rag_service import _fast_path_reply

    assert _fast_path_reply("hey", 84) is not None
    assert _fast_path_reply("Hello!", 84) is not None
    assert _fast_path_reply("thanks!", 84) is not None
    assert _fast_path_reply("what can you do?", 84) is not None
    assert _fast_path_reply("What was 3M CapEx in 2018?", 84) is None


def test_round_robin_merge_dedupes_pages_fairly():
    from src.services.rag_service import _merge_round_robin

    amd = [
        {"doc_name": "AMD_2022_10K", "page_number": 50, "text": "a1"},
        {"doc_name": "AMD_2022_10K", "page_number": 50, "text": "dup"},
        {"doc_name": "AMD_2022_10K", "page_number": 51, "text": "a2"},
    ]
    boeing = [
        {"doc_name": "BOEING_2022_10K", "page_number": 60, "text": "b1"},
        {"doc_name": "BOEING_2022_10K", "page_number": 61, "text": "b2"},
    ]
    merged = _merge_round_robin([amd, boeing], limit=4)
    assert [(m["doc_name"], m["page_number"]) for m in merged] == [
        ("AMD_2022_10K", 50),
        ("BOEING_2022_10K", 60),
        ("BOEING_2022_10K", 61),
        ("AMD_2022_10K", 51),
    ]


def test_parse_fireworks_rerank_response():
    from src.retrieval.reranker import parse_fireworks_rerank_response

    cands = [
        {"chunk_id": "c0", "doc_name": "A", "page_number": 0, "text": "x"},
        {"chunk_id": "c1", "doc_name": "A", "page_number": 1, "text": "y"},
        {"chunk_id": "c2", "doc_name": "A", "page_number": 2, "text": "z"},
    ]
    out = parse_fireworks_rerank_response(
        {"data": [{"index": 2, "relevance_score": 0.97}, {"index": 0, "relevance_score": 0.51}]},
        cands,
    )
    assert [x["chunk_id"] for x in out] == ["c2", "c0", "c1"]
    assert out[0]["rerank_score"] == 0.97
    assert out[0]["rank"] == 1
    assert out[0]["biencoder_rank"] == 3


def test_mode_system_prompts_and_benchmarks_endpoint():
    import src.main as main_mod
    from src.generation.llm import get_system_prompt

    general_p = get_system_prompt("public")
    personal_p = get_system_prompt("mine")
    assert "SEC filings" in general_p
    assert "private uploaded PDFs" in personal_p
    assert general_p != personal_p

    client = TestClient(main_mod.app)
    res = client.get("/api/benchmarks")
    assert res.status_code == 200
    data = res.json()
    assert data["headline_run"] == "full150-v3-k10"
    assert len(data["runs"]) >= 1


def test_query_stream_greeting_emits_sse():
    import src.main as main_mod

    client = TestClient(main_mod.app)
    with client.stream(
        "POST",
        "/api/query/stream",
        json={"question": "hey", "search_scope": "public"},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        body = "".join(resp.iter_text())
    events = [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]
    types = [e["type"] for e in events]
    assert "token" in types and "meta" in types and types[-1] == "done"


def test_nebius_api_embedder_batches_and_preserves_order():
    from types import SimpleNamespace

    from src.ingestion.embedder import NebiusAPIEmbedder

    emb = NebiusAPIEmbedder(
        model_name="Qwen/Qwen3-Embedding-8B",
        base_url="https://api.tokenfactory.eu-north1.nebius.com/v1/",
        api_key="test-key",
    )

    calls: list[list[str]] = []

    def fake_create(model, input):
        calls.append(list(input))
        # Return items out of order to verify index sorting.
        items = [
            SimpleNamespace(index=i, embedding=[float(len(t)), float(i)])
            for i, t in enumerate(input)
        ]
        items.reverse()
        return SimpleNamespace(data=items, usage=SimpleNamespace(prompt_tokens=len(input) * 5))

    emb.client.embeddings.create = fake_create  # type: ignore[method-assign]
    vecs = emb.embed_texts(["a", "bb", "ccc", "dddd"], batch_size=2)
    assert len(calls) == 2
    assert vecs == [[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0]]
    assert emb.total_prompt_tokens == 20


def test_list_jobs_does_not_leak_private_jobs_to_guests(tmp_path):
    from src.db.jobs import create_job, list_jobs

    db = tmp_path / "jobs.sqlite"
    create_job("u1_secret", "u1_secret.pdf", "col", owner_id=1, db_path=db)
    create_job("guest_doc", "guest_doc.pdf", "col", owner_id=None, db_path=db)

    guest_jobs = list_jobs(owner_id=None, db_path=db)
    u1_jobs = list_jobs(owner_id=1, db_path=db)
    assert [j["doc_name"] for j in guest_jobs] == ["guest_doc"]
    assert [j["doc_name"] for j in u1_jobs] == ["u1_secret"]


def test_delete_document_blocks_public_and_other_users():
    from src.services.rag_service import RAGService

    svc = RAGService()
    svc._doc_counts = {"3M_2018_10K": 10, "u1_notes": 2}
    svc._doc_owners = {"3M_2018_10K": "public", "u1_notes": "1"}
    svc._bm25 = object()  # type: ignore[assignment]

    assert svc.delete_document("3M_2018_10K", owner_id=None) is False
    assert svc.delete_document("3M_2018_10K", owner_id=1) is False
    assert svc.delete_document("u1_notes", owner_id=None) is False
    assert svc.delete_document("u1_notes", owner_id=2) is False


def test_table_renderer_blocks_path_traversal():
    from src.ingestion.table_renderer import render_page_markdown

    assert render_page_markdown("../../etc/passwd", 0) is None
    assert render_page_markdown("../secret", 0) is None


def test_dev_jwt_secret_persists_across_cache_reset(tmp_path, monkeypatch):
    from src.core import security

    secret_file = tmp_path / ".jwt_secret"
    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setattr(security, "_DEV_SECRET_FILE", secret_file)
    monkeypatch.setattr(security, "_cached_dev_secret", None)

    s1 = security._jwt_secret()
    monkeypatch.setattr(security, "_cached_dev_secret", None)
    s2 = security._jwt_secret()
    assert s1 == s2 and len(s1) == 64


def test_s3_presigned_upload_and_sqs_publish_flow(tmp_path, monkeypatch):
    import src.api.routes as routes_mod
    import src.db.jobs as jobs_mod
    import src.main as main_mod

    test_db = tmp_path / "jobs.sqlite"
    monkeypatch.setattr(jobs_mod, "DEFAULT_JOBS_DB", test_db)
    monkeypatch.setattr(routes_mod, "create_job", lambda **kw: jobs_mod.create_job(db_path=test_db, **kw))
    monkeypatch.setattr(routes_mod, "update_job", lambda *a, **kw: jobs_mod.update_job(*a, db_path=test_db, **kw))
    monkeypatch.setattr(routes_mod, "get_job", lambda jid: jobs_mod.get_job(jid, db_path=test_db))

    client = TestClient(main_mod.app)

    # 0. Unauthenticated upload requests are rejected with 401.
    assert client.post(
        "/api/documents/upload-url",
        json={"filename": "report.pdf", "content_type": "application/pdf", "size_bytes": 1024},
    ).status_code == 401

    main_mod.app.dependency_overrides[routes_mod.get_current_user] = lambda: {
        "id": 7,
        "name": "Tester",
        "email": "tester@example.com",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    try:
        # 1. Returns 503 when S3 isn't configured (triggers frontend local fallback).
        monkeypatch.setattr(routes_mod, "is_s3_configured", lambda: False)
        r_off = client.post(
            "/api/documents/upload-url",
            json={"filename": "report.pdf", "content_type": "application/pdf", "size_bytes": 1024},
        )
        assert r_off.status_code == 503

        # 2. Signed URL + completion publishes to SQS when configured (scoped to user u7).
        published: list[dict] = []
        monkeypatch.setattr(routes_mod, "is_s3_configured", lambda: True)
        monkeypatch.setattr(routes_mod, "create_presigned_put_url", lambda key, **kw: f"https://s3.test/{key}")
        monkeypatch.setattr(routes_mod, "head_object", lambda key: {"ContentLength": 2048})
        monkeypatch.setattr(routes_mod, "is_sqs_configured", lambda: True)
        monkeypatch.setattr(routes_mod, "publish_ingestion_job", lambda payload: published.append(payload) or "msg-1")

        r_bad = client.post(
            "/api/documents/upload-url",
            json={"filename": "notes.txt", "content_type": "application/pdf", "size_bytes": 1024},
        )
        assert r_bad.status_code == 400

        r_url = client.post(
            "/api/documents/upload-url",
            json={"filename": "earnings.pdf", "content_type": "application/pdf", "size_bytes": 2048},
        )
        assert r_url.status_code == 200
        signed = r_url.json()
        assert signed["upload_mode"] == "s3"
        assert signed["s3_key"].startswith("uploads/u7/")
        assert signed["upload_url"].startswith("https://s3.test/")

        r_done = client.post("/api/documents/upload-complete", json={"job_id": signed["job_id"]})
        assert r_done.status_code == 202
        assert r_done.json()["status"] == "queued"
        assert len(published) == 1
        assert published[0]["owner_id"] == 7
        assert published[0]["s3_key"] == signed["s3_key"]
    finally:
        main_mod.app.dependency_overrides.clear()


def test_worker_validates_pdf_and_updates_status(tmp_path, monkeypatch):
    import src.db.jobs as jobs_mod
    import src.worker as worker_mod

    test_db = tmp_path / "jobs.sqlite"
    monkeypatch.setattr(worker_mod, "update_job", lambda *a, **kw: jobs_mod.update_job(*a, db_path=test_db, **kw))

    # Reject corrupt non-PDF downloaded from S3 with non-retryable InvalidPDFError.
    bad_job = jobs_mod.create_job("bad", "bad.pdf", "col", s3_key="uploads/bad.pdf", db_path=test_db)
    monkeypatch.setattr(worker_mod, "download_to_path", lambda key, dest: dest.write_bytes(b"not a pdf") and dest)
    with pytest.raises(worker_mod.InvalidPDFError):
        worker_mod.process_ingestion_job({
            "job_id": bad_job["job_id"],
            "doc_name": "bad",
            "filename": "bad.pdf",
            "s3_key": "uploads/bad.pdf",
        })
    assert jobs_mod.get_job(bad_job["job_id"], db_path=test_db)["status"] == "failed"

    # Valid PDF indexes cleanly and marks job ready.
    good_job = jobs_mod.create_job("u1_ok", "u1_ok.pdf", "col", owner_id=1, s3_key="uploads/u1/ok.pdf", db_path=test_db)
    monkeypatch.setattr(worker_mod, "download_to_path", lambda key, dest: dest.write_bytes(b"%PDF-1.7 test") and dest)
    monkeypatch.setattr(
        worker_mod.rag_service,
        "ingest_pdf",
        lambda path, owner_id=None, on_stage=None: (
            on_stage("embedding", pages=3, chunks=7) if on_stage else None,
            {"doc_name": path.stem, "pages": 3, "chunks": 7, "elapsed_sec": 0.1},
        )[1],
    )
    res = worker_mod.process_ingestion_job({
        "job_id": good_job["job_id"],
        "doc_name": "u1_ok",
        "filename": "u1_ok.pdf",
        "owner_id": 1,
        "s3_key": "uploads/u1/ok.pdf",
    })
    assert res["chunks"] == 7
    final = jobs_mod.get_job(good_job["job_id"], db_path=test_db)
    assert final["status"] == "ready"
    assert final["pages"] == 3 and final["chunks"] == 7
