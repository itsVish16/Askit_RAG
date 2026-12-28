"""FastAPI routes for Askit RAG (readiness, documents, S3/local ingestion jobs, query)."""

import json
import re
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from src.api.auth import get_current_user, get_optional_user
from src.config import BENCHMARKS_DIR, PDF_DIR, RUNS_DIR, S3_PRESIGN_EXPIRES
from src.db.jobs import create_job, get_job, list_jobs, update_job
from src.queue.sqs import is_sqs_configured, publish_ingestion_job
from src.schemas import (
    DeleteResponse,
    DocumentInfo,
    IngestJobResponse,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
    UploadCompleteRequest,
    UploadUrlRequest,
    UploadUrlResponse,
)
from src.services.rag_service import rag_service
from src.storage.s3 import (
    build_object_key,
    create_presigned_put_url,
    head_object,
    is_s3_configured,
)
from src.worker import process_ingestion_job

router = APIRouter(prefix="/api", tags=["rag"])

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def _safe_upload_names(raw_filename: str, owner_id: int | None) -> tuple[str, str]:
    filename = Path(raw_filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    raw_stem = _SAFE_STEM_RE.sub("_", Path(filename).stem).strip("._-") or "document"
    # Namespace private uploads so users can't overwrite each other or public filings.
    safe_name = f"u{owner_id}_{raw_stem}.pdf" if owner_id is not None else f"{raw_stem}.pdf"
    return safe_name, Path(safe_name).stem


def _dispatch_job(payload: dict) -> None:
    if is_sqs_configured():
        publish_ingestion_job(payload)
        return

    def _run_local() -> None:
        try:
            process_ingestion_job(payload)
        except Exception:
            # Failure details are already recorded in SQLite by process_ingestion_job.
            pass

    threading.Thread(target=_run_local, daemon=True).start()


@router.get("/ready", response_model=ReadyResponse)
async def ready() -> ReadyResponse:
    try:
        points = rag_service.check_readiness()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Service not ready: {exc}") from exc
    return ReadyResponse(
        status="READY",
        qdrant_url=rag_service.qdrant_url,
        collection=rag_service.collection_name,
        indexed_points=points,
    )


@router.get("/benchmarks")
def get_benchmarks() -> dict:
    """Public read-only verified benchmark summaries (FinanceBench-150 + safety eval)."""

    def _load(name: str) -> dict | None:
        for base in (RUNS_DIR, BENCHMARKS_DIR):
            path = base / f"{name}.json"
            if path.exists():
                try:
                    return json.loads(path.read_text())
                except Exception:
                    return None
        return None

    run_names = [
        "e0-baseline",
        "e4a-rerank-dense50-1024",
        "e6-rewrite-funnel-1024",
        "full150-final-e2e",
        "full150-v2-e2e",
        "full150-v3-k10",
    ]
    runs = [r for name in run_names if (r := _load(name)) is not None]
    safety = _load("safety-eval")
    return {
        "dataset": "FinanceBench Open-Source (n=150, 84 SEC filings, 14,807 chunks)",
        "baselines": [
            {"label": "Patronus Naive RAG (GPT-4-Turbo)", "correctness": 0.19},
            {"label": "Patronus Full-Context (GPT-4-Turbo)", "correctness": 0.79},
        ],
        "headline_run": "full150-v3-k10",
        "runs": runs,
        "safety": safety,
    }


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents(current_user: dict | None = Depends(get_optional_user)) -> list[DocumentInfo]:
    owner_id = current_user["id"] if current_user else None
    try:
        docs = rag_service.list_documents(owner_id=owner_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {exc}") from exc
    return [DocumentInfo(**d) for d in docs]


@router.post("/documents/upload-url", response_model=UploadUrlResponse)
def request_upload_url(
    payload: UploadUrlRequest,
    current_user: dict = Depends(get_current_user),
) -> UploadUrlResponse:
    if not is_s3_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="S3 uploads are not configured (set S3_BUCKET in backend/.env).",
        )
    if payload.content_type.strip().lower() != "application/pdf":
        raise HTTPException(status_code=400, detail="content_type must be application/pdf.")

    owner_id = int(current_user["id"])
    safe_name, doc_name = _safe_upload_names(payload.filename, owner_id)
    job = create_job(
        doc_name=doc_name,
        filename=safe_name,
        collection=rag_service.collection_name,
        owner_id=owner_id,
        initial_status="awaiting_upload",
    )
    s3_key = build_object_key(job["job_id"], safe_name, owner_id=owner_id)
    update_job(job["job_id"], status="awaiting_upload", s3_key=s3_key)

    try:
        upload_url = create_presigned_put_url(
            s3_key,
            content_type="application/pdf",
            expires_in=S3_PRESIGN_EXPIRES,
        )
    except Exception as exc:
        update_job(job["job_id"], status="failed", error=str(exc))
        raise HTTPException(status_code=503, detail=f"Could not sign upload URL: {exc}") from exc

    return UploadUrlResponse(
        upload_mode="s3",
        job_id=job["job_id"],
        doc_name=doc_name,
        filename=safe_name,
        s3_key=s3_key,
        upload_url=upload_url,
        method="PUT",
        headers={"Content-Type": "application/pdf"},
        expires_in=S3_PRESIGN_EXPIRES,
    )


@router.post(
    "/documents/upload-complete",
    response_model=IngestJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def complete_upload(
    payload: UploadCompleteRequest,
    current_user: dict = Depends(get_current_user),
) -> IngestJobResponse:
    job = get_job(payload.job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{payload.job_id}' not found.")

    owner_id = int(current_user["id"])
    if job.get("owner_id") != owner_id:
        raise HTTPException(status_code=404, detail=f"Job '{payload.job_id}' not found.")
    if job["status"] != "awaiting_upload":
        return IngestJobResponse(**job)

    s3_key = job.get("s3_key")
    if not s3_key:
        raise HTTPException(status_code=400, detail="Job does not have an S3 object key.")

    try:
        meta = head_object(s3_key)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file not found in S3 yet: {exc}",
        ) from exc

    content_len = int(meta.get("ContentLength", 0) or 0)
    if content_len == 0:
        update_job(job["job_id"], status="failed", error="Uploaded file is empty.")
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if content_len > MAX_UPLOAD_BYTES:
        update_job(job["job_id"], status="failed", error="File exceeds 50 MB limit.")
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit.")

    updated = update_job(job["job_id"], status="queued")
    assert updated is not None
    job_payload = {
        "job_id": updated["job_id"],
        "doc_name": updated["doc_name"],
        "filename": updated["filename"],
        "owner_id": owner_id,
        "s3_key": s3_key,
        "collection": updated["collection"],
    }
    try:
        _dispatch_job(job_payload)
    except Exception as exc:
        update_job(updated["job_id"], status="failed", error=f"Queue publish failed: {exc}")
        raise HTTPException(status_code=503, detail=f"Failed to enqueue job: {exc}") from exc

    return IngestJobResponse(**updated)


@router.post(
    "/documents/ingest",
    response_model=IngestJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def ingest_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
) -> IngestJobResponse:
    """Direct multipart upload fallback for local development without S3 (private only)."""
    owner_id = int(current_user["id"])
    safe_name, doc_name = _safe_upload_names(file.filename or "", owner_id)

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="File header does not match a valid PDF.")

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    dest = PDF_DIR / safe_name
    dest.write_bytes(data)

    job = create_job(
        doc_name=doc_name,
        filename=safe_name,
        collection=rag_service.collection_name,
        owner_id=owner_id,
    )
    _dispatch_job({
        "job_id": job["job_id"],
        "doc_name": doc_name,
        "filename": safe_name,
        "owner_id": owner_id,
        "local_path": str(dest),
        "collection": job["collection"],
    })
    return IngestJobResponse(**job)


@router.get("/documents/jobs", response_model=list[IngestJobResponse])
def get_ingestion_jobs(
    current_user: dict | None = Depends(get_optional_user),
) -> list[IngestJobResponse]:
    owner_id = current_user["id"] if current_user else None
    return [IngestJobResponse(**j) for j in list_jobs(owner_id=owner_id)]


@router.get("/documents/jobs/{job_id}", response_model=IngestJobResponse)
def get_ingestion_job(
    job_id: str,
    current_user: dict | None = Depends(get_optional_user),
) -> IngestJobResponse:
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    owner_id = current_user["id"] if current_user else None
    if job.get("owner_id") != owner_id:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    # Separate worker processes write directly to Qdrant; refresh local BM25 cache once ready.
    if job["status"] == "ready" and job["doc_name"] not in rag_service._doc_counts:
        rag_service.invalidate_cache()
    return IngestJobResponse(**job)


@router.delete("/documents/{doc_name}", response_model=DeleteResponse)
def delete_document(
    doc_name: str,
    current_user: dict = Depends(get_current_user),
) -> DeleteResponse:
    owner_id = int(current_user["id"])
    try:
        deleted = rag_service.delete_document(doc_name, owner_id=owner_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Delete failed: {exc}") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_name}' not found.")
    return DeleteResponse(
        doc_name=doc_name,
        deleted=True,
        collection=rag_service.collection_name,
    )


@router.post("/query", response_model=QueryResponse)
def query_documents(
    payload: QueryRequest,
    current_user: dict | None = Depends(get_optional_user),
) -> QueryResponse:
    owner_id = current_user["id"] if current_user else None
    try:
        result = rag_service.answer_query(
            question=payload.question,
            top_k=payload.top_k,
            pool_k=payload.pool_k,
            use_hybrid=payload.use_hybrid,
            use_auto_filter=payload.use_auto_filter,
            use_rerank=payload.use_rerank,
            use_tools=payload.use_tools,
            rerank_mode=payload.rerank_mode,
            provider=payload.provider,
            doc_name=payload.doc_name,
            search_scope=payload.search_scope,
            owner_id=owner_id,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Query failed: {exc}") from exc
    return QueryResponse(**result)


@router.post("/query/stream")
def query_documents_stream(
    payload: QueryRequest,
    current_user: dict | None = Depends(get_optional_user),
):
    """Server-Sent Events endpoint streaming status updates, tokens, and final metadata."""
    owner_id = current_user["id"] if current_user else None

    def event_gen():
        try:
            for event in rag_service.stream_query(
                question=payload.question,
                top_k=payload.top_k,
                pool_k=payload.pool_k,
                use_hybrid=payload.use_hybrid,
                use_auto_filter=payload.use_auto_filter,
                use_rerank=payload.use_rerank,
                use_tools=payload.use_tools,
                rerank_mode=payload.rerank_mode,
                provider=payload.provider,
                doc_name=payload.doc_name,
                search_scope=payload.search_scope,
                owner_id=owner_id,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
