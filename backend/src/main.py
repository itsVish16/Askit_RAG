"""FastAPI entry point for Askit RAG."""

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from src.api.auth import router as auth_router
from src.api.routes import router as rag_router
from src.config import CORS_ORIGINS
from src.schemas import HealthResponse

logger = logging.getLogger("askit.api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(
    title="Askit RAG API",
    version="0.2.0",
    description="Experiment-backed financial RAG API (Qwen3-Embedding-8B + Qwen3-Reranker-8B + Qdrant + Nebius + Langfuse).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    response.headers["X-Request-ID"] = req_id
    logger.info(
        "req_id=%s method=%s path=%s status=%s latency_ms=%s",
        req_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


app.include_router(auth_router)
app.include_router(rag_router)


@app.get("/api/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    return HealthResponse(status="OK")
