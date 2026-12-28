"""Qdrant vector store helpers with idempotent upserts and optional metadata filtering."""

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from src.config import EMBEDDING_DIM, QDRANT_API_KEY, QDRANT_COLLECTION, QDRANT_URL

# Fixed namespace so identical chunk_ids always map to the same Qdrant UUID.
CHUNK_UUID_NAMESPACE = uuid.UUID("c1b6a9a2-5b8d-4f6c-9c31-6e2b7a9e1d01")


def get_client(url: str = QDRANT_URL, api_key: str | None = None) -> QdrantClient:
    key = (api_key if api_key is not None else QDRANT_API_KEY) or None
    return QdrantClient(url=url, api_key=key, timeout=60)


def chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(CHUNK_UUID_NAMESPACE, chunk_id))


def ensure_collection(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION,
    dim: int = EMBEDDING_DIM,
    recreate: bool = False,
) -> None:
    exists = client.collection_exists(collection_name)
    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        # Index payload fields used for filtering.
        client.create_payload_index(
            collection_name=collection_name,
            field_name="doc_name",
            field_schema="keyword",
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="page_number",
            field_schema="integer",
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="owner_id",
            field_schema="keyword",
        )


def upsert_chunks(
    client: QdrantClient,
    chunks: list[dict],
    vectors: list[list[float]],
    collection_name: str = QDRANT_COLLECTION,
    batch_size: int = 128,
    owner_id: str | None = None,
) -> int:
    if len(chunks) != len(vectors):
        raise ValueError(f"Mismatch: {len(chunks)} chunks vs {len(vectors)} vectors")

    scope = str(owner_id) if owner_id is not None else "public"
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch_chunks = chunks[start : start + batch_size]
        batch_vecs = vectors[start : start + batch_size]
        points = [
            PointStruct(
                id=chunk_point_id(c["chunk_id"]),
                vector=v,
                payload={
                    "chunk_id": c["chunk_id"],
                    "doc_name": c["doc_name"],
                    "page_number": c["page_number"],
                    "text": c["text"],
                    "token_count": c["token_count"],
                    "owner_id": c.get("owner_id", scope),
                },
            )
            for c, v in zip(batch_chunks, batch_vecs, strict=True)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)

    return total


def search_dense(
    client: QdrantClient,
    query_vector: list[float],
    top_k: int = 5,
    collection_name: str = QDRANT_COLLECTION,
    doc_name: str | None = None,
) -> list[dict]:
    query_filter = None
    if doc_name:
        query_filter = Filter(
            must=[FieldCondition(key="doc_name", match=MatchValue(value=doc_name))]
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
