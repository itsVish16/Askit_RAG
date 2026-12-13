"""Stable Qdrant point IDs for idempotent ingestion."""

import hashlib
import uuid


def deterministic_point_id(user_id: str, sha256: str, chunk_index: int) -> str:
    """Derive a UUID from the user, file hash, and chunk index."""
    key = f"{user_id}|{sha256}|{chunk_index}".encode()
    return str(uuid.UUID(bytes=hashlib.sha256(key).digest()[:16]))


def chunk_ids(user_id: str, sha256: str, num_chunks: int) -> list[str]:
    return [deterministic_point_id(user_id, sha256, i) for i in range(num_chunks)]
