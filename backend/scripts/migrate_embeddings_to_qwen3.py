"""Resumable migration: re-embed all chunks from source Qdrant collection via Nebius Qwen3-Embedding-8B."""

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from src.config import (
    EMBEDDING_MODEL_NAME,
    NEBIUS_API_KEY,
    NEBIUS_EMBED_BASE_URL,
    QDRANT_URL,
)
from src.ingestion.embedder import NebiusAPIEmbedder
from src.retrieval.qdrant_store import (
    chunk_point_id,
    ensure_collection,
    get_client,
    upsert_chunks,
)

PRICE_PER_1M_TOKENS = 0.01  # Nebius Token Factory Qwen/Qwen3-Embedding-8B


def scroll_all_chunks(client, collection: str) -> list[dict]:
    chunks: list[dict] = []
    offset = None
    while True:
        pts, offset = client.scroll(
            collection_name=collection,
            limit=500,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in pts:
            pl = p.payload or {}
            chunks.append({
                "chunk_id": pl["chunk_id"],
                "doc_name": pl["doc_name"],
                "page_number": pl["page_number"],
                "text": pl.get("text", ""),
                "token_count": pl.get("token_count", 0),
                "owner_id": str(pl.get("owner_id", "public")),
            })
        if offset is None:
            break
    return chunks


def fetch_existing_ids(client, collection: str) -> set[str]:
    if not client.collection_exists(collection):
        return set()
    ids: set[str] = set()
    offset = None
    while True:
        pts, offset = client.scroll(
            collection_name=collection,
            limit=1000,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for p in pts:
            ids.add(str(p.id))
        if offset is None:
            break
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate Qdrant chunks to Qwen3-Embedding-8B (4096-d).")
    parser.add_argument("--source", default="financebench_full150_1024")
    parser.add_argument("--target", default="financebench_full150_qwen3")
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    parser.add_argument("--base-url", default=NEBIUS_EMBED_BASE_URL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit.")
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    client = get_client(QDRANT_URL)
    print(f"Scrolling chunks from '{args.source}' ...")
    all_chunks = scroll_all_chunks(client, args.source)
    if args.limit > 0:
        all_chunks = all_chunks[: args.limit]
    print(f"Loaded {len(all_chunks):,} chunks (model={args.model or EMBEDDING_MODEL_NAME}).")

    if args.recreate:
        existing: set[str] = set()
    else:
        existing = fetch_existing_ids(client, args.target)
    todo = [c for c in all_chunks if chunk_point_id(c["chunk_id"]) not in existing]
    print(f"Already in '{args.target}': {len(existing):,} | Remaining to embed: {len(todo):,}")
    if not todo:
        print("Nothing to migrate — target collection is complete.")
        return

    embedder = NebiusAPIEmbedder(
        model_name=args.model,
        base_url=args.base_url,
        api_key=NEBIUS_API_KEY,
    )

    # Probe first item to confirm exact vector dimension before creating collection.
    probe_vecs, probe_tok = embedder._embed_batch([todo[0]["text"]])
    dim = len(probe_vecs[0])
    print(f"Confirmed API dimension={dim} (probe_tokens={probe_tok}).")
    ensure_collection(client, collection_name=args.target, dim=dim, recreate=args.recreate)
    upsert_chunks(client, [todo[0]], probe_vecs, collection_name=args.target, batch_size=1)

    rest = todo[1:]
    batches = [rest[i : i + args.batch_size] for i in range(0, len(rest), args.batch_size)]
    print(f"Embedding & upserting {len(rest):,} chunks in {len(batches)} batches (workers={args.workers}) ...")

    t0 = time.perf_counter()
    done_chunks = 1
    total_tokens = probe_tok
    lock = threading.Lock()

    def process_batch(batch: list[dict]) -> tuple[int, int]:
        vecs, used = embedder._embed_batch([c["text"] for c in batch])
        upsert_chunks(client, batch, vecs, collection_name=args.target, batch_size=len(batch))
        return len(batch), used

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_batch, b) for b in batches]
        for idx, fut in enumerate(as_completed(futs), start=1):
            n, used = fut.result()
            with lock:
                done_chunks += n
                total_tokens += used
                if idx % 20 == 0 or idx == len(batches):
                    elapsed = time.perf_counter() - t0
                    cost = (total_tokens / 1_000_000) * PRICE_PER_1M_TOKENS
                    rate = done_chunks / max(elapsed, 0.001)
                    print(
                        f"  [{done_chunks:,}/{len(todo):,}] batch {idx}/{len(batches)} "
                        f"tokens={total_tokens:,} est_cost=${cost:.4f} "
                        f"rate={rate:.1f} ch/s elapsed={elapsed:.1f}s"
                    )

    info = client.get_collection(args.target)
    elapsed = time.perf_counter() - t0
    cost = (total_tokens / 1_000_000) * PRICE_PER_1M_TOKENS
    print(
        f"DONE: '{args.target}' has {info.points_count:,} points (dim={dim}) | "
        f"tokens={total_tokens:,} | est_cost=${cost:.4f} | elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
