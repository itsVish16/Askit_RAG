"""Copy existing Qdrant vectors + payloads to Qdrant Cloud ($0, zero re-embedding).

Usage:
    cd backend && uv run python scripts/copy_qdrant_to_cloud.py \
        --source-url http://localhost:6333 \
        --collection financebench_full150_qwen3
"""

import argparse
import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from src.config import QDRANT_API_KEY, QDRANT_COLLECTION, QDRANT_URL
from src.retrieval.qdrant_store import ensure_collection


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy local Qdrant collection to Qdrant Cloud.")
    parser.add_argument("--source-url", default="http://localhost:6333")
    parser.add_argument("--target-url", default=QDRANT_URL)
    parser.add_argument("--target-api-key", default=QDRANT_API_KEY)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    if not args.target_url or args.target_url == args.source_url:
        raise RuntimeError(
            "Set QDRANT_URL (and QDRANT_API_KEY) in backend/.env to your Qdrant Cloud endpoint first."
        )
    if not args.target_api_key:
        raise RuntimeError("Set QDRANT_API_KEY in backend/.env first.")

    src = QdrantClient(url=args.source_url, timeout=120)
    dst = QdrantClient(url=args.target_url, api_key=args.target_api_key, timeout=120)

    info = src.get_collection(args.collection)
    dim = int(info.config.params.vectors.size)
    total = int(info.points_count or 0)
    print(f"Source '{args.collection}': {total:,} points (dim={dim}) at {args.source_url}")
    print(f"Target '{args.collection}': {args.target_url}")

    ensure_collection(dst, collection_name=args.collection, dim=dim, recreate=args.recreate)

    t0 = time.perf_counter()
    copied = 0
    offset = None
    while True:
        pts, offset = src.scroll(
            collection_name=args.collection,
            limit=args.batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        if not pts:
            break
        structs = [
            PointStruct(id=p.id, vector=p.vector, payload=p.payload or {})
            for p in pts
        ]
        dst.upsert(collection_name=args.collection, points=structs, wait=True)
        copied += len(structs)
        if copied % 640 == 0 or offset is None:
            elapsed = time.perf_counter() - t0
            rate = copied / max(elapsed, 0.001)
            print(f"  [{copied:,}/{total:,}] rate={rate:.1f} pts/s elapsed={elapsed:.1f}s")
        if offset is None:
            break

    final_count = int(dst.get_collection(args.collection).points_count or 0)
    print(f"DONE: '{args.collection}' on Qdrant Cloud has {final_count:,} points (elapsed={time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
