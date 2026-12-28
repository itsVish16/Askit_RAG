"""Ingest FinanceBench subset PDFs into Qdrant using local BAAI/bge-m3."""

import argparse
import json
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    FULL150_MANIFEST_PATH,
    MANIFEST_PATH,
    PDF_DIR,
    QDRANT_COLLECTION,
    QDRANT_URL,
)
from src.ingestion.chunker import chunk_pages
from src.ingestion.embedder import get_embedder
from src.ingestion.parser import parse_pdf
from src.retrieval.qdrant_store import ensure_collection, get_client, upsert_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FinanceBench PDFs into Qdrant.")
    default_manifest = str(FULL150_MANIFEST_PATH if FULL150_MANIFEST_PATH.exists() else MANIFEST_PATH)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
    parser.add_argument("--manifest", default=default_manifest, help="Path to manifest JSON listing PDFs to ingest.")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--recreate", action="store_true", help="Drop & recreate collection first.")
    parser.add_argument(
        "--docs",
        nargs="*",
        help="Optional subset of doc_names to ingest (e.g. --docs 3M_2018_10K).",
    )
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    docs = manifest["documents"]
    if args.docs:
        wanted = set(args.docs)
        docs = [d for d in docs if d["doc_name"] in wanted]
        if not docs:
            raise ValueError(f"No matching docs found in manifest for {args.docs}")

    print(
        f"Ingesting {len(docs)} PDF(s) -> collection='{args.collection}' "
        f"(chunk_size={args.chunk_size}, overlap={args.overlap})"
    )

    t0 = time.time()
    all_chunks: list[dict] = []
    for d in docs:
        pdf_path = PDF_DIR / d["filename"]
        pages = parse_pdf(pdf_path)
        chunks = chunk_pages(pages, chunk_size=args.chunk_size, overlap=args.overlap)
        print(f"  parsed {d['doc_name']}: {len(pages)} pages -> {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"Total chunks to embed: {len(all_chunks)} (parsed in {time.time() - t0:.1f}s)")

    embedder = get_embedder()
    t1 = time.time()
    vectors = embedder.embed_texts(
        [c["text"] for c in all_chunks],
        batch_size=args.batch_size,
        max_length=min(max(args.chunk_size, 512), 8192),
        show_progress=True,
    )
    print(f"Embedded {len(vectors)} chunks in {time.time() - t1:.1f}s")

    client = get_client(QDRANT_URL)
    ensure_collection(client, collection_name=args.collection, dim=len(vectors[0]), recreate=args.recreate)
    t2 = time.time()
    count = upsert_chunks(client, all_chunks, vectors, collection_name=args.collection)
    print(f"Upserted {count} points into '{args.collection}' in {time.time() - t2:.1f}s")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
