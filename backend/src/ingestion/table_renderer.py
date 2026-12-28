"""On-demand Markdown table rendering via pymupdf4llm with disk + memory cache."""

import contextlib
import io
import json
import os
import tempfile
import threading
from pathlib import Path

from src.config import PDF_DIR, PROCESSED_DIR

CACHE_PATH = PROCESSED_DIR / "page_markdown_cache.json"

_lock = threading.Lock()
_cache: dict[str, str] | None = None


def _load_cache() -> dict[str, str]:
    global _cache
    if _cache is None:
        if CACHE_PATH.exists():
            try:
                loaded = json.loads(CACHE_PATH.read_text())
                _cache = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                _cache = {}
        else:
            _cache = {}
    return _cache


def _save_cache(cache: dict[str, str]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=CACHE_PATH.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(cache, handle)
        Path(tmp_path).replace(CACHE_PATH)
    except Exception:
        with contextlib.suppress(OSError):
            Path(tmp_path).unlink()
        raise


def render_page_markdown(doc_name: str, page_number: int) -> str | None:
    if not doc_name or Path(doc_name).name != doc_name:
        return None
    key = f"{doc_name}:{page_number}"
    with _lock:
        cache = _load_cache()
        if key in cache:
            return cache[key]

    pdf_path = PDF_DIR / f"{doc_name}.pdf"
    if not pdf_path.exists():
        return None

    # pymupdf4llm isn't safe to call concurrently on the same ONNX runtime.
    with _lock:
        cache = _load_cache()
        if key in cache:
            return cache[key]
        try:
            import pymupdf4llm

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                md = pymupdf4llm.to_markdown(
                    str(pdf_path),
                    pages=[int(page_number)],
                    show_progress=False,
                )
            cache[key] = md
            _save_cache(cache)
            return md
        except Exception:
            return None


def enrich_chunks_with_markdown(chunks: list[dict]) -> list[dict]:
    """Replace flattened chunk text with cached Markdown page text (deduped by page)."""
    enriched: list[dict] = []
    seen_pages: set[tuple[str, int]] = set()
    for c in chunks:
        doc_name = c["doc_name"]
        page_num = int(c["page_number"])
        key = (doc_name, page_num)
        if key in seen_pages:
            continue
        seen_pages.add(key)

        md = render_page_markdown(doc_name, page_num)
        item = dict(c)
        if md and md.strip():
            item["text"] = md
            item["rendered_markdown"] = True
        enriched.append(item)
    return enriched
