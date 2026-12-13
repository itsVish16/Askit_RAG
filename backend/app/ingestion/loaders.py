"""File-type loader registry for ingestion.

Dispatches by extension to the right loader, tags each Document with the
metadata contract the retriever layer depends on (metadata.user_id for
per-user scoping, metadata.source / filename / page for provenance).

  pdf  -> PyMuPDF text and ruled table extraction, with optional vision OCR
          for pages with sparse text.
  txt/md -> TextLoader (one Document per file).
  png/jpg/jpeg -> vision model direct (one Document per image).

Add a type by registering a loader in LOADERS below.
"""

import os
from collections.abc import Callable
from threading import Lock

import pymupdf
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

from app.config import settings
from app.core.llm import vision_llm
from app.core.logger import get_logger
from app.core.vision import extract_text_from_image, is_scanned_page, render_page_png

logger = get_logger(__name__)
_pdf_lock = Lock()


def _tag(metadata: dict, user_id: str, source: str, filename: str) -> dict:
    return {**metadata, "user_id": user_id, "source": source, "filename": filename}


def _text_outside_tables(page: pymupdf.Page, regions: list[pymupdf.Rect]) -> str:
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    lines = []
    for block in blocks:
        for line in block.get("lines", []):
            text = "".join(
                span["text"]
                for span in line["spans"]
                if not any(region.contains(pymupdf.Rect(span["bbox"])) for region in regions)
            ).strip()
            if text:
                lines.append(text)
    return "\n".join(lines)


def _extract_ruled_tables(
    page: pymupdf.Page, native_text: str, metadata: dict
) -> tuple[str, list[Document]]:
    """Return prose and one searchable record per supported table row."""
    if not native_text:
        return native_text, []

    records: list[Document] = []
    regions: list[pymupdf.Rect] = []
    try:
        paths = page.get_drawings()
        if not paths:
            return native_text, []

        tables = page.find_tables(strategy="lines_strict", paths=paths).tables
        for table_index, table in enumerate(tables, start=1):
            headers = [" ".join((name or "").split()) for name in table.header.names]
            if len(headers) < 2 or not all(headers) or len(set(headers)) != len(headers):
                continue
            rows = table.extract()
            if not table.header.external:
                rows = rows[1:]
            if any(len(row) != len(headers) or None in row for row in rows):
                continue

            row_texts = [
                " | ".join(
                    f"{header}: {' '.join(value.split())}"
                    for header, value in zip(headers, row, strict=True)
                    if value.strip()
                )
                for row in rows
            ]
            row_texts = [row for row in row_texts if row]
            if not row_texts or any(len(row) > settings.CHUNK_SIZE for row in row_texts):
                continue

            regions.append(pymupdf.Rect(table.bbox))
            records.extend(
                Document(
                    page_content=row,
                    metadata={
                        **metadata,
                        "extraction": "text",
                        "kind": "table_row",
                        "table_index": table_index,
                        "table_bbox": list(table.bbox),
                    },
                )
                for row in row_texts
            )
        return (_text_outside_tables(page, regions), records) if records else (native_text, [])
    except Exception as exc:
        logger.warning("Table extraction failed on page %s: %s", metadata["page"], exc)
        return native_text, []


def load_pdf(file_path: str, user_id: str) -> list[Document]:
    """Extract PDF prose, table rows, and optional OCR text with page metadata."""
    filename = os.path.basename(file_path)
    docs: list[Document] = []
    # PDF work can arrive from the SQS worker or a request thread.
    with _pdf_lock, pymupdf.open(file_path) as doc:
        if len(doc) > settings.MAX_PDF_PAGES:
            raise ValueError(f"too many pages ({len(doc)} > {settings.MAX_PDF_PAGES})")

        for i, page in enumerate(doc):
            metadata = _tag({"page": i + 1}, user_id, "pdf", filename)
            native_text = page.get_text().strip()
            text, table_rows = _extract_ruled_tables(page, native_text, metadata)
            extraction = "text"
            if vision_llm is not None and is_scanned_page(page):
                vision_text = extract_text_from_image(render_page_png(page))
                if vision_text:
                    text = f"{text}\n{vision_text}" if text else vision_text
                    extraction = "text+vision" if native_text else "vision"
            if text:
                docs.append(
                    Document(page_content=text, metadata={**metadata, "extraction": extraction})
                )
            docs.extend(table_rows)
    logger.info("Loaded %s text blocks from %s (user_id=%s)", len(docs), filename, user_id)
    return docs


def load_text(file_path: str, user_id: str) -> list[Document]:
    """TXT/MD via LangChain TextLoader, tagged with user scope + provenance."""
    filename = os.path.basename(file_path)
    raw = TextLoader(file_path).load()
    docs = [
        Document(page_content=d.page_content, metadata=_tag(d.metadata, user_id, "text", filename))
        for d in raw
    ]
    logger.info("Loaded %s text section(s) from %s (user_id=%s)", len(docs), filename, user_id)
    return docs


def load_image(file_path: str, user_id: str) -> list[Document]:
    """Image file -> one Document whose content is the vision transcription."""
    if vision_llm is None:
        logger.info("Image upload %s skipped (no vision model configured)", file_path)
        return []
    filename = os.path.basename(file_path)
    with open(file_path, "rb") as buf:
        text = extract_text_from_image(buf.read())
    if not text:
        return []
    logger.info("Loaded image %s via vision (user_id=%s)", filename, user_id)
    return [Document(page_content=text, metadata=_tag({"page": 1}, user_id, "image", filename))]


LOADERS: dict[str, Callable[[str, str], list[Document]]] = {
    "pdf": load_pdf,
    "txt": load_text,
    "md": load_text,
    "png": load_image,
    "jpg": load_image,
    "jpeg": load_image,
}


def supported_extensions() -> set[str]:
    return set(LOADERS)


def load_document(file_path: str, user_id: str) -> list[Document]:
    """Dispatch to the right loader by file extension. Raises ValueError on
    an unsupported type (the API layer converts that into HTTP 400)."""
    ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
    loader = LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file extension '.{ext}'. Supported: {sorted(LOADERS)}.")
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)
    return loader(file_path, user_id)
