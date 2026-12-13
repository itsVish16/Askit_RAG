# Backend tests

From `backend/`:

```sh
uv run --frozen pytest -q
```

The suite uses local fixtures and stubs for provider calls, so it runs without
API credentials. Worker tests exercise job completion, retries, permanent
failures, and size limits.

## PDF layout baseline

```sh
uv run --frozen pytest -q -rxX tests/test_pdf_layout.py
```

The fixtures generate small PDFs and run the worker's extraction step and
chunker. They check plain text, ruled table rows, and the PDF page limit. The
scan test stubs vision and checks that OCR text reaches a page-linked chunk.

Two-column reading order and figures on text-rich pages are known
gaps. When a fix passes one of these cases, remove its strict `xfail` marker
and keep it as a regression test. The cases measure ingestion behavior.
