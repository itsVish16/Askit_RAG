"""PDF fixtures for comparing extraction and chunking changes."""

import pymupdf
import pytest

from app.config import settings
from app.ingestion import loaders
from app.ingestion.indexing import chunk_documents
from app.ingestion.nodes import extract_pdf_node


@pytest.fixture
def parse_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(loaders, "vision_llm", None)

    def parse(draw_page):
        path = tmp_path / "guide.pdf"
        with pymupdf.open() as document:
            page = document.new_page(width=600, height=300)
            draw_page(page)
            document.save(path)
        extracted = extract_pdf_node({"file_path": str(path), "user_id": "pdf-test"})
        if "error_type" in extracted:
            pytest.fail(extracted["last_error"])
        return chunk_documents(extracted["pages"])

    return parse


def test_plain_text_keeps_page_provenance(parse_pdf):
    text = "Keep the original receipt for exchanges within thirty days."

    def draw(page):
        page.insert_text((45, 40), text)

    chunks = parse_pdf(draw)
    assert any(
        text in chunk.page_content
        and chunk.metadata["page"] == 1
        and chunk.metadata["filename"] == "guide.pdf"
        for chunk in chunks
    )


def test_scan_transcription_reaches_chunks(parse_pdf, monkeypatch):
    text = "The return policy allows thirty days."
    monkeypatch.setattr(loaders, "vision_llm", object())
    monkeypatch.setattr(loaders, "extract_text_from_image", lambda _png: text)

    def draw(page):
        with pymupdf.open() as original:
            source = original.new_page(width=600, height=300)
            source.insert_text((45, 40), text)
            page.insert_image(page.rect, stream=source.get_pixmap().tobytes("png"))
        assert not page.get_text().strip()

    chunks = parse_pdf(draw)
    assert any(text in chunk.page_content and chunk.metadata["page"] == 1 for chunk in chunks)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Text follows PDF stream order")
def test_two_columns_follow_reading_order(parse_pdf):
    def draw(page):
        page.insert_text((45, 40), "Configure the worker.")
        page.insert_text((330, 45), "Monitor the queue.")
        page.insert_text((45, 75), "Restart the service.")
        page.insert_text((330, 80), "Review failed jobs.")

    chunks = parse_pdf(draw)
    expected = [
        "Configure the worker.",
        "Restart the service.",
        "Monitor the queue.",
        "Review failed jobs.",
    ]
    lines = [line.strip() for chunk in chunks for line in chunk.page_content.splitlines()]
    assert [line for line in lines if line in expected] == expected


def _draw_price_table(page):
    page.insert_text((45, 30), "All plans include the same support options.")
    for x in (45, 205, 365, 525):
        page.draw_line((x, 70), (x, 190))
    for y in (70, 110, 150, 190):
        page.draw_line((45, y), (525, y))
    for x, values in (
        (60, ("Plan", "Starter", "Team")),
        (220, ("Seats", "5", "25")),
        (380, ("USD per month", "19", "79")),
    ):
        for row, value in enumerate(values):
            page.insert_text((x, 96 + row * 40), value)
    page.insert_text((45, 225), "Prices exclude tax.")


def test_table_row_keeps_plan_seats_and_price_together(parse_pdf, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PDF_PAGES", 1)

    chunks = parse_pdf(_draw_price_table)
    table_rows = [chunk for chunk in chunks if chunk.metadata.get("kind") == "table_row"]
    assert [row.page_content for row in table_rows] == [
        "Plan: Starter | Seats: 5 | USD per month: 19",
        "Plan: Team | Seats: 25 | USD per month: 79",
    ]
    assert all(row.metadata["page"] == 1 for row in table_rows)
    assert all(row.metadata["user_id"] == "pdf-test" for row in table_rows)
    assert table_rows[0].metadata["table_bbox"] == pytest.approx([45, 70, 525, 190])
    prose = "\n".join(chunk.page_content for chunk in chunks if chunk not in table_rows)
    assert "All plans include the same support options." in prose
    assert "Prices exclude tax." in prose
    assert "Starter" not in prose


def test_oversized_table_row_falls_back_to_page_text(parse_pdf, monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 40)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 10)

    chunks = parse_pdf(_draw_price_table)
    assert all(chunk.metadata.get("kind") != "table_row" for chunk in chunks)
    assert any("Starter" in chunk.page_content for chunk in chunks)
    assert all(len(chunk.page_content) <= 40 for chunk in chunks)


def test_page_limit_checks_physical_pages_before_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PDF_PAGES", 1)
    monkeypatch.setattr(loaders, "vision_llm", object())

    def unexpected_ocr(_png):
        pytest.fail("OCR ran before checking the page limit")

    monkeypatch.setattr(loaders, "extract_text_from_image", unexpected_ocr)
    path = tmp_path / "two-pages.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.new_page()
        document.save(path)

    result = extract_pdf_node({"file_path": str(path), "user_id": "pdf-test"})
    assert result["error_type"] == "permanent"
    assert "too many pages (2 > 1)" in result["last_error"]


@pytest.mark.parametrize("figure_type", ["raster", "vector"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Figure crops are not retained")
def test_figure_on_text_rich_page_keeps_a_crop(parse_pdf, figure_type):
    def draw_diagram(page, x, y):
        page.draw_rect(pymupdf.Rect(x, y, x + 60, y + 36))
        page.draw_rect(pymupdf.Rect(x + 102, y, x + 162, y + 36))
        page.draw_line((x + 60, y + 18), (x + 102, y + 18))
        page.draw_polyline([(x + 95, y + 12), (x + 102, y + 18), (x + 95, y + 24)])
        page.insert_text((x + 8, y + 22), "Verify")
        page.insert_text((x + 110, y + 22), "Publish")

    def draw(page):
        page.insert_text((45, 40), "The diagram below shows the required order for a release.")
        if figure_type == "vector":
            draw_diagram(page, 45, 100)
        else:
            with pymupdf.open() as original:
                draw_diagram(original.new_page(width=182, height=56), 10, 10)
                png = original[0].get_pixmap().tobytes("png")
            page.insert_image(pymupdf.Rect(45, 100, 227, 156), stream=png)

    chunks = parse_pdf(draw)
    assert any(
        chunk.metadata.get("kind") == "figure"
        and chunk.metadata.get("page") == 1
        and chunk.metadata.get("crop_ref")
        for chunk in chunks
    )
