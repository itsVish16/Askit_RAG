"""Extract text per page from PDF files using PyMuPDF."""

from pathlib import Path

import pymupdf


def parse_pdf(file_path: str | Path) -> list[dict]:
    path = Path(file_path)
    pages: list[dict] = []
    with pymupdf.open(path) as document:
        for page in document:
            pages.append({
                "doc_name": path.stem,
                "page_number": page.number,
                "text": page.get_text(),
            })
    return pages


if __name__ == "__main__":
    sample = Path(__file__).resolve().parents[2] / "data/raw/pdf/3M_2018_10K.pdf"
    parsed = parse_pdf(sample)
    print(f"Total pages: {len(parsed)}")
    print(parsed[0])
