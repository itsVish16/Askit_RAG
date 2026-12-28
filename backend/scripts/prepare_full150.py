"""Download all 84 FinanceBench open-source PDFs and build verified full-150 manifest."""

import hashlib
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

import pymupdf

BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND_DIR / "data" / "raw"
PDF_DIR = RAW_DIR / "pdf"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

QUESTIONS_PATH = RAW_DIR / "financebench_open_source.jsonl"
DOC_INFO_PATH = RAW_DIR / "financebench_document_information.jsonl"
PREV_SUBSET_PATH = PROCESSED_DIR / "financebench_subset.jsonl"

FULL_QUESTIONS_PATH = PROCESSED_DIR / "financebench_full150.jsonl"
FULL_MANIFEST_PATH = PROCESSED_DIR / "full150_manifest.json"

BASE_PDF_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def download_all_pdfs(doc_names: list[str], retries: int = 3) -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    for idx, doc_name in enumerate(doc_names, start=1):
        dest = PDF_DIR / f"{doc_name}.pdf"
        if dest.exists() and dest.stat().st_size > 1000:
            skipped += 1
            continue
        url = f"{BASE_PDF_URL}/{doc_name}.pdf"
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                tmp = dest.with_suffix(".pdf.part")
                urllib.request.urlretrieve(url, tmp)
                # Verify valid PDF magic header before finalizing.
                with tmp.open("rb") as f:
                    if not f.read(4).startswith(b"%PDF"):
                        raise ValueError(f"Downloaded file is not a valid PDF: {url}")
                tmp.replace(dest)
                downloaded += 1
                size_mb = dest.stat().st_size / 1024 / 1024
                print(f"[{idx:>2}/{len(doc_names)}] downloaded {dest.name} ({size_mb:.2f} MB)")
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * attempt)
        if last_err is not None:
            raise RuntimeError(f"Failed to download {url}: {last_err}") from last_err
    print(f"PDF sync complete: {downloaded} downloaded, {skipped} already present (total {len(doc_names)}).")


def build_full150() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = [json.loads(line) for line in QUESTIONS_PATH.read_text().splitlines() if line.strip()]
    doc_info = {
        row["doc_name"]: row
        for line in DOC_INFO_PATH.read_text().splitlines()
        if line.strip() and (row := json.loads(line))
    }

    tuned_ids: set[str] = set()
    if PREV_SUBSET_PATH.exists():
        for line in PREV_SUBSET_PATH.read_text().splitlines():
            if line.strip():
                tuned_ids.add(json.loads(line)["financebench_id"])

    doc_names = sorted({r["doc_name"] for r in all_rows})
    download_all_pdfs(doc_names)

    # Tag each row with split ("tuned" = original 60, "unseen" = 90 remaining) for honest reporting.
    tagged_rows = []
    for row in all_rows:
        item = dict(row)
        item["split"] = "tuned" if row["financebench_id"] in tuned_ids else "unseen"
        tagged_rows.append(item)

    doc_records = []
    page_texts_cache: dict[str, list[str]] = {}
    low_text_pages = 0
    low_text_with_image = 0
    pages_with_any_image = 0

    for doc_name in doc_names:
        pdf_path = PDF_DIR / f"{doc_name}.pdf"
        with pymupdf.open(pdf_path) as pdf:
            texts = []
            empty_pages = 0
            for page in pdf:
                t = norm(page.get_text())
                texts.append(t)
                has_img = bool(page.get_images(full=True))
                if has_img:
                    pages_with_any_image += 1
                if len(t) < 30:
                    empty_pages += 1
                    if has_img:
                        low_text_with_image += 1
            page_count = len(pdf)
        page_texts_cache[doc_name] = texts
        low_text_pages += empty_pages

        meta = doc_info.get(doc_name, {})
        q_rows = [r for r in tagged_rows if r["doc_name"] == doc_name]
        doc_records.append({
            "doc_name": doc_name,
            "filename": pdf_path.name,
            "company": meta.get("company") or q_rows[0].get("company"),
            "doc_type": meta.get("doc_type"),
            "doc_period": meta.get("doc_period"),
            "gics_sector": meta.get("gics_sector"),
            "page_count": page_count,
            "low_text_pages": empty_pages,
            "size_bytes": pdf_path.stat().st_size,
            "sha256": sha256_file(pdf_path),
            "question_count": len(q_rows),
        })

    # Verify every evidence entry points to a valid 0-indexed page and matches text.
    evidence_total = 0
    evidence_matched = 0
    evidence_mismatches = []

    for row in tagged_rows:
        for ev in row.get("evidence", []):
            evidence_total += 1
            ev_doc = ev.get("doc_name") or row["doc_name"]
            texts = page_texts_cache.get(ev_doc)
            p = int(ev["evidence_page_num"])
            if texts is None or not (0 <= p < len(texts)):
                evidence_mismatches.append((row["financebench_id"], ev_doc, p, "out_of_bounds"))
                continue
            ev_norm = norm(ev.get("evidence_text", ""))
            probe = ev_norm[len(ev_norm) // 2 : len(ev_norm) // 2 + 50]
            if probe and probe in texts[p]:
                evidence_matched += 1
            else:
                ev_tokens = set(ev_norm.split())
                page_tokens = set(texts[p].split())
                overlap = len(ev_tokens & page_tokens) / max(len(ev_tokens), 1)
                if overlap >= 0.7:
                    evidence_matched += 1
                else:
                    evidence_mismatches.append(
                        (row["financebench_id"], ev_doc, p, f"overlap={overlap:.2f}")
                    )

    with FULL_QUESTIONS_PATH.open("w") as f:
        for row in tagged_rows:
            f.write(json.dumps(row) + "\n")

    manifest = {
        "dataset": "financebench_open_source_full150",
        "source_repo": "https://github.com/patronus-ai/financebench",
        "page_indexing": "0-indexed (matches PyMuPDF page.number)",
        "total_docs": len(doc_records),
        "total_companies": len({d["company"] for d in doc_records if d.get("company")}),
        "total_pages": sum(d["page_count"] for d in doc_records),
        "total_low_text_pages": low_text_pages,
        "total_low_text_with_image": low_text_with_image,
        "total_pages_with_any_image": pages_with_any_image,
        "total_size_mb": round(sum(d["size_bytes"] for d in doc_records) / 1024 / 1024, 2),
        "total_questions": len(tagged_rows),
        "splits": dict(Counter(r["split"] for r in tagged_rows)),
        "question_types": dict(Counter(r["question_type"] for r in tagged_rows)),
        "evidence_checked": evidence_total,
        "evidence_matched": evidence_matched,
        "evidence_mismatches": evidence_mismatches,
        "documents": doc_records,
    }

    FULL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(f"\nSaved questions: {FULL_QUESTIONS_PATH} ({len(tagged_rows)} questions)")
    print(f"Saved manifest:  {FULL_MANIFEST_PATH}")
    print(
        f"Docs: {manifest['total_docs']} | Companies: {manifest['total_companies']} | "
        f"Pages: {manifest['total_pages']} | Size: {manifest['total_size_mb']} MB"
    )
    print(
        f"Low-text (<30 chars): {low_text_pages} | "
        f"Low-text WITH image: {low_text_with_image} | "
        f"Pages with any image: {pages_with_any_image}"
    )
    print(f"Splits: {manifest['splits']}")
    print(f"Question types: {manifest['question_types']}")
    print(f"Evidence check: {evidence_matched}/{evidence_total} matched")
    if evidence_mismatches:
        print("Mismatches:", evidence_mismatches[:20])


if __name__ == "__main__":
    build_full150()