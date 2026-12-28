"""Token-based sliding-window PDF page chunker (uses lightweight `tokenizers`, no torch)."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str = "BAAI/bge-m3"):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(repo_id=model_name, filename="tokenizer.json")
    return Tokenizer.from_file(path)


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 512,
    overlap: int = 64,
    model_name: str = "BAAI/bge-m3",
) -> list[dict]:
    if not (0 <= overlap < chunk_size):
        raise ValueError(
            f"Invalid chunk_size={chunk_size} or overlap={overlap}: require 0 <= overlap < chunk_size"
        )

    tokenizer = get_tokenizer(model_name)
    chunks = []
    step = chunk_size - overlap

    for page in pages:
        if not page["text"].strip():
            continue

        encoded = tokenizer.encode(page["text"], add_special_tokens=False)
        token_ids = encoded.ids

        for start in range(0, len(token_ids), step):
            end = min(start + chunk_size, len(token_ids))
            chunk_text = tokenizer.decode(token_ids[start:end], skip_special_tokens=True)

            chunks.append({
                "chunk_id": f"{page['doc_name']}_{page['page_number']}_{start}",
                "doc_name": page["doc_name"],
                "page_number": page["page_number"],
                "text": chunk_text,
                "token_count": end - start,
            })

            if end == len(token_ids):
                break

    return chunks


if __name__ == "__main__":
    from src.ingestion.parser import parse_pdf

    pdf_path = Path(__file__).resolve().parents[2] / "data/raw/pdf/3M_2018_10K.pdf"
    pages = parse_pdf(pdf_path)
    chunks = chunk_pages(pages)
    print(f"Total pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")
    print(chunks[0])
