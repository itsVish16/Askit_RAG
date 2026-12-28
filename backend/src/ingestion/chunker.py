from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str = "BAAI/bge-m3"):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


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

        tokens = tokenizer.encode(page["text"], add_special_tokens=False)

        for start in range(0, len(tokens), step):
            end = min(start + chunk_size, len(tokens))

            chunk_text = tokenizer.decode(
                tokens[start:end],
                skip_special_tokens=True,
            )

            chunks.append({
                "chunk_id": f"{page['doc_name']}_{page['page_number']}_{start}",
                "doc_name": page["doc_name"],
                "page_number": page["page_number"],
                "text": chunk_text,
                "token_count": end - start,
            })

            if end == len(tokens):
                break

    return chunks


if __name__ == "__main__":
    from src.ingestion.parser import parse_pdf

    pdf_path = Path(__file__).resolve().parents[2] / "data/raw/pdf/3M_2018_10K.pdf"
    pages = parse_pdf(pdf_path)
    chunks = chunk_pages(pages)

    print("Total pages:", len(pages))
    print("Total chunks:", len(chunks))
    print(chunks[0])
