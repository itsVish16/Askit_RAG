"""Dense embedders: Nebius Token Factory API (Qwen3-Embedding-8B, default) + local BGE-M3."""

import time
from functools import lru_cache

from openai import OpenAI
from src.config import (
    DISABLE_LOCAL_MODELS,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_PROVIDER,
    NEBIUS_API_KEY,
    NEBIUS_EMBED_BASE_URL,
)


def detect_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class NebiusAPIEmbedder:
    """OpenAI-compatible dense embedder backed by Nebius Token Factory (eu-north1)."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        base_url: str = NEBIUS_EMBED_BASE_URL,
        api_key: str = NEBIUS_API_KEY,
        max_retries: int = 5,
        timeout: float = 120.0,
    ):
        if not api_key:
            raise RuntimeError(
                "NEBIUS_API_KEY is required for NebiusAPIEmbedder. Add it to backend/.env."
            )
        self.model_name = model_name
        self.base_url = base_url
        self.max_retries = max_retries
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.total_prompt_tokens = 0

    def _embed_batch(self, batch: list[str]) -> tuple[list[list[float]], int]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.embeddings.create(
                    model=self.model_name,
                    input=batch,
                )
                ordered = sorted(resp.data, key=lambda d: d.index)
                vectors = [item.embedding for item in ordered]
                used = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                return vectors, used
            except Exception as exc:
                last_exc = exc
                status = getattr(exc, "status_code", None)
                if status in (400, 401, 403, 404):
                    raise
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(min(2.0 ** attempt, 16.0))
        assert last_exc is not None
        raise last_exc

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        max_length: int = 8192,  # noqa: ARG002 - kept for interface parity with local embedder
        show_progress: bool = False,
    ) -> list[list[float]]:
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            vecs, used = self._embed_batch(batch)
            self.total_prompt_tokens += used
            all_vectors.extend(vecs)
            if show_progress and (
                (start // batch_size) % 10 == 0 or start + batch_size >= total
            ):
                done = min(start + batch_size, total)
                print(f"  embedded {done}/{total} (tokens={self.total_prompt_tokens:,})")

        return all_vectors

    def embed_query(self, query: str, max_length: int = 8192) -> list[float]:
        return self.embed_texts([query], batch_size=1, max_length=max_length)[0]


class BGEM3Embedder:
    """Computes L2-normalized CLS dense embeddings (1024-d) for local BAAI/bge-m3."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device or detect_device()
        self.dtype = torch.float16 if self.device in {"mps", "cuda"} else torch.float32

        print(f"Loading {model_name} on device={self.device} dtype={self.dtype} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, dtype=self.dtype)
        self.model.to(self.device)
        self.model.eval()

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 16,
        max_length: int = 512,
        show_progress: bool = False,
    ) -> list[list[float]]:
        import torch
        import torch.nn.functional as F

        if not texts:
            return []

        all_vectors: list[list[float]] = [[] for _ in range(len(texts))]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        total = len(order)

        with torch.inference_mode():
            for start in range(0, total, batch_size):
                batch_indices = order[start : start + batch_size]
                batch = [texts[i] for i in batch_indices]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self.model(**encoded)
                cls_embeddings = outputs.last_hidden_state[:, 0]
                normalized = F.normalize(cls_embeddings.float(), p=2, dim=-1)
                for idx, vec in zip(batch_indices, normalized.cpu().tolist(), strict=True):
                    all_vectors[idx] = vec

                if show_progress and (
                    (start // batch_size) % 10 == 0 or start + batch_size >= total
                ):
                    done = min(start + batch_size, total)
                    print(f"  embedded {done}/{total}")

        return all_vectors

    def embed_query(self, query: str, max_length: int = 512) -> list[float]:
        return self.embed_texts([query], batch_size=1, max_length=max_length)[0]


@lru_cache(maxsize=2)
def get_embedder(
    model_name: str = EMBEDDING_MODEL_NAME,
    provider: str = EMBEDDING_PROVIDER,
):
    prov = (provider or EMBEDDING_PROVIDER).strip().lower()
    if prov in {"nebius", "api", "cloud"}:
        return NebiusAPIEmbedder(model_name=model_name)
    if DISABLE_LOCAL_MODELS:
        raise RuntimeError(
            "Local embedding models are disabled on this server (DISABLE_LOCAL_MODELS=true). "
            "Use EMBEDDING_PROVIDER=nebius."
        )
    return BGEM3Embedder(model_name=model_name)


def clear_embedder_cache() -> None:
    """Release cached embedder instances (and MPS/CUDA memory if torch was loaded)."""
    import gc
    import sys

    get_embedder.cache_clear()
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
