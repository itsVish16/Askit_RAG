"""Stage-2 rerankers: Fireworks Qwen3-Reranker-8B API (default), local cross-encoder, and LLM options."""

import json
import re
import threading
from functools import lru_cache

import httpx
from src.config import (
    DISABLE_LOCAL_MODELS,
    FIREWORKS_API_KEY,
    FIREWORKS_RERANK_MODEL,
    FIREWORKS_RERANK_URL,
    LOCAL_RERANKER_MODEL,
)
from src.generation.llm import call_judge
from src.ingestion.embedder import detect_device


class LocalCrossEncoderReranker:
    """Pure torch+transformers cross-encoder reranker (loaded lazily on first local call)."""

    def __init__(self, model_name: str = LOCAL_RERANKER_MODEL, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device or detect_device()
        self.dtype = torch.float16 if self.device in {"mps", "cuda"} else torch.float32
        self._lock = threading.Lock()

        print(f"Loading local reranker {model_name} on device={self.device} dtype={self.dtype} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=self.dtype
        )
        self.model.to(self.device)
        self.model.eval()

    def rerank(
        self,
        question: str,
        candidates: list[dict],
        batch_size: int = 8,
        max_length: int = 512,
    ) -> list[dict]:
        import torch

        if not candidates:
            return []

        scores: list[float] = [0.0] * len(candidates)
        # Sort by text length to minimize wasted padding in cross-encoder batches.
        order_len = sorted(range(len(candidates)), key=lambda i: len(candidates[i].get("text", "")))

        with torch.inference_mode(), self._lock:
            for start in range(0, len(order_len), batch_size):
                batch_idx = order_len[start : start + batch_size]
                pairs_q = [question] * len(batch_idx)
                pairs_d = [candidates[i].get("text", "") for i in batch_idx]
                encoded = self.tokenizer(
                    pairs_q,
                    pairs_d,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits.squeeze(-1)
                batch_scores = (
                    [float(logits.item())]
                    if logits.ndim == 0
                    else [float(x) for x in logits.float().cpu().tolist()]
                )
                for idx, sc in zip(batch_idx, batch_scores, strict=True):
                    scores[idx] = sc

        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        reranked: list[dict] = []
        for new_rank, idx in enumerate(order, start=1):
            item = dict(candidates[idx])
            item["biencoder_rank"] = idx + 1
            item["rerank_score"] = round(scores[idx], 4)
            item["score"] = float(scores[idx])
            item["rank"] = new_rank
            reranked.append(item)
        return reranked


@lru_cache(maxsize=2)
def get_local_reranker(model_name: str = LOCAL_RERANKER_MODEL) -> LocalCrossEncoderReranker:
    if DISABLE_LOCAL_MODELS:
        raise RuntimeError(
            "Local reranker models are disabled on this server (DISABLE_LOCAL_MODELS=true). "
            "Use RERANKER_MODE=fireworks."
        )
    return LocalCrossEncoderReranker(model_name=model_name)


def parse_fireworks_rerank_response(data: dict, candidates: list[dict]) -> list[dict]:
    """Parse Fireworks /inference/v1/rerank JSON response into ranked candidate dicts."""
    items = data.get("data") if isinstance(data.get("data"), list) else data.get("results", [])
    reranked: list[dict] = []
    used: set[int] = set()
    for entry in items:
        idx = int(entry["index"])
        if not (0 <= idx < len(candidates)) or idx in used:
            continue
        used.add(idx)
        score = float(entry.get("relevance_score", entry.get("score", 0.0)))
        item = dict(candidates[idx])
        item["biencoder_rank"] = idx + 1
        item["rerank_score"] = round(score, 4)
        item["score"] = score
        reranked.append(item)
    # Keep any omitted tail candidates in original order (never silently drop evidence).
    for idx, c in enumerate(candidates):
        if idx not in used:
            item = dict(c)
            item["biencoder_rank"] = idx + 1
            reranked.append(item)
    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
    return reranked


def rerank_fireworks(
    question: str,
    candidates: list[dict],
    top_n: int | None = None,
    model: str = FIREWORKS_RERANK_MODEL,
    api_key: str = FIREWORKS_API_KEY,
    url: str = FIREWORKS_RERANK_URL,
    timeout: float = 30.0,
) -> list[dict]:
    """Rerank candidates using Fireworks AI hosted Qwen3-Reranker-8B API."""
    if not candidates or len(candidates) <= 1:
        return candidates
    if not api_key:
        raise RuntimeError(
            "FIREWORKS_API_KEY is missing. Add it to backend/.env or switch rerank_mode."
        )

    payload = {
        "model": model,
        "query": question,
        "documents": [c.get("text", "") for c in candidates],
        "top_n": min(top_n, len(candidates)) if top_n else len(candidates),
        "return_documents": False,
    }
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Fireworks rerank failed ({resp.status_code}): {resp.text[:300]}"
            )
        return parse_fireworks_rerank_response(resp.json(), candidates)


def rerank_local(
    question: str,
    candidates: list[dict],
    model_name: str = LOCAL_RERANKER_MODEL,
    batch_size: int = 8,
    max_length: int = 512,
) -> list[dict]:
    return get_local_reranker(model_name).rerank(
        question, candidates, batch_size=batch_size, max_length=max_length
    )


def split_windows(
    text: str,
    win_chars: int = 1400,
    overlap_chars: int = 250,
    max_windows: int = 4,
) -> list[str]:
    """Split a long chunk into overlapping newline/space-aware sub-windows.

    Prevents cross-encoder truncation (e.g. past 512 tokens) from hiding tables
    near the bottom of a 1024-token chunk.
    """
    clean = (text or "").strip()
    if len(clean) <= win_chars:
        return [clean] if clean else [""]

    windows: list[str] = []
    start = 0
    n = len(clean)
    while start < n and len(windows) < max_windows:
        end = min(n, start + win_chars)
        if end < n:
            snap = clean.rfind("\n", start + int(win_chars * 0.7), end)
            if snap == -1:
                snap = clean.rfind(" ", start + int(win_chars * 0.8), end)
            if snap > start:
                end = snap
        win = clean[start:end].strip()
        if win:
            windows.append(win)
        if end >= n:
            break
        start = max(start + 1, end - overlap_chars)

    # Ensure tail content is always scored when capped by max_windows.
    if start < n and len(windows) == max_windows and n > win_chars:
        tail = clean[-win_chars:].strip()
        if tail and tail != windows[-1]:
            windows[-1] = tail
    return windows


def blend_stage1_and_rerank(
    stage1_candidates: list[dict],
    reranked_candidates: list[dict],
    stage1_weight: float = 1.0,
    rerank_weight: float = 0.7,
    rrf_k: int = 20,
) -> list[dict]:
    """Fuse Stage-1 and Stage-2 ranks with RRF so strong lexical hits aren't overwritten."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for rank, item in enumerate(stage1_candidates, start=1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + stage1_weight / (rrf_k + rank)
        items.setdefault(cid, dict(item))
    for rank, item in enumerate(reranked_candidates, start=1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + rerank_weight / (rrf_k + rank)
        items[cid] = {**items.get(cid, {}), **item}

    ordered = sorted(scores.keys(), key=lambda c: scores[c], reverse=True)
    fused: list[dict] = []
    for rank, cid in enumerate(ordered, start=1):
        entry = dict(items[cid])
        entry["score"] = float(scores[cid])
        entry["rank"] = rank
        fused.append(entry)
    return fused


def rerank_local_s2b(
    question: str,
    candidates: list[dict],
    model_name: str = LOCAL_RERANKER_MODEL,
    batch_size: int = 8,
    max_length: int = 416,
    win_chars: int = 1400,
    overlap_chars: int = 250,
    max_windows: int = 4,
    stage1_weight: float = 1.0,
    rerank_weight: float = 0.7,
    blend_rrf_k: int = 20,
) -> list[dict]:
    """Small-to-big local cross-encoder reranking (max-pooled windows) + Stage-1 RRF blend."""
    import torch

    if not candidates:
        return []
    reranker = get_local_reranker(model_name)

    all_windows: list[str] = []
    ranges: list[tuple[int, int]] = []
    for c in candidates:
        wins = split_windows(
            c.get("text", ""),
            win_chars=win_chars,
            overlap_chars=overlap_chars,
            max_windows=max_windows,
        )
        s = len(all_windows)
        all_windows.extend(wins)
        ranges.append((s, len(all_windows)))

    win_scores: list[float] = [0.0] * len(all_windows)
    order_len = sorted(range(len(all_windows)), key=lambda i: len(all_windows[i]))
    with torch.inference_mode(), reranker._lock:
        for start in range(0, len(order_len), batch_size):
            batch_idx = order_len[start : start + batch_size]
            encoded = reranker.tokenizer(
                [question] * len(batch_idx),
                [all_windows[i] for i in batch_idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(reranker.device)
            logits = reranker.model(**encoded).logits.squeeze(-1)
            batch_scores = (
                [float(logits.item())]
                if logits.ndim == 0
                else [float(x) for x in logits.float().cpu().tolist()]
            )
            for idx, sc in zip(batch_idx, batch_scores, strict=True):
                win_scores[idx] = sc

    parent_scored: list[dict] = []
    for orig_rank, (c, (s, e)) in enumerate(zip(candidates, ranges, strict=True), start=1):
        best_sc = max(win_scores[s:e]) if e > s else -1e9
        item = dict(c)
        item["biencoder_rank"] = orig_rank
        item["rerank_score"] = round(float(best_sc), 4)
        item["score"] = float(best_sc)
        parent_scored.append(item)

    parent_scored.sort(key=lambda x: x["score"], reverse=True)
    return blend_stage1_and_rerank(
        candidates,
        parent_scored,
        stage1_weight=stage1_weight,
        rerank_weight=rerank_weight,
        rrf_k=blend_rrf_k,
    )


def _truncate_snippet(text: str, max_chars: int = 900) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    # Keep head (table title/headers/years) + tail (totals/summary rows).
    head_len = int(max_chars * 0.7)
    tail_len = max_chars - head_len - 5
    return f"{collapsed[:head_len]} ... {collapsed[-tail_len:]}"


def _parse_ranked_indices(raw: str, n_candidates: int) -> list[int]:
    """Extract a valid, deduplicated list of 0-based candidate indices from LLM output."""
    match = re.search(r"\[[\s\d,]+\]", raw)
    indices: list[int] = []
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                indices = [int(x) for x in parsed if isinstance(x, (int, float))]
        except (ValueError, TypeError):
            indices = []

    if not indices:
        indices = [int(x) for x in re.findall(r"\b\d+\b", raw)]

    seen: set[int] = set()
    clean: list[int] = []
    for idx in indices:
        if 0 <= idx < n_candidates and idx not in seen:
            seen.add(idx)
            clean.append(idx)
    return clean


def rerank_listwise(
    question: str,
    candidates: list[dict],
    top_n: int = 10,
    snippet_chars: int = 900,
    provider: str | None = None,
) -> list[dict]:
    """Rerank candidates in a single LLM call (listwise). Falls back gracefully on parse error."""
    if not candidates:
        return []
    if len(candidates) <= 1:
        return candidates

    formatted = []
    for i, c in enumerate(candidates):
        snippet = _truncate_snippet(c.get("text", ""), max_chars=snippet_chars)
        formatted.append(
            f"[{i}] doc={c['doc_name']} page={c['page_number']} | {snippet}"
        )

    prompt = (
        "You are a financial document retrieval reranker.\n"
        "Given a question and numbered candidate passages from SEC filings, "
        f"select and rank the {min(top_n, len(candidates))} passages most likely to contain "
        "the exact table, financial statement, or text needed to answer the question.\n\n"
        f"Question: {question}\n\n"
        "Candidates:\n"
        + "\n".join(formatted)
        + "\n\n"
        f"Return ONLY a JSON array of up to {min(top_n, len(candidates))} integer candidate indices "
        "ordered from most relevant to least relevant (example: [12, 3, 7, 0, 21]). "
        "No prose, no markdown."
    )

    raw = call_judge(prompt, provider=provider)
    ranked_indices = _parse_ranked_indices(raw, len(candidates))

    reranked: list[dict] = []
    used: set[int] = set()
    for idx in ranked_indices:
        item = dict(candidates[idx])
        item["biencoder_rank"] = idx + 1
        reranked.append(item)
        used.add(idx)

    # Pad any remaining slots with original bi-encoder ordering (never drop candidates).
    for idx, c in enumerate(candidates):
        if idx not in used:
            item = dict(c)
            item["biencoder_rank"] = idx + 1
            reranked.append(item)

    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
    return reranked


def rerank_funnel(
    question: str,
    candidates: list[dict],
    mid_k: int = 15,
    top_n: int = 10,
    pass1_chars: int = 700,
    pass2_chars: int = 4500,
    provider: str | None = None,
) -> list[dict]:
    """Two-stage funnel LLM reranker (best quality for cloud release gates)."""
    if len(candidates) <= mid_k:
        return rerank_listwise(
            question, candidates, top_n=top_n, snippet_chars=pass2_chars, provider=provider
        )

    pass1 = rerank_listwise(
        question, candidates, top_n=mid_k, snippet_chars=pass1_chars, provider=provider
    )
    head = pass1[:mid_k]
    tail = pass1[mid_k:]

    orig_ranks = {c["chunk_id"]: c.get("biencoder_rank") for c in head}
    pass2 = rerank_listwise(
        question, head, top_n=min(top_n, len(head)), snippet_chars=pass2_chars, provider=provider
    )
    for item in pass2:
        item["biencoder_rank"] = orig_ranks.get(item["chunk_id"], item.get("biencoder_rank"))

    combined = pass2 + tail
    for rank, item in enumerate(combined, start=1):
        item["rank"] = rank
    return combined
