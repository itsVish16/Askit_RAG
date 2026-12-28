"""Optional Langfuse tracing helpers (no-op when disabled or unavailable)."""

from functools import wraps
from typing import Callable

from src.config import LANGFUSE_ENABLED


def _load_langfuse():
    try:
        from langfuse.decorators import langfuse_context, observe

        return langfuse_context, observe
    except Exception:
        return None, None


def trace_step(name: str, as_type: str | None = None) -> Callable:
    def decorator(fn: Callable) -> Callable:
        if not LANGFUSE_ENABLED:
            return fn
        _, observe = _load_langfuse()
        if observe is None:
            return fn
        wrapped = observe(name=name, as_type=as_type)(fn) if as_type else observe(name=name)(fn)

        @wraps(fn)
        def runner(*args, **kwargs):
            return wrapped(*args, **kwargs)

        return runner

    return decorator


def record_generation_usage(model: str, usage: dict[str, int] | None) -> None:
    if not LANGFUSE_ENABLED:
        return
    langfuse_context, _ = _load_langfuse()
    if langfuse_context is None:
        return
    try:
        kwargs: dict = {"model": model}
        if usage:
            kwargs["usage"] = {
                "input": usage.get("prompt_tokens", 0),
                "output": usage.get("completion_tokens", 0),
                "total": usage.get("total_tokens", 0),
            }
        langfuse_context.update_current_observation(**kwargs)
    except Exception:
        pass


def flush_traces() -> None:
    if not LANGFUSE_ENABLED:
        return
    langfuse_context, _ = _load_langfuse()
    if langfuse_context is None:
        return
    try:
        langfuse_context.flush()
    except Exception:
        pass
