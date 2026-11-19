"""Shared validation for runtime measurements and provider token usage."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any


def huggingface_cache() -> Path:
    """Resolve the cache used for pinned model snapshots."""
    if "HF_HUB_CACHE" in os.environ:
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.environ.get("HF_HOME", cache_home / "huggingface")).expanduser() / "hub"


def completion_limit_field(model: str, *, local: bool) -> str:
    """GPT-6 Luna's Chat Completions API uses max_completion_tokens."""
    normalized = "".join(c for c in model.casefold() if c.isalnum())
    return "max_completion_tokens" if not local and "gpt6luna" in normalized else "max_tokens"


def validate_number(
    value: Any, name: str, *, minimum: float = 0, maximum: float | None = None
) -> None:
    if (
        type(value) not in {int, float}
        or not math.isfinite(value)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        bounds = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ValueError(f"{name} must be a finite number {bounds}")


def token_usage(raw: Any) -> dict[str, int]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Token usage must be an object")
    usage = {
        "input_tokens": raw.get("prompt_tokens", raw.get("input_tokens", 0)),
        "output_tokens": raw.get("completion_tokens", raw.get("output_tokens", 0)),
    }
    if any(type(value) is not int or value < 0 for value in usage.values()):
        raise ValueError("Token usage must contain non-negative integer counts")
    return usage
