"""Documented provider-specific options for stateless hosted chat requests."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit

OPENROUTER_URL = "https://openrouter.ai/api/v1"
GEMINI_FLASH_MODEL = "google/gemini-3.8-flash"
GEMINI_FLASH_PROVIDER = "google-ai-studio"
OPENROUTER_MODELS = {
    "deepseek/deepseek-v4.1-flash-1017": "deepinfra/fp8",
    "meta-llama/llama-3.3-70b-instruct": "DeepInfra",
    GEMINI_FLASH_MODEL: GEMINI_FLASH_PROVIDER,
}
LLAMA_PROVIDER_ROUTES = ["akashml/fp8", "parasail/fp8", "coreweave/fp16"]


def is_openrouter(base_url: str) -> bool:
    return urlsplit(base_url).hostname == "openrouter.ai"


def hosted_options(base_url: str, model: str) -> dict:
    if not is_openrouter(base_url):
        return {"reasoning_effort": "none"}
    provider = {"require_parameters": True, "allow_fallbacks": False}
    if model in OPENROUTER_MODELS:
        provider["only"] = [OPENROUTER_MODELS[model]]
    if model == "meta-llama/llama-3.3-70b-instruct":
        provider.update(
            only=list(LLAMA_PROVIDER_ROUTES),
            order=list(LLAMA_PROVIDER_ROUTES),
            allow_fallbacks=True,
            max_price={"prompt": 0.75, "completion": 0.75},
        )
    options = {"provider": provider}
    # Llama 3.3 is non-reasoning; unsupported reasoning parameters must be omitted
    # when require_parameters is true. Do not hide thinking via exclude=true.
    if model == GEMINI_FLASH_MODEL:
        options["reasoning"] = {"effort": "low"}
    elif model != "meta-llama/llama-3.3-70b-instruct":
        options["reasoning"] = {"enabled": False}
    return options


def validate_reasoning_off(response: dict, base_url: str) -> None:
    if not is_openrouter(base_url):
        return
    details = (response.get("usage") or {}).get("completion_tokens_details") or {}
    if (details.get("reasoning_tokens") or 0) > 0:
        raise ValueError("OpenRouter reported reasoning tokens despite reasoning-off settings")
    for choice in response.get("choices", []):
        message = choice.get("message") or {}
        if message.get("reasoning") or message.get("reasoning_details"):
            raise ValueError("OpenRouter returned reasoning content despite reasoning-off settings")


def load_api_keys(path: Path) -> None:
    """Load only API-key variables, without shell evaluation or overwriting env values."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in {"OPENAI_API_KEY", "OPENROUTER_API_KEY", "AUX_API_KEY"}:
            os.environ.setdefault(key, value.strip().strip("\"'"))
