#!/usr/bin/env python3
"""Generate configs/ionet.json from the io.net API."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selune import (  # noqa: E402
    ModelsDev,
    cost,
    fetch_json,
    model,
    reasoning_options,
    round_cost,
    run,
    sort_models,
)

API_ENDPOINT = "https://api.intelligence.io.solutions/api/v1"
MODELS_URL = f"{API_ENDPOINT}/models"

SKIPPED_SUBSTRINGS = ("deepseek-r1", "llama-3.2", "mistral-nemo")
REASONING_SUBSTRINGS = (
    "-thinking",
    "kimi-k2.5",
    "kimi-k2.6",
    "deepseek",
    "glm",
    "gpt-oss",
    "llama",
    "gemma-4",
)


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def _default_max_tokens(max_tokens: int, context_window: int) -> int:
    if max_tokens <= 0 or max_tokens >= context_window:
        return context_window // 10
    return max_tokens


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("io-net")
    models = []
    seen: set[str] = set()
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)

        lower_id = model_id.lower()
        if any(pattern in lower_id for pattern in SKIPPED_SUBSTRINGS):
            continue

        is_reasoning = any(
            pattern in lower_id for pattern in REASONING_SUBSTRINGS
        )
        levels = ["low", "medium", "high"] if "gpt-oss" in lower_id else []
        options = None
        if is_reasoning:
            options = reasoning_options(toggle=True, efforts=levels)
            if not levels:
                options = [{"type": "toggle"}]

        context = int(raw.get("context_window") or 0)
        if model_id == "google/gemma-4-26b-a4b-it":
            context = 256000
        max_tokens = int(raw.get("max_tokens") or 0)
        modalities = raw.get("input_modalities") or []

        entry = model(
            model_id,
            raw.get("name") or model_id,
            reasoning=is_reasoning,
            options=options,
            attachment=bool(raw.get("supports_images_input"))
            or "image" in modalities,
            context=context,
            output=_default_max_tokens(max_tokens, context),
            model_cost=cost(
                input=round_cost(
                    float(raw.get("input_token_price") or 0) * 1_000_000
                ),
                output=round_cost(
                    float(raw.get("output_token_price") or 0) * 1_000_000
                ),
                cache_read=round_cost(
                    float(raw.get("cache_read_token_price") or 0) * 1_000_000
                ),
                cache_write=round_cost(
                    float(raw.get("cache_write_token_price") or 0) * 1_000_000
                ),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "io.net",
        "id": "ionet",
        "api_key": "$IONET_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://io.net/docs/guides/intelligence/io-intelligence",
        "default_large_model_id": "moonshotai/Kimi-K2-Thinking",
        "default_small_model_id": "openai/gpt-oss-20b",
        "models": sort_models(models),
    }


def main() -> int:
    return run("ionet", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
