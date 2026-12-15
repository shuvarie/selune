#!/usr/bin/env python3
"""Generate configs/chutes.json from the Chutes API."""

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

API_ENDPOINT = "https://llm.chutes.ai/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("chutes")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id:
            continue
        features = raw.get("supported_features") or []
        input_modalities = raw.get("input_modalities") or []
        output_modalities = raw.get("output_modalities") or []
        if "tools" not in features:
            continue
        if "text" not in input_modalities or "text" not in output_modalities:
            continue

        can_reason = "reasoning" in features
        name = model_id.split("/", 1)[1] if "/" in model_id else model_id
        pricing = raw.get("pricing") or {}
        entry = model(
            model_id,
            name,
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=["low", "medium", "high"]
            )
            if can_reason
            else None,
            attachment="image" in input_modalities,
            context=raw.get("context_length", 0),
            output=raw.get("max_output_length", 0),
            model_cost=cost(
                input=round_cost(pricing.get("prompt", 0)),
                output=round_cost(pricing.get("completion", 0)),
                cache_read=round_cost(pricing.get("input_cache_read", 0)),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Chutes",
        "id": "chutes",
        "api_key": "$CHUTES_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://llm.chutes.ai/v1/models",
        "default_large_model_id": "moonshotai/Kimi-K2.6-TEE",
        "default_small_model_id": "google/gemma-4-31B-turbo-TEE",
        "models": sort_models(models),
    }


def main() -> int:
    return run("chutes", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
