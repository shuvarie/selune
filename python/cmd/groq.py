#!/usr/bin/env python3
"""Generate configs/groq.json from the Groq API."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selune import (  # noqa: E402
    ModelsDev,
    cost,
    env_guard,
    fetch_json,
    model,
    reasoning_options,
    require_env,
    round_cost,
    run,
    sort_models,
)

API_ENDPOINT = "https://api.groq.com/openai/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    api_key = require_env("GROQ_API_KEY")
    return fetch_json(MODELS_URL, api_key=api_key)


def _price(value: Any) -> float:
    try:
        return round_cost(float(value) * 1_000_000)
    except (TypeError, ValueError):
        return 0.0


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("groq")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id:
            continue
        input_modalities = raw.get("input_modalities") or []
        output_modalities = raw.get("output_modalities") or []
        pricing = raw.get("pricing")
        if pricing is None:
            continue
        if "text" not in input_modalities or "text" not in output_modalities:
            continue

        can_reason = "reasoning" in (raw.get("supported_features") or [])
        entry = model(
            model_id,
            raw.get("name") or model_id,
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=["low", "medium", "high"]
            )
            if can_reason
            else None,
            attachment="image" in input_modalities,
            context=raw.get("context_window", 0),
            output=raw.get("max_completion_tokens", 0),
            model_cost=cost(
                input=_price(pricing.get("prompt")),
                output=_price(pricing.get("completion")),
                cache_read=_price(pricing.get("input_cache_read")),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Groq",
        "id": "groq",
        "api_key": "$GROQ_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "dialect": "groq",
        "doc": "https://console.groq.com/docs/models",
        "default_large_model_id": "openai/gpt-oss-120b",
        "default_small_model_id": "llama-3.1-8b-instant",
        "models": sort_models(models),
    }


def main() -> int:
    return run(
        "groq",
        fetch_models,
        build,
        skip_reason=env_guard("GROQ_API_KEY"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
