#!/usr/bin/env python3
"""Generate configs/avian.json from the Avian API."""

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

API_ENDPOINT = "https://api.avian.io/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("avian")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id:
            continue
        can_reason = bool(raw.get("reasoning"))
        pricing = raw.get("pricing") or {}
        entry = model(
            model_id,
            raw.get("display_name") or model_id,
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=["low", "medium", "high"]
            )
            if can_reason
            else None,
            attachment=False,
            context=raw.get("context_length", 0),
            output=raw.get("max_output", 0),
            model_cost=cost(
                input=round_cost(pricing.get("input_per_million", 0)),
                output=round_cost(pricing.get("output_per_million", 0)),
                cache_read=round_cost(pricing.get("cache_read_per_million", 0)),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Avian",
        "id": "avian",
        "api_key": "$AVIAN_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://avian.io",
        "default_large_model_id": "moonshotai/kimi-k2.5",
        "default_small_model_id": "deepseek/deepseek-v3.2",
        "models": sort_models(models),
    }


def main() -> int:
    return run("avian", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
