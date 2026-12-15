#!/usr/bin/env python3
"""Generate configs/hyper.json from the Charm Hyper API."""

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
    run,
    sort_models,
)

API_ENDPOINT = "https://hyper.charm.land/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("hyper")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id:
            continue

        reasoning = raw.get("reasoning") or {}
        levels = [
            level.get("value")
            for level in reasoning.get("effort_levels", [])
            if isinstance(level, dict) and level.get("value")
        ]
        pricing = raw.get("pricing") or {}
        capabilities = raw.get("capabilities") or {}

        entry = model(
            model_id,
            raw.get("display_name") or model_id,
            reasoning=bool(levels),
            options=reasoning_options(toggle=True, efforts=levels)
            if levels
            else None,
            attachment=bool(capabilities.get("vision")),
            context=raw.get("context_window", 0),
            output=raw.get("max_output_tokens", 0),
            model_cost=cost(
                input=pricing.get("input"),
                output=pricing.get("output"),
                cache_read=pricing.get("cache_hit"),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Charm Hyper",
        "id": "hyper",
        "api_key": "$HYPER_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://hyper.charm.land",
        "default_large_model_id": "prism",
        "default_small_model_id": "prism-flash",
        "models": sort_models(models),
    }


def main() -> int:
    return run("hyper", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
