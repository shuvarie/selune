#!/usr/bin/env python3
"""Generate configs/neuralwatt.json from the Neuralwatt API."""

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

API_ENDPOINT = "https://api.neuralwatt.com/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def _fallback_name(model_id: str) -> str:
    name = model_id.split("/", 1)[1] if "/" in model_id else model_id
    return name.replace("-", " ")


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("neuralwatt")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id:
            continue
        metadata = raw.get("metadata") or {}
        if metadata.get("deprecated"):
            continue
        context = int(raw.get("max_model_len") or 0)
        if context < 20000:
            continue
        capabilities = metadata.get("capabilities") or {}
        if not capabilities.get("tools"):
            continue

        can_reason = bool(capabilities.get("reasoning"))
        options = None
        if can_reason:
            levels: list[str] = []
            if capabilities.get("reasoning_effort"):
                if model_id.startswith("glm-5.2"):
                    levels = ["minimal", "high", "xhigh"]
                else:
                    levels = ["low", "medium", "high"]
            options = reasoning_options(toggle=True, efforts=levels)
            if not levels:
                options = [{"type": "toggle"}]

        pricing = metadata.get("pricing") or {}
        limits = metadata.get("limits") or {}
        max_output = limits.get("max_output_tokens")
        output = int(max_output) if max_output is not None else context // 10
        entry = model(
            model_id,
            metadata.get("display_name") or _fallback_name(model_id),
            reasoning=can_reason,
            options=options,
            attachment=bool(capabilities.get("vision")),
            context=context,
            output=output,
            model_cost=cost(
                input=round_cost(pricing.get("input_per_million") or 0),
                output=round_cost(pricing.get("output_per_million") or 0),
                cache_read=round_cost(
                    pricing.get("cached_input_per_million") or 0
                ),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Neuralwatt",
        "id": "neuralwatt",
        "api_key": "$NEURALWATT_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://portal.neuralwatt.com/docs",
        "default_large_model_id": "glm-5.3",
        "default_small_model_id": "nw-small",
        "models": sort_models(models),
    }


def main() -> int:
    return run("neuralwatt", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
