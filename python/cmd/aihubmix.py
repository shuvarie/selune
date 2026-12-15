#!/usr/bin/env python3
"""Generate configs/aihubmix.json from the AIHubMix API."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selune import (  # noqa: E402
    ModelsDev,
    clean_reasoning_options,
    cost,
    fetch_json,
    model,
    reasoning_options,
    round_cost,
    run,
)

API_ENDPOINT = "https://aihubmix.com/v1"
MODELS_URL = "https://aihubmix.com/api/v1/models?type=llm"


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def _has_csv_value(value: Any, field: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    return any(item.strip() == field for item in value.split(","))


def _price(value: Any) -> float:
    try:
        return round_cost(float(value))
    except (TypeError, ValueError):
        return 0.0


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("aihubmix")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("model_id")
        if not model_id:
            continue
        context = int(raw.get("context_length") or 0)
        if context < 20000:
            continue
        modalities = raw.get("input_modalities")
        if not _has_csv_value(modalities, "text"):
            continue

        can_reason = bool(raw.get("reasoning")) or _has_csv_value(
            raw.get("features"), "thinking"
        )
        options = clean_reasoning_options(raw.get("reasoning_options"))
        if can_reason and not options:
            options = reasoning_options(
                toggle=True, efforts=["low", "medium", "high"]
            )
        supports_images = _has_csv_value(modalities, "image")

        max_output = int(raw.get("max_output") or 0)
        if max_output == 0 or max_output > context // 2:
            output = context // 10
        else:
            output = max_output

        pricing = raw.get("pricing") or {}
        entry = model(
            model_id,
            raw.get("model_name") or model_id,
            reasoning=can_reason,
            options=options if can_reason else None,
            attachment=supports_images,
            context=context,
            output=output,
            model_cost=cost(
                input=_price(pricing.get("input")),
                output=_price(pricing.get("output")),
                cache_read=_price(pricing.get("cache_read")),
                cache_write=_price(pricing.get("cache_write")),
            ),
        )
        models.append(catalog.apply(entry))

    models.sort(key=lambda item: item["id"])
    return {
        "name": "AIHubMix",
        "id": "aihubmix",
        "api_key": "$AIHUBMIX_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://docs.aihubmix.com",
        "default_large_model_id": "gpt-6.1-sol",
        "default_small_model_id": "gpt-5-nano",
        "default_headers": {"APP-Code": "IUFF7106"},
        "models": models,
    }


def main() -> int:
    return run("aihubmix", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
