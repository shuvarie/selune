#!/usr/bin/env python3
"""Generate configs/cortecs.json from the Cortecs API."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selune import (  # noqa: E402
    FetchError,
    ModelsDev,
    cost,
    fetch_json,
    model,
    reasoning_options,
    round_cost,
    run,
    sort_models,
)

API_ENDPOINT = "https://api.cortecs.ai/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> list[dict[str, Any]]:
    payload = fetch_json(MODELS_URL)
    return payload.get("data", [])


def _has_tag(raw: dict[str, Any], tag_value: str) -> bool:
    tags = raw.get("tags") or []
    return any(str(tag).lower() == tag_value.lower() for tag in tags)


def _fetch_detail(model_id: str) -> dict[str, Any] | None:
    try:
        detail = fetch_json(f"{MODELS_URL}/{model_id}")
    except FetchError:
        return None
    return detail if isinstance(detail, dict) else None


def build(payload: Any) -> dict[str, Any]:
    catalog = ModelsDev("cortecs")
    raw_models = [
        raw
        for raw in (payload if isinstance(payload, list) else [])
        if raw.get("id") and _has_tag(raw, "Tools")
    ]

    ids = [raw["id"] for raw in raw_models]
    with ThreadPoolExecutor(max_workers=8) as pool:
        details = dict(zip(ids, pool.map(_fetch_detail, ids), strict=True))

    models = []
    for raw in raw_models:
        detail = details.get(raw["id"])
        if detail is None:
            continue
        can_reason = _has_tag(raw, "Reasoning")
        pricing = detail.get("pricing") or {}
        list_context = int(raw.get("context_size") or 0)
        detail_context = int(detail.get("context_size") or list_context)
        entry = model(
            raw["id"],
            raw["id"],
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=["low", "medium", "high"]
            )
            if can_reason
            else None,
            attachment=_has_tag(raw, "Image"),
            context=detail_context,
            output=list_context // 10,
            model_cost=cost(
                input=round_cost(pricing.get("input_token", 0)),
                output=round_cost(pricing.get("output_token", 0)),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Cortecs",
        "id": "cortecs",
        "api_key": "$CORTECS_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai",
        "doc": "https://api.cortecs.ai/v1/models",
        "default_large_model_id": "qwen3-coder-30b-a3b-instruct",
        "default_small_model_id": "glm-4.7-flash",
        "models": sort_models(models),
    }


def main() -> int:
    return run("cortecs", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
