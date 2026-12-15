#!/usr/bin/env python3
"""Generate configs/atlascloud.json from the Atlas Cloud API."""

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
    round_cost,
    run,
    sort_models,
)

API_ENDPOINT = "https://api.atlascloud.ai/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL, api_key_env="ATLASCLOUD_API_KEY")


def _parse_price(value: Any) -> float:
    text = str(value or "").lstrip("$")
    try:
        return float(text)
    except ValueError:
        return 0.0


def _find_price(entries: Any, kind: str) -> str:
    if not isinstance(entries, list):
        return ""
    for entry in entries:
        if isinstance(entry, dict) and entry.get("type") == kind:
            return str(entry.get("cost_usd") or "")
    return ""


def _text_modality(items: Any, wanted: str) -> dict[str, Any] | None:
    if not isinstance(items, list):
        return None
    for item in items:
        if isinstance(item, dict) and item.get("type") == wanted:
            return item
    return None


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("atlascloud")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id:
            continue
        if raw.get("is_ready") is False:
            continue

        text_in = _text_modality(raw.get("input_modalities"), "text")
        text_out = _text_modality(raw.get("output_modalities"), "text")
        if text_in is None or text_out is None:
            continue
        supported = text_out.get("supported_parameters") or {}
        tools = supported.get("tools") or {}
        if tools.get("type") != "boolean":
            continue

        supported_inputs = text_in.get("supported_inputs") or {}
        max_context = supported_inputs.get("max_context_length") or {}
        context = int(max_context.get("value") or 0)
        if context < 20000:
            continue

        discount = float(raw.get("discount_to_user") or 0)
        if discount < 0 or discount > 1:
            continue

        prompt_price = _find_price(text_in.get("pricing"), "prompt")
        completion_price = _find_price(text_out.get("pricing"), "completion")
        if not prompt_price or not completion_price:
            continue

        multiplier = 1 - discount
        inputs = raw.get("input_modalities") or []
        supports_images = any(
            isinstance(item, dict) and item.get("type") == "image"
            for item in inputs
        )

        max_length = (text_out.get("max_length") or {}).get("value") or 0
        if max_length > 0:
            max_from_output = int(max_length) // 2
            max_at_15_pct = (context * 15) // 100
            if max_from_output <= max_at_15_pct:
                output = max_from_output
            else:
                output = context // 10
        else:
            output = context // 10

        entry = model(
            model_id,
            raw.get("name") or model_id,
            reasoning=False,
            attachment=supports_images,
            context=context,
            output=output,
            model_cost=cost(
                input=round_cost(
                    _parse_price(prompt_price) * multiplier * 1_000_000
                ),
                output=round_cost(
                    _parse_price(completion_price) * multiplier * 1_000_000
                ),
                cache_read=round_cost(
                    _parse_price(_find_price(text_in.get("pricing"), "cached_prompt"))
                    * multiplier
                    * 1_000_000
                ),
                cache_write=round_cost(
                    _parse_price(_find_price(text_in.get("pricing"), "cache_write"))
                    * multiplier
                    * 1_000_000
                ),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Atlas Cloud",
        "id": "atlascloud",
        "api_key": "$ATLASCLOUD_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://atlascloud.ai",
        "default_large_model_id": "zai-org/glm-5.2",
        "default_small_model_id": "deepseek-ai/deepseek-v4-flash",
        "models": sort_models(models),
    }


def main() -> int:
    return run(
        "atlascloud",
        fetch_models,
        build,
        skip_reason=env_guard("ATLASCLOUD_API_KEY"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
