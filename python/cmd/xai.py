#!/usr/bin/env python3
"""Generate configs/xai.json from the xAI API."""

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
)

API_ENDPOINT = "https://api.x.ai/v1"
MODELS_URL = f"{API_ENDPOINT}/language-models"

PRETTY_NAMES = {
    "grok-3": "Grok 3",
    "grok-3-mini": "Grok 3 Mini",
    "grok-4": "Grok 4",
    "grok-4-fast": "Grok 4 Fast",
    "grok-4-fast-non-reasoning": "Grok 4 Fast Non-Reasoning",
    "grok-4-1-fast": "Grok 4.1 Fast",
    "grok-4-1-fast-non-reasoning": "Grok 4.1 Fast Non-Reasoning",
    "grok-4.20": "Grok 4.20",
    "grok-4.20-non-reasoning": "Grok 4.20 Non-Reasoning",
    "grok-4.20-multi-agent": "Grok 4.20 Multi-Agent",
    "grok-4.3": "Grok 4.3",
    "grok-4.5": "Grok 4.5",
    "grok-build-0.1": "Grok Build 0.1",
    "grok-code-fast": "Grok Code Fast",
}


def fetch_models() -> dict[str, Any]:
    api_key = require_env("XAI_API_KEY")
    return fetch_json(MODELS_URL, api_key=api_key)


def _shortest_alias(raw: dict[str, Any]) -> str:
    model_id = raw["id"]
    aliases = raw.get("aliases") or []
    if not aliases:
        return model_id
    shortest = min(aliases, key=len)
    return shortest if len(shortest) < len(model_id) else model_id


def _context_window(model_id: str) -> int:
    if "grok-4.5" in model_id:
        return 500_000
    if "grok-4" in model_id:
        return 200_000
    return 131_072


def _price(cents_per_hundred_million: Any) -> float:
    try:
        return round_cost(float(cents_per_hundred_million) / 10_000)
    except (TypeError, ValueError):
        return 0.0


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("xai")
    models = []
    for raw in payload.get("models", []):
        raw_id = raw.get("id")
        if not raw_id or "multi-agent" in raw_id:
            continue
        model_id = _shortest_alias(raw)
        context = _context_window(raw_id)
        can_reason = model_id == "grok-4.5"
        entry = model(
            model_id,
            PRETTY_NAMES.get(model_id, model_id),
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=["low", "medium", "high"]
            )
            if can_reason
            else None,
            attachment="image" in (raw.get("input_modalities") or []),
            context=context,
            output=context // 10,
            model_cost=cost(
                input=_price(raw.get("prompt_text_token_price", 0)),
                output=_price(raw.get("completion_text_token_price", 0)),
                cache_read=_price(raw.get("cached_prompt_text_token_price", 0)),
            ),
        )
        models.append(catalog.apply(entry, limit=True))

    models.sort(key=lambda item: item["id"])
    return {
        "name": "SpaceX Super Intelligence (xAI)",
        "id": "xai",
        "api_key": "$XAI_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "dialect": "xai",
        "doc": "https://docs.x.ai/docs/models",
        "default_large_model_id": "grok-4.6",
        "default_small_model_id": "grok-4.5",
        "models": models,
    }


def main() -> int:
    return run(
        "xai",
        fetch_models,
        build,
        skip_reason=env_guard("XAI_API_KEY"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
