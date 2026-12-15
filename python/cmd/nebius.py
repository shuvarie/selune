#!/usr/bin/env python3
"""Generate configs/nebius.json from the Nebius Token Factory API."""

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

API_ENDPOINT = "https://api.tokenfactory.nebius.com/v1"
MODELS_URL = f"{API_ENDPOINT}/models?verbose=true"


def fetch_models() -> dict[str, Any]:
    api_key = require_env("NEBIUS_API_KEY")
    return fetch_json(MODELS_URL, api_key=api_key)


def _has_feature(raw: dict[str, Any], wanted: str) -> bool:
    features = raw.get("supported_features") or []
    return any(str(feature).lower() == wanted.lower() for feature in features)


def _price(value: Any) -> float:
    try:
        return round_cost(float(value) * 1_000_000, digits=2)
    except (TypeError, ValueError):
        return 0.0


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("nebius")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id or not _has_feature(raw, "tools"):
            continue

        modality = str((raw.get("architecture") or {}).get("modality") or "")
        can_reason = _has_feature(raw, "reasoning")
        pricing = raw.get("pricing") or {}
        context = int(raw.get("context_length") or 0)
        entry = model(
            model_id,
            raw.get("name") or model_id,
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=["low", "medium", "high"]
            )
            if can_reason
            else None,
            attachment="image" in modality.lower(),
            context=context,
            output=context // 10,
            model_cost=cost(
                input=_price(pricing.get("prompt")),
                output=_price(pricing.get("completion")),
            ),
        )
        models.append(catalog.apply(entry, limit=True, cost=True))

    return {
        "name": "Nebius Token Factory",
        "id": "nebius",
        "api_key": "$NEBIUS_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://docs.tokenfactory.nebius.com/",
        "default_large_model_id": "moonshotai/Kimi-K3",
        "default_small_model_id": "openai/gpt-oss-120b-fast",
        "models": sort_models(models),
    }


def main() -> int:
    return run(
        "nebius",
        fetch_models,
        build,
        skip_reason=env_guard("NEBIUS_API_KEY"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
