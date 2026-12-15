#!/usr/bin/env python3
"""Generate configs/baseten.json from the Baseten Model APIs endpoint."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selune import (  # noqa: E402
    FetchError,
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

API_ENDPOINT = "https://inference.baseten.co/v1"
MODELS_URL = f"{API_ENDPOINT}/models"

REASONING_LEVELS = {
    "deepseek-ai/DeepSeek-V4-Flash": ["high", "xhigh"],
    "deepseek-ai/DeepSeek-V4-Pro": ["high", "xhigh"],
    "deepseek-ai/DeepSeek-V4-Flash-0731": ["none", "low", "high", "max"],
    "deepseek-ai/DeepSeek-V4-Pro-0813": ["none", "low", "high", "max"],
    "deepseek-ai/DeepSeek-V4.1-Flash": ["low", "high", "max"],
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": ["low", "high", "max"],
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast": ["low", "high", "max"],
    "openai/gpt-oss-120b": [
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ],
    "zai-org/GLM-5.2": ["none", "high", "max"],
    "zai-org/GLM-5.3": ["low", "high", "max"],
    "zai-org/GLM-5.3-Flash": ["low", "high", "max"],
    "zai-org/GLM-5.4": ["low", "high", "max"],
    "moonshotai/Kimi-K2.7-Code": [],
    "moonshotai/Kimi-K3": ["low", "high", "max"],
    "moonshotai/Kimi-K3.1-Pro": ["low", "high", "max"],
    "thinkingmachines/inkling": [
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    ],
    "meta-models/muse-spark-open": ["low", "medium", "high", "xhigh"],
}

OUTPUT_CAPS = {
    "zai-org/GLM-5.2": 32768,
    "moonshotai/Kimi-K2.7-Code": 32768,
    "deepseek-ai/DeepSeek-V4-Flash-0731": 384000,
}


def fetch_models() -> dict[str, Any]:
    api_key = require_env("BASETEN_API_KEY")
    return fetch_json(MODELS_URL, api_key=api_key)


def _parse_price(value: Any) -> float:
    try:
        return round_cost(float(value) * 1_000_000)
    except (TypeError, ValueError):
        return 0.0


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("baseten")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id:
            continue
        features = raw.get("supported_features") or []
        modalities = raw.get("input_modalities") or []
        if "tools" not in features or "text" not in modalities:
            continue

        can_reason = "reasoning" in features
        options = None
        if can_reason:
            levels = REASONING_LEVELS.get(model_id, ["low", "medium", "high"])
            options = reasoning_options(toggle=True, efforts=levels) if levels else [
                {"type": "toggle"}
            ]

        pricing = raw.get("pricing") or {}
        output = OUTPUT_CAPS.get(
            model_id, int(raw.get("max_completion_tokens") or 0)
        )
        entry = model(
            model_id,
            raw.get("name") or model_id,
            reasoning=can_reason,
            options=options,
            attachment="image" in modalities,
            context=raw.get("context_length", 0),
            output=output,
            model_cost=cost(
                input=_parse_price(pricing.get("prompt")),
                output=_parse_price(pricing.get("completion")),
                cache_read=_parse_price(pricing.get("input_cache_read")),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Baseten",
        "id": "baseten",
        "api_key": "$BASETEN_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://docs.baseten.co/inference/model-apis/overview",
        "default_large_model_id": "deepseek-ai/DeepSeek-V4-Pro",
        "default_small_model_id": "openai/gpt-oss-120b",
        "models": sort_models(models),
    }


def main() -> int:
    return run(
        "baseten",
        fetch_models,
        build,
        skip_reason=env_guard("BASETEN_API_KEY"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
