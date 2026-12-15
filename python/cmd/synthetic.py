#!/usr/bin/env python3
"""Generate configs/synthetic.json from the Synthetic API."""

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

API_ENDPOINT = "https://api.synthetic.new/openai/v1"
MODELS_URL = f"{API_ENDPOINT}/models"

OVERRIDES = (
    ("hf:meta-llama/Llama-", ["tools"]),
    ("hf:deepseek-ai/DeepSeek-R1", ["tools", "reasoning"]),
    ("hf:deepseek-ai/DeepSeek-V3.1", ["tools", "reasoning"]),
    ("hf:deepseek-ai/DeepSeek-V3.2", ["tools", "reasoning"]),
    ("hf:deepseek-ai/DeepSeek-V3", ["tools"]),
    ("hf:Qwen/Qwen3-235B-A22B-Thinking", ["tools", "reasoning"]),
    ("hf:Qwen/Qwen3-235B-A22B-Instruct", ["tools", "reasoning"]),
    ("hf:Qwen/Qwen3", ["tools"]),
    ("hf:moonshotai/Kimi-K2-Thinking", ["tools", "reasoning"]),
    ("hf:moonshotai/Kimi-K2.6", ["tools", "reasoning"]),
    ("hf:moonshotai/Kimi-K2", ["tools"]),
    ("hf:zai-org/GLM-4.5", ["tools"]),
    ("hf:openai/gpt-oss", ["tools", "reasoning"]),
    ("hf:MiniMaxAI/MiniMax-M2.1", ["tools", "reasoning"]),
)


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def _apply_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    model_id = raw.get("id") or ""
    for prefix, features in OVERRIDES:
        if model_id.startswith(prefix):
            raw["supported_features"] = list(features)
            break
    return raw


def _parse_price(value: Any) -> float:
    text = str(value or "0").removeprefix("$")
    try:
        return float(text)
    except ValueError:
        return 0.0


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("synthetic")
    models = []
    for raw in payload.get("data", []):
        raw = _apply_overrides(dict(raw))
        model_id = raw.get("id")
        if not model_id:
            continue
        context = int(raw.get("context_length") or 0)
        if context < 20000:
            continue
        input_modalities = raw.get("input_modalities") or []
        output_modalities = raw.get("output_modalities") or []
        if "text" not in input_modalities or "text" not in output_modalities:
            continue
        features = raw.get("supported_features") or []
        if "tools" not in features:
            continue

        can_reason = "reasoning" in features
        pricing = raw.get("pricing") or {}
        name = raw.get("name") or model_id
        if "/" in name:
            name = name.split("/", 1)[1]
        name = name.replace("-", " ")

        max_output = int(raw.get("max_output_length") or 0)
        max_from_output = max_output // 2
        max_at_15_pct = (context * 15) // 100
        if max_output > 0 and max_from_output <= max_at_15_pct:
            output = max_from_output
        else:
            output = context // 10

        entry = model(
            model_id,
            name,
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=["low", "medium", "high"]
            )
            if can_reason
            else None,
            attachment="image" in input_modalities,
            context=context,
            output=output,
            model_cost=cost(
                input=round_cost(_parse_price(pricing.get("prompt")) * 1_000_000),
                output=round_cost(
                    _parse_price(pricing.get("completion")) * 1_000_000
                ),
                cache_read=round_cost(
                    _parse_price(pricing.get("input_cache_reads")) * 1_000_000
                ),
                cache_write=round_cost(
                    _parse_price(pricing.get("input_cache_writes")) * 1_000_000
                ),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Synthetic",
        "id": "synthetic",
        "api_key": "$SYNTHETIC_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://synthetic.new/pricing",
        "default_large_model_id": "hf:moonshotai/Kimi-K3",
        "default_small_model_id": "hf:zai-org/GLM-4.7-Flash",
        "models": sort_models(models),
    }


def main() -> int:
    return run("synthetic", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
