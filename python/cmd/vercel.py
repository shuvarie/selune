#!/usr/bin/env python3
"""Generate configs/vercel.json from the Vercel AI Gateway API."""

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
    sort_models,
)

API_ENDPOINT = "https://ai-gateway.vercel.sh/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def _reasoning_levels(model_id: str) -> list[str]:
    if model_id.startswith("anthropic/"):
        return ["none", "minimal", "low", "medium", "high", "xhigh"]
    if model_id.startswith(
        ("deepseek/deepseek-v4-flash-0731", "deepseek/deepseek-v4-pro-0813")
    ):
        return ["none", "low", "high", "max"]
    if model_id.startswith("deepseek/deepseek-v4"):
        return ["low", "high", "max"]
    if model_id == "zai/glm-5.2":
        return ["high", "xhigh"]
    if model_id in ("zai/glm-5.3", "zai/glm-5.3-flash", "zai/glm-5.4"):
        return ["low", "high", "max"]
    if model_id.startswith("moonshotai/kimi-k2.7-code"):
        return []
    if model_id.startswith("moonshotai/kimi-k3"):
        return ["low", "high", "max"]
    if model_id == "amazon/ergo-1.0":
        return ["low", "medium", "high", "xhigh", "max"]
    if model_id == "openai/gpt-oss-120b":
        return ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    if model_id == "thinkingmachines/inkling":
        return ["none", "minimal", "low", "medium", "high", "xhigh"]
    if model_id == "meta/muse-spark-open":
        return ["low", "medium", "high", "xhigh"]
    if model_id.startswith("mistral/"):
        return ["none", "high"]
    if model_id.startswith("alibaba/qwen4"):
        return ["none", "low", "high", "xhigh"]
    return ["low", "medium", "high"]


def _price(value: Any) -> float:
    try:
        return round_cost(float(value) * 1_000_000)
    except (TypeError, ValueError):
        return 0.0


def _optional_price(pricing: dict[str, Any], key: str) -> float | None:
    value = pricing.get(key)
    if value is None or value == "":
        return None
    return _price(value)


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("vercel")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id or raw.get("type") != "language":
            continue
        tags = raw.get("tags") or []
        if "tool-use" not in tags:
            continue

        can_reason = "reasoning" in tags
        options = clean_reasoning_options(raw.get("reasoning_options"))
        if can_reason and not options:
            levels = _reasoning_levels(model_id)
            options = reasoning_options(toggle=True, efforts=levels or None)
            if not levels:
                options = [{"type": "toggle"}]

        pricing = raw.get("pricing") or {}
        context = int(raw.get("context_window") or 0)
        output = int(raw.get("max_tokens") or 0) or context // 10
        entry = model(
            model_id,
            raw.get("name") or model_id,
            reasoning=can_reason or bool(options),
            options=options if can_reason or options else None,
            attachment="vision" in tags,
            context=context,
            output=output,
            model_cost=cost(
                input=_price(pricing.get("input")),
                output=_price(pricing.get("output")),
                cache_read=_optional_price(pricing, "input_cache_read"),
                cache_write=_optional_price(pricing, "input_cache_write"),
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "Vercel",
        "id": "vercel",
        "api_key": "$VERCEL_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "vercel",
        "doc": (
            "https://github.com/vercel/ai/tree/"
            "5eb85cc45a259553501f535b8ac79a77d0e79223/packages/gateway"
        ),
        "default_large_model_id": "anthropic/claude-sonnet-5.5",
        "default_small_model_id": "anthropic/claude-haiku-4.5",
        "default_headers": {
            "HTTP-Referer": "https://charm.land",
            "X-Title": "Crush",
        },
        "models": sort_models(models),
    }


def main() -> int:
    return run("vercel", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
