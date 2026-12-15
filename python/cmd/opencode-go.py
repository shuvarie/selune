#!/usr/bin/env python3
"""Generate configs/opencode-go.json from the models.dev catalog."""

from __future__ import annotations

import sys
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
    run,
    sort_models,
)

MODELS_DEV_URL = "https://models.dev/api.json"
API_ENDPOINT = "https://opencode.ai/zen/go/v1"


def fetch_models() -> dict[str, Any]:
    payload = fetch_json(MODELS_DEV_URL, timeout=60)
    provider = payload.get("opencode-go") if isinstance(payload, dict) else None
    if not isinstance(provider, dict):
        raise FetchError("opencode-go provider not found in models.dev/api.json")
    return provider.get("models") or {}


def _reasoning_levels(model_id: str) -> list[str]:
    if "deepseek-v4" in model_id:
        return ["low", "high", "max"]
    if model_id in ("glm-5.3", "glm-5.3-flash"):
        return ["low", "high", "max"]
    if model_id in ("qwen3.8-flash", "qwen3.8-max"):
        return ["low", "medium", "xhigh"]
    return ["low", "medium", "high"]


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("opencode-go")
    models = []
    for raw in payload.values():
        if not isinstance(raw, dict):
            continue
        model_id = raw.get("id")
        if not model_id or model_id.endswith("-free"):
            continue
        can_reason = bool(raw.get("reasoning"))
        pricing = raw.get("cost") or {}
        limits = raw.get("limit") or {}
        entry = model(
            model_id,
            raw.get("name") or model_id,
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=_reasoning_levels(model_id)
            )
            if can_reason
            else None,
            attachment=bool(raw.get("attachment")),
            context=int(limits.get("context") or 0),
            output=int(limits.get("output") or 0),
            model_cost=cost(
                input=pricing.get("input", 0),
                output=pricing.get("output", 0),
                cache_read=pricing.get("cache_read") or None,
                cache_write=pricing.get("cache_write") or None,
            ),
        )
        models.append(catalog.apply(entry))

    return {
        "name": "OpenCode Go",
        "id": "opencode-go",
        "api_key": "$OPENCODE_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://opencode.ai/docs/zen",
        "default_large_model_id": "minimax-m2.7",
        "default_small_model_id": "minimax-m2.7",
        "models": sort_models(models),
    }


def main() -> int:
    return run("opencode-go", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
