#!/usr/bin/env python3
"""Generate configs/opencode-zen.json from OpenCode Zen and models.dev."""

from __future__ import annotations

import os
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

API_ENDPOINT = "https://opencode.ai/zen/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    api_key = os.environ.get("OPENCODE_API_KEY", "").strip() or "public"
    return fetch_json(MODELS_URL, api_key=api_key)


def _reasoning_levels(model_id: str) -> list[str]:
    if "deepseek-v4" in model_id:
        return ["low", "high", "max"]
    if model_id in ("glm-5.3", "glm-5.3-flash"):
        return ["low", "high", "max"]
    if model_id in ("qwen3.8-flash", "qwen3.8-max"):
        return ["low", "medium", "xhigh"]
    return ["low", "medium", "high"]


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("opencode")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id or model_id.endswith("-free"):
            continue

        match = catalog.get(model_id) or {}
        pricing = match.get("cost") or {}
        limits = match.get("limit") or {}
        can_reason = bool(match.get("reasoning"))

        context = int(limits.get("context") or 200000)
        output = int(limits.get("output") or 20000)
        if match:
            entry_cost = cost(
                input=pricing.get("input", 0),
                output=pricing.get("output", 0),
                cache_read=pricing.get("cache_read") or None,
                cache_write=pricing.get("cache_write") or None,
            )
        else:
            entry_cost = cost(input=0, output=0)

        entry = model(
            model_id,
            match.get("name") or model_id,
            reasoning=can_reason,
            options=reasoning_options(
                toggle=True, efforts=_reasoning_levels(model_id)
            )
            if can_reason
            else None,
            attachment=bool(match.get("attachment")),
            context=context,
            output=output,
            model_cost=entry_cost,
        )
        models.append(catalog.apply(entry))

    return {
        "name": "OpenCode Zen",
        "id": "opencode-zen",
        "api_key": "$OPENCODE_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "doc": "https://opencode.ai/docs/zen",
        "default_large_model_id": "claude-sonnet-5-5",
        "default_small_model_id": "deepseek-v4-flash",
        "models": sort_models(models),
    }


def main() -> int:
    return run("opencode-zen", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
