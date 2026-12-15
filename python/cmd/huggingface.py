#!/usr/bin/env python3
"""Generate configs/huggingface.json from the Hugging Face Router API."""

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
    round_cost,
    run,
    sort_models,
)

API_ENDPOINT = "https://router.huggingface.co/v1"
MODELS_URL = f"{API_ENDPOINT}/models"

SUPPORTED_PROVIDERS = ("fireworks-ai", "groq", "cerebras", "hf-inference")

DEFAULT_LARGE_CANDIDATES = (
    "Qwen/Qwen3.8-27B:cerebras",
    "openai/gpt-oss-120b:cerebras",
    "openai/gpt-oss-120b:groq",
)
DEFAULT_SMALL_CANDIDATES = DEFAULT_LARGE_CANDIDATES


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def _first_available(model_ids: set[str], candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in model_ids:
            return candidate
    return candidates[0] if candidates else None


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("huggingface")
    models = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        if not model_id:
            continue
        providers = raw.get("providers") or []
        fallback_context = next(
            (
                int(provider.get("context_length") or 0)
                for provider in providers
                if int(provider.get("context_length") or 0) > 0
            ),
            0,
        )
        if fallback_context == 0:
            continue

        for provider in providers:
            provider_name = provider.get("provider")
            if provider_name not in SUPPORTED_PROVIDERS:
                continue
            if not provider.get("supports_tools") or provider.get("status") != "live":
                continue

            context = int(provider.get("context_length") or 0) or fallback_context
            pricing = provider.get("pricing") or {}
            entry = model(
                f"{model_id}:{provider_name}",
                f"{model_id} ({provider_name})",
                reasoning=False,
                attachment=False,
                context=context,
                output=min(context // 4, 8192),
                model_cost=cost(
                    input=round_cost(float(pricing.get("input") or 0)),
                    output=round_cost(float(pricing.get("output") or 0)),
                ),
            )
            models.append(catalog.apply(entry))

    models = sort_models(models)
    model_ids = {item["id"] for item in models}
    return {
        "name": "Hugging Face",
        "id": "huggingface",
        "api_key": "$HF_TOKEN",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "dialect": "huggingface",
        "doc": "https://huggingface.co/docs/inference-providers",
        "default_large_model_id": _first_available(
            model_ids, DEFAULT_LARGE_CANDIDATES
        ),
        "default_small_model_id": _first_available(
            model_ids, DEFAULT_SMALL_CANDIDATES
        ),
        "default_headers": {
            "HTTP-Referer": "https://charm.land",
            "X-Title": "Crush",
        },
        "models": models,
    }


def main() -> int:
    return run("huggingface", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
