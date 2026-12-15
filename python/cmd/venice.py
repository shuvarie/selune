#!/usr/bin/env python3
"""Generate configs/venice.json from the Venice AI API."""

from __future__ import annotations

import math
import os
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

API_ENDPOINT = "https://api.venice.ai/api/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    api_key = os.environ.get("VENICE_API_KEY", "").strip()
    if api_key.startswith("$"):
        api_key = ""
    return fetch_json(MODELS_URL, api_key=api_key or None)


def _best_large(models: list[dict[str, Any]]) -> str | None:
    best = None
    for item in models:
        if best is None:
            best = item
            continue
        item_cost = item["cost"].get("input", 0) + item["cost"].get("output", 0)
        best_cost = best["cost"].get("input", 0) + best["cost"].get("output", 0)
        if item_cost > best_cost or (
            item_cost == best_cost
            and item["limit"].get("context", 0) > best["limit"].get("context", 0)
        ):
            best = item
    return best["id"] if best else None


def _best_small(models: list[dict[str, Any]]) -> str | None:
    best = None
    for item in models:
        if best is None:
            best = item
            continue
        item_cost = item["cost"].get("input", 0) + item["cost"].get("output", 0)
        best_cost = best["cost"].get("input", 0) + best["cost"].get("output", 0)
        if item_cost < best_cost or (
            item_cost == best_cost
            and item["limit"].get("context", 0) < best["limit"].get("context", 0)
        ):
            best = item
    return best["id"] if best else None


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("venice")
    models = []
    code_optimized = []
    for raw in payload.get("data", []):
        model_id = raw.get("id")
        spec = raw.get("model_spec") or {}
        if not model_id or str(raw.get("type", "")).lower() != "text":
            continue
        if spec.get("offline") or spec.get("beta"):
            continue
        capabilities = spec.get("capabilities") or {}
        if not capabilities.get("supportsFunctionCalling"):
            continue
        context = int(spec.get("availableContextTokens") or 0)
        if context <= 0:
            continue

        can_reason = bool(capabilities.get("supportsReasoning"))
        supports_effort = bool(capabilities.get("supportsReasoningEffort"))
        options = None
        if can_reason:
            options = reasoning_options(
                toggle=True,
                efforts=["low", "medium", "high"] if supports_effort else None,
            )

        model_options: dict[str, Any] = {}
        constraints = spec.get("constraints") or {}
        for source, target in (("temperature", "temperature"), ("top_p", "top_p")):
            constraint = constraints.get(source)
            if isinstance(constraint, dict):
                value = constraint.get("default")
                if isinstance(value, (int, float)) and not math.isnan(value):
                    model_options[target] = value

        pricing = spec.get("pricing") or {}
        input_price = (pricing.get("input") or {}).get("usd", 0)
        output_price = (pricing.get("output") or {}).get("usd", 0)
        cache_price = (pricing.get("cache_input") or {}).get("usd")
        entry = model(
            model_id,
            spec.get("name") or model_id,
            reasoning=can_reason,
            options=options,
            attachment=bool(capabilities.get("supportsVision")),
            context=context,
            output=int(spec.get("maxCompletionTokens") or 0),
            model_cost=cost(
                input=round_cost(input_price),
                output=round_cost(output_price),
                cache_read=round_cost(cache_price)
                if cache_price is not None
                else None,
            ),
            model_options=model_options or None,
        )
        entry = catalog.apply(entry)
        models.append(entry)
        if capabilities.get("optimizedForCode"):
            code_optimized.append(entry)

    candidate_models = code_optimized or models
    models = sort_models(models)
    return {
        "name": "Venice AI",
        "id": "venice",
        "api_key": "$VENICE_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openai-compat",
        "dialect": "venice",
        "doc": "https://docs.venice.ai",
        "default_large_model_id": _best_large(candidate_models),
        "default_small_model_id": _best_small(candidate_models),
        "models": models,
    }


def main() -> int:
    return run("venice", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
