#!/usr/bin/env python3
"""Generate configs/openrouter.json from the OpenRouter API."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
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
    round_cost,
    run,
    sort_models,
)

API_ENDPOINT = "https://openrouter.ai/api/v1"
MODELS_URL = f"{API_ENDPOINT}/models"


def fetch_models() -> dict[str, Any]:
    return fetch_json(MODELS_URL)


def _fetch_endpoints(model_id: str) -> list[dict[str, Any]] | None:
    try:
        payload = fetch_json(f"{MODELS_URL}/{model_id}/endpoints", timeout=30)
    except FetchError:
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    endpoints = data.get("endpoints")
    return endpoints if isinstance(endpoints, list) else None


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _pricing(payload: dict[str, Any]) -> dict[str, float]:
    return cost(
        input=round_cost(_as_float(payload.get("prompt")) * 1_000_000),
        output=round_cost(_as_float(payload.get("completion")) * 1_000_000),
        cache_read=round_cost(_as_float(payload.get("input_cache_read")) * 1_000_000),
        cache_write=round_cost(_as_float(payload.get("input_cache_write")) * 1_000_000),
    )


def _is_better_endpoint(candidate: dict[str, Any], current: dict[str, Any]) -> bool:
    candidate_has_tools = "tools" in candidate.get("supported_parameters", [])
    current_has_tools = "tools" in current.get("supported_parameters", [])
    if candidate_has_tools != current_has_tools:
        return candidate_has_tools
    candidate_context = candidate.get("context_length") or 0
    current_context = current.get("context_length") or 0
    if candidate_context != current_context:
        return candidate_context > current_context
    return (candidate.get("uptime_last_30m") or 0) > (
        current.get("uptime_last_30m") or 0
    )


def _select_endpoint(endpoints: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not endpoints:
        return None
    usable = [
        endpoint
        for endpoint in endpoints
        if (endpoint.get("status") or 0) >= 0
        and (endpoint.get("uptime_last_30m") or 0) >= 90
    ]
    if not usable:
        return endpoints[0]
    best = usable[0]
    for endpoint in usable[1:]:
        if _is_better_endpoint(endpoint, best):
            best = endpoint
    return best


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("openrouter")
    raw_models = payload.get("data", [])

    selected: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for raw in raw_models:
        model_id = raw.get("id")
        if not model_id or model_id.endswith(":batch") or model_id.startswith("~"):
            continue
        if (raw.get("context_length") or 0) < 20000:
            continue
        architecture = raw.get("architecture") or {}
        input_modalities = architecture.get("input_modalities") or []
        output_modalities = architecture.get("output_modalities") or []
        if "tools" not in (raw.get("supported_parameters") or []):
            continue
        if "text" not in input_modalities or "text" not in output_modalities:
            continue
        selected.append((raw, None))

    ids = [raw["id"] for raw, _ in selected]
    with ThreadPoolExecutor(max_workers=8) as pool:
        endpoints = dict(zip(ids, pool.map(_fetch_endpoints, ids), strict=True))
    selected = [(raw, endpoints.get(raw["id"])) for raw, _ in selected]

    models = []
    for raw, endpoint_list in selected:
        model_id = raw["id"]
        architecture = raw.get("architecture") or {}
        input_modalities = architecture.get("input_modalities") or []
        supports_images = "image" in input_modalities

        best = _select_endpoint(endpoint_list) if endpoint_list else None
        if best is not None:
            if "tools" not in (best.get("supported_parameters") or []):
                continue
            model_cost = _pricing(best.get("pricing") or {})
            can_reason = "reasoning" in (best.get("supported_parameters") or [])
            context = best.get("context_length") or raw.get("context_length", 0)
            max_completion = best.get("max_completion_tokens")
        else:
            top_provider = raw.get("top_provider") or {}
            model_cost = _pricing(raw.get("pricing") or {})
            can_reason = "reasoning" in (raw.get("supported_parameters") or [])
            context = raw.get("context_length") or 0
            if (top_provider.get("context_length") or 0) > 0:
                context = top_provider["context_length"]
            max_completion = top_provider.get("max_completion_tokens")

        if max_completion:
            output = int(max_completion) // 2
        else:
            output = int(context) // 10

        entry = model(
            model_id,
            raw.get("name", model_id),
            reasoning=can_reason,
            options=reasoning_options(toggle=True, efforts=["low", "medium", "high"])
            if can_reason
            else None,
            attachment=supports_images,
            context=int(context),
            output=output,
            model_cost=model_cost,
        )
        models.append(catalog.apply(entry))

    return {
        "name": "OpenRouter",
        "id": "openrouter",
        "api_key": "$OPENROUTER_API_KEY",
        "api_endpoint": API_ENDPOINT,
        "type": "openrouter",
        "doc": "https://openrouter.ai/models",
        "default_large_model_id": "anthropic/claude-sonnet-5.5",
        "default_small_model_id": "anthropic/claude-haiku-4.5",
        "default_headers": {
            "HTTP-Referer": "https://charm.land",
            "X-Title": "Crush",
        },
        "models": sort_models(models),
    }


def main() -> int:
    return run("openrouter", fetch_models, build)


if __name__ == "__main__":
    raise SystemExit(main())
