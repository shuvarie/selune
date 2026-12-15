"""Optional enrichment from OpenCode's models.dev catalog.

Upstream provider APIs usually describe reasoning capability as a boolean,
while Selune's OpenCode schema carries explicit reasoning options and display
names. models.dev mirrors OpenCode's own catalog, so matching entries are used
to fill those in when they are available. Enrichment is best effort: if the
catalog cannot be fetched the generator still works from the provider API.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from .api import FetchError, fetch_json
from .config import clean_reasoning_options

MODELS_DEV_URL = "https://models.dev/api.json"

_CACHE: dict[str, Any] | None = None
_FAILED = False


def _load() -> dict[str, Any]:
    global _CACHE, _FAILED
    if _CACHE is not None:
        return _CACHE
    if _FAILED or os.environ.get("SELUNE_MODELS_DEV", "1") == "0":
        return {}
    try:
        data = fetch_json(MODELS_DEV_URL, timeout=60)
    except FetchError as error:
        print(f"warning: models.dev enrichment unavailable: {error}", file=sys.stderr)
        _FAILED = True
        return {}
    if not isinstance(data, dict):
        _FAILED = True
        return {}
    _CACHE = data
    return _CACHE


def _limit(limit: Any) -> dict[str, int]:
    if not isinstance(limit, dict):
        return {}
    result: dict[str, int] = {}
    for key in ("context", "input", "output"):
        value = limit.get(key)
        if isinstance(value, int) and value >= 0:
            result[key] = value
    return result


class ModelsDev:
    """Lookup helper for one provider in the models.dev catalog."""

    def __init__(self, provider_id: str) -> None:
        self.provider_id = provider_id
        models = _load().get(provider_id, {}).get("models", {})
        self._models: dict[str, dict[str, Any]] = (
            models if isinstance(models, dict) else {}
        )

    def get(self, model_id: str) -> dict[str, Any] | None:
        entry = self._models.get(model_id)
        return entry if isinstance(entry, dict) else None

    def apply(
        self,
        entry: dict[str, Any],
        *,
        limit: bool = False,
        cost: bool = False,
    ) -> dict[str, Any]:
        """Enrich a model entry with matching metadata from models.dev."""
        match = self.get(entry["id"])
        if not match:
            return entry

        name = match.get("name")
        if isinstance(name, str) and name:
            entry["name"] = name

        if isinstance(match.get("attachment"), bool):
            entry["attachment"] = match["attachment"]

        if isinstance(match.get("reasoning"), bool):
            entry["reasoning"] = match["reasoning"]
            if not entry["reasoning"]:
                entry.pop("reasoning_options", None)

        if entry.get("reasoning"):
            options = clean_reasoning_options(match.get("reasoning_options"))
            if options:
                entry["reasoning_options"] = options
            elif "reasoning_options" in match:
                entry.pop("reasoning_options", None)

        if limit:
            matched_limit = _limit(match.get("limit"))
            if matched_limit:
                entry["limit"] = matched_limit

        if cost and isinstance(match.get("cost"), dict):
            matched_cost = {}
            for key in (
                "input",
                "output",
                "cache_read",
                "cache_write",
                "input_audio",
                "output_audio",
                "reasoning",
            ):
                value = match["cost"].get(key)
                if isinstance(value, (int, float)):
                    matched_cost[key] = value
            if matched_cost:
                entry["cost"] = matched_cost

        return entry
