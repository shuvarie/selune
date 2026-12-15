#!/usr/bin/env python3
"""Generate configs/copilot.json from the GitHub Copilot API."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selune import (  # noqa: E402
    FetchError,
    ModelsDev,
    fetch_json,
    model,
    run,
)

API_ENDPOINT = "https://api.githubcopilot.com"
TOKEN_URL = "https://api.github.com/copilot_internal/v2/token"

EXCLUDED_PREFIXES = (
    "accounts/msft/routers",
    "oswe-vscode",
    "lark",
    "mai-code",
    "auto-model",
    "exec-agent",
    "search-agent",
    "copilot-search",
    "gpt-image",
    "microsoft-decision",
)

VERSIONED_ID = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def _token_from_disk() -> str:
    if os.name == "nt":
        path = (
            Path(os.environ.get("LOCALAPPDATA", ""))
            / "github-copilot"
            / "apps.json"
        )
    else:
        path = Path.home() / ".config" / "github-copilot" / "apps.json"
    try:
        content = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(content, dict):
        return ""
    for app in content.values():
        if isinstance(app, dict) and app.get("oauth_token"):
            return str(app["oauth_token"])
    return ""


def _oauth_token() -> str:
    return os.environ.get("COPILOT_TOKEN", "").strip() or _token_from_disk()


def _skip_reason() -> str | None:
    if _oauth_token():
        return None
    return "COPILOT_TOKEN is not set and no local Copilot token was found"


def fetch_models() -> dict[str, Any]:
    oauth_token = _oauth_token()
    if not oauth_token:
        raise FetchError(
            "no Copilot OAuth token available: set COPILOT_TOKEN or "
            "~/.config/github-copilot/apps.json"
        )
    token_payload = fetch_json(
        TOKEN_URL,
        headers={
            "Accept": "application/json",
            "Authorization": f"token {oauth_token}",
            "Copilot-Integration-Id": "vscode-chat",
            "User-Agent": "GitHubCopilotChat/0.1",
        },
    )
    token = token_payload.get("token")
    api_endpoint = (token_payload.get("endpoints") or {}).get("api")
    if not token or not api_endpoint:
        raise FetchError("Copilot token endpoint returned no token or endpoint")
    return fetch_json(
        f"{api_endpoint.rstrip('/')}/models",
        headers={
            "Accept": "application/json",
            "Copilot-Integration-Id": "vscode-chat",
            "User-Agent": "GitHubCopilotChat/0.1",
        },
        api_key=token,
    )


def _should_exclude(copilot_id: str, aliased: set[str]) -> bool:
    return (
        copilot_id in aliased
        or bool(VERSIONED_ID.search(copilot_id))
        or "embedding" in copilot_id
        or copilot_id.startswith(EXCLUDED_PREFIXES)
        or copilot_id.endswith("-base")
        or copilot_id.endswith("-copilot")
        or copilot_id in ("gpt-4-o-preview", "trajectory-compaction")
    )


def build(payload: dict[str, Any]) -> dict[str, Any]:
    catalog = ModelsDev("github-copilot")
    raw_models = payload.get("data", [])

    aliased = {
        str(raw.get("version"))
        for raw in raw_models
        if raw.get("version") and raw.get("id") != raw.get("version")
    }

    seen: set[str] = set()
    models = []
    for raw in raw_models:
        model_id = raw.get("id")
        if not model_id or _should_exclude(model_id, aliased):
            continue
        if model_id in seen:
            continue
        seen.add(model_id)

        capabilities = raw.get("capabilities") or {}
        limits = capabilities.get("limits") or {}
        supports = capabilities.get("supports") or {}
        entry = model(
            model_id,
            raw.get("name") or model_id,
            reasoning=False,
            attachment=bool(supports.get("vision")),
            context=limits.get("max_context_window_tokens", 0) or 0,
            output=limits.get("max_output_tokens", 0) or 0,
            model_cost={},
        )
        models.append(catalog.apply(entry))

    models.sort(key=lambda item: item["id"])
    return {
        "name": "GitHub Copilot",
        "id": "copilot",
        "api_endpoint": API_ENDPOINT,
        "type": "copilot",
        "auth": "oauth2-device",
        "doc": "https://docs.github.com/en/copilot",
        "default_large_model_id": "claude-sonnet-5.5",
        "default_small_model_id": "claude-haiku-4.5",
        "models": models,
    }


def main() -> int:
    return run("copilot", fetch_models, build, skip_reason=_skip_reason)


if __name__ == "__main__":
    raise SystemExit(main())
