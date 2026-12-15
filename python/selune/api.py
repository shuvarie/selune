"""Small HTTP helpers for the provider generation commands."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable

USER_AGENT = "Selune-Client/1.0"


class FetchError(RuntimeError):
    """Raised when an upstream request fails."""


def require_env(name: str) -> str:
    if not has_env(name):
        raise FetchError(f"{name} environment variable is not set")
    return os.environ[name].strip()


def has_env(name: str) -> bool:
    value = os.environ.get(name, "").strip()
    return bool(value) and not value.startswith("$")


def env_guard(*names: str) -> Callable[[], str | None]:
    def check() -> str | None:
        missing = [name for name in names if not has_env(name)]
        if missing:
            return f"{', '.join(missing)} is not set"
        return None

    return check


def fetch_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    timeout: int = 30,
) -> Any:
    request_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        request_headers.update(headers)

    key = api_key
    if key is None and api_key_env is not None:
        key = os.environ.get(api_key_env, "").strip()
    if key:
        request_headers["Authorization"] = f"Bearer {key}"

    request = urllib.request.Request(url, headers=request_headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise FetchError(f"{url}: status {error.code}: {detail[:500]}") from error
    except urllib.error.URLError as error:
        raise FetchError(f"{url}: {error.reason}") from error
    except TimeoutError as error:
        raise FetchError(f"{url}: timed out") from error

    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        raise FetchError(f"{url}: invalid JSON: {error}") from error
