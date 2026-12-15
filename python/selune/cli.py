"""Shared command-line entry point for provider generators."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

from .provider import default_configs_dir, write_provider


def run(
    provider_id: str,
    fetch: Callable[[], Any],
    build: Callable[[Any], dict[str, Any]],
    *,
    skip_reason: Callable[[], str | None] | None = None,
) -> int:
    """Run a provider generator: fetch, build, and write configs/<id>.json."""
    parser = argparse.ArgumentParser(
        prog=f"{provider_id}.py",
        description=f"Generate configs/{provider_id}.json from the upstream API.",
    )
    parser.add_argument(
        "--configs",
        type=Path,
        default=default_configs_dir(),
        help="provider config directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the generated provider JSON instead of writing it",
    )
    args = parser.parse_args()

    if skip_reason is not None:
        reason = skip_reason()
        if reason:
            print(f"skipped {provider_id}: {reason}; keeping existing config")
            return 0

    try:
        data = build(fetch())
        if args.dry_run:
            print(json.dumps(data, indent=2))
            return 0
        path = write_provider(data, configs_dir=args.configs)
    except Exception as error:  # noqa: BLE001 - surfaced as a command failure
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"wrote {path} with {len(data['models'])} models")
    return 0
