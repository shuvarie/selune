#!/usr/bin/env python3
"""Reformat every provider config with Selune's canonical JSON layout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selune import default_configs_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        type=Path,
        default=default_configs_dir(),
        help="provider config directory",
    )
    args = parser.parse_args()

    changed = 0
    files = sorted(args.configs.glob("*.json"))
    for path in files:
        raw = path.read_text()
        data = json.loads(raw)
        formatted = json.dumps(data, indent=2) + "\n"
        if formatted != raw:
            path.write_text(formatted)
            changed += 1
    print(f"done: {changed}/{len(files)} files reformatted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
