#!/usr/bin/env python3
"""Run every provider generator, then format, model codes, and validation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
CMD_DIR = PYTHON_DIR / "cmd"

GENERATORS = [
    "aihubmix",
    "atlascloud",
    "avian",
    "baseten",
    "chutes",
    "copilot",
    "cortecs",
    "groq",
    "huggingface",
    "hyper",
    "ionet",
    "nebius",
    "neuralwatt",
    "opencode-go",
    "opencode-zen",
    "openrouter",
    "synthetic",
    "venice",
    "vercel",
    "xai",
]


def _run(command: list[str]) -> int:
    return subprocess.run(command, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        type=Path,
        default=None,
        help="provider config directory",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="PROVIDER",
        help="run only these generators",
    )
    args = parser.parse_args()

    configs_args = ["--configs", str(args.configs)] if args.configs else []
    names = args.only or GENERATORS
    failed: list[str] = []
    for name in names:
        script = CMD_DIR / f"{name}.py"
        if not script.exists():
            print(f"unknown generator: {name}", file=sys.stderr)
            return 2
        print(f"==> {name}", flush=True)
        code = _run(
            [
                sys.executable,
                str(script),
                *configs_args,
            ]
        )
        if code != 0:
            print(f"warning: {name} failed with status {code}", file=sys.stderr)
            failed.append(name)

    _run([sys.executable, str(CMD_DIR / "format.py"), *configs_args])
    codes = _run([sys.executable, str(PYTHON_DIR / "model_codes.py"), *configs_args])
    if codes != 0:
        failed.append("model_codes")
    generate_cmd = [sys.executable, str(PYTHON_DIR / "generate.py"), *configs_args]
    if args.configs:
        generate_cmd += ["--output", str(args.configs / "catalog.json")]
    if _run(generate_cmd) != 0:
        failed.append("generate")

    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"generated {len(names)} providers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
