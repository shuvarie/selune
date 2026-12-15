"""Write generated provider configs in Selune's OpenCode-schema format."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_CODES = REPO_ROOT / "python" / "model_codes.py"
_GENERATE = REPO_ROOT / "python" / "generate.py"

PROVIDER_KEY_ORDER = [
    "name",
    "id",
    "api_key",
    "auth",
    "api_endpoint",
    "type",
    "dialect",
    "doc",
    "peaks",
    "default_large_model_id",
    "default_small_model_id",
    "default_headers",
    "models",
]

MODEL_KEY_ORDER = [
    "id",
    "modelCode",
    "name",
    "reasoning",
    "reasoning_options",
    "attachment",
    "limit",
    "cost",
    "peaks",
    "options",
]

_PRESERVED_PROVIDER_KEYS = (
    "api_key",
    "auth",
    "api_endpoint",
    "type",
    "dialect",
    "doc",
    "peaks",
    "default_headers",
)


def default_configs_dir() -> Path:
    override = os.environ.get("SELUNE_CONFIGS_DIR")
    if override:
        return Path(override)
    return REPO_ROOT / "configs"


def _ordered(mapping: dict[str, Any], order: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in order:
        if key in mapping:
            result[key] = mapping[key]
    for key, value in mapping.items():
        if key not in result:
            result[key] = value
    return result


def _pick_default(
    candidates: list[str | None],
    model_ids: list[str],
    fallback_index: int,
) -> str | None:
    preferred = [candidate for candidate in candidates if candidate]
    for candidate in preferred:
        if candidate in model_ids:
            return candidate
    if fallback_index >= 0 and model_ids:
        return model_ids[min(fallback_index, len(model_ids) - 1)]
    if model_ids:
        return model_ids[fallback_index]
    return None


def _assign_model_codes(
    data: dict[str, Any],
    configs_dir: Path,
) -> dict[str, Any]:
    """Fill `modelCode` using the same rules as python/model_codes.py."""
    with tempfile.TemporaryDirectory(prefix="selune-") as temporary:
        temp_dir = Path(temporary)
        target_name = f"{data['id']}.json"
        for path in sorted(configs_dir.glob("*.json")):
            if path.name == target_name:
                continue
            shutil.copyfile(path, temp_dir / path.name)
        (temp_dir / target_name).write_text(json.dumps(data, indent=2) + "\n")

        codes = subprocess.run(
            [sys.executable, str(_MODEL_CODES), "--configs", str(temp_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if codes.returncode != 0:
            detail = (codes.stderr or codes.stdout).strip()
            raise RuntimeError(f"unable to assign modelCode: {detail}")

        validate = subprocess.run(
            [
                sys.executable,
                str(_GENERATE),
                "--configs",
                str(temp_dir),
                "--output",
                str(temp_dir / "catalog.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if validate.returncode != 0:
            detail = (validate.stderr or validate.stdout).strip()
            raise RuntimeError(f"generated config is invalid: {detail}")

        return json.loads((temp_dir / target_name).read_text())


def write_provider(
    data: dict[str, Any],
    *,
    configs_dir: Path | None = None,
) -> Path:
    """Finalize and write one provider config, returning its path.

    Provider-level fields managed by the generators are taken from `data`.
    Fields that only exist in the repository config (peak schedules, for
    example) are carried over from the existing file. Model `peaks` are
    preserved by model id as well.
    """
    configs_dir = Path(configs_dir) if configs_dir is not None else default_configs_dir()
    configs_dir.mkdir(parents=True, exist_ok=True)

    generated = copy.deepcopy(data)
    if "id" not in generated or "models" not in generated:
        raise RuntimeError("provider data must contain `id` and `models`")
    provider_id = generated["id"]
    target = configs_dir / f"{provider_id}.json"

    existing: dict[str, Any] = {}
    if target.exists():
        existing = json.loads(target.read_text())

    for key in _PRESERVED_PROVIDER_KEYS:
        if key not in generated and key in existing:
            generated[key] = existing[key]

    existing_models = {
        item["id"]: item for item in existing.get("models", []) if "id" in item
    }
    models = generated["models"]
    if not models:
        raise RuntimeError(f"{provider_id}: refusing to write a provider with no models")

    model_ids = [item["id"] for item in models]
    for item in models:
        previous = existing_models.get(item["id"], {})
        if "peaks" not in item and "peaks" in previous:
            item["peaks"] = previous["peaks"]
        if "options" not in item and "options" in previous:
            item["options"] = previous["options"]
        item.pop("modelCode", None)

    for key, fallback_index in (
        ("default_large_model_id", 0),
        ("default_small_model_id", -1),
    ):
        candidates = [generated.get(key), existing.get(key)]
        chosen = _pick_default(candidates, model_ids, fallback_index)
        if chosen is not None:
            generated[key] = chosen
        elif key in generated:
            del generated[key]

    generated = _ordered(generated, PROVIDER_KEY_ORDER)
    generated = _assign_model_codes(generated, configs_dir)
    generated["models"] = [
        _ordered(item, MODEL_KEY_ORDER) for item in generated["models"]
    ]
    generated = _ordered(generated, PROVIDER_KEY_ORDER)

    target.write_text(json.dumps(generated, indent=2) + "\n")
    return target
