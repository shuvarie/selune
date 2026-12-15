"""OpenCode-schema model construction helpers."""

from __future__ import annotations

from typing import Any, Iterable


def round_cost(value: float, digits: int = 5) -> float:
    """Round a per-million-token cost, matching Catwalk's rounding."""
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0 else rounded


def cost(
    *,
    input: float | None = None,
    output: float | None = None,
    cache_read: float | None = None,
    cache_write: float | None = None,
    input_audio: float | None = None,
    output_audio: float | None = None,
    reasoning: float | None = None,
) -> dict[str, float]:
    """Build a model `cost` object, omitting fields that were not given."""
    fields = {
        "input": input,
        "output": output,
        "cache_read": cache_read,
        "cache_write": cache_write,
        "input_audio": input_audio,
        "output_audio": output_audio,
        "reasoning": reasoning,
    }
    return {key: value for key, value in fields.items() if value is not None}


def reasoning_options(
    *,
    toggle: bool = False,
    efforts: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Build OpenCode `reasoning_options` from Catwalk reasoning settings.

    A toggleable model with effort levels gets both a `toggle` entry and an
    `effort` entry, matching how OpenCode represents models that support
    thinking on/off as well as effort selection.
    """
    options: list[dict[str, Any]] = []
    if toggle:
        options.append({"type": "toggle"})
    levels = list(efforts) if efforts else []
    if levels:
        options.append({"type": "effort", "values": levels})
    return options


def model(
    model_id: str,
    name: str,
    *,
    reasoning: bool = False,
    options: list[dict[str, Any]] | None = None,
    attachment: bool = False,
    context: int | None = None,
    output: int | None = None,
    input: int | None = None,
    model_cost: dict[str, Any] | None = None,
    model_options: dict[str, Any] | None = None,
    peaks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an OpenCode-schema model entry."""
    entry: dict[str, Any] = {
        "id": model_id,
        "name": name,
        "reasoning": bool(reasoning),
    }
    if options:
        entry["reasoning_options"] = options
    entry["attachment"] = bool(attachment)

    limit: dict[str, int] = {}
    if context is not None:
        limit["context"] = int(context)
    if input is not None:
        limit["input"] = int(input)
    if output is not None:
        limit["output"] = int(output)
    entry["limit"] = limit
    entry["cost"] = model_cost if model_cost is not None else {}

    if model_options:
        entry["options"] = model_options
    if peaks:
        entry["peaks"] = peaks
    return entry


def clean_reasoning_options(options: Any) -> list[dict[str, Any]]:
    """Normalize reasoning options to the fields Selune's schema accepts."""
    if not isinstance(options, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for option in options:
        if not isinstance(option, dict) or not option.get("type"):
            continue
        item: dict[str, Any] = {"type": option["type"]}
        values = option.get("values")
        if isinstance(values, list) and values:
            item["values"] = [str(value) for value in values]
        for key in ("min", "max"):
            if key in option and option[key] is not None:
                item[key] = option[key]
        cleaned.append(item)
    return cleaned


def sort_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort models by display name, then id, like Catwalk's generators."""
    return sorted(models, key=lambda item: (item.get("name", ""), item["id"]))
