#!/usr/bin/env python3
"""Populate `modelCode` on every model in configs/*.json.

A model code identifies a model across providers: `model` or
`model:variant`. The model id is kebab-case, case sensitive, dots allowed; the
optional variant is a lowercase serving qualifier (`fast`, `free`, `high`,
`256k`, ...).

Strategy: strip provider id wrappers (handling bedrock, fireworks, ollama,
synthetic and Venice id schemes), strip hosting-org prefixes from bare ids,
strip serving suffixes into the variant slot, then canonicalize the model-id
casing against a weighted consensus (Hugging Face repo ids win, then official
API configs). Ambiguous ids must be listed in OVERRIDES; the script errors on
collisions.

Run with --check to validate without writing.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RE_MODEL = re.compile(r"^[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*$")
RE_VARIANT = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
RE_CLAUDE_VERSION = re.compile(r"^(claude-[a-z]+)-(\d{1,2})-(\d{1,2})$")

# Hosts whose ids mirror upstream naming, and how much their casing counts.
# huggingface.json carries literal upstream repo ids and wins outright; the
# official provider configs (45) outrank aggregators (20).
WEIGHTS = {
    "huggingface": 1000,
    "chutes": 50,
    "baseten": 50,
    "doubleword": 50,
    "ionet": 50,
    "nebius": 50,
    "synthetic": 50,
    "atlascloud": 50,
    "togetherai": 20,
    "openrouter": 20,
    "vercel": 20,
    "openai": 45,
    "chatgpt": 45,
    "anthropic": 45,
    "gemini": 45,
    "vertexai": 45,
    "xai": 45,
    "mistral": 45,
    "cohere": 45,
    "moonshotai": 45,
    "moonshotai-cn": 45,
    "minimax": 45,
    "minimax-cn": 45,
    "zai": 45,
    "zai-coding": 45,
    "zhipu": 45,
    "zhipu-coding": 45,
    "deepseek": 45,
    "alibaba-sg": 45,
    "alibaba-us": 45,
    "xiaomimimo": 45,
    "perplexity": 45,
    "voyageai": 45,
    "kimi-code": 45,
}

# Bare-id leading prefixes that name the hosting org, not the model. Only
# stripped when the remainder matches a model family.
ORG_PREFIXES = [
    "meituan-longcat",
    "meta-llama",
    "deepseek-ai",
    "zai-org",
    "z-ai",
    "zai",
    "moonshotai",
    "minimaxai",
    "xiaomimimo",
    "mistralai",
    "stepfun",
    "bytedance",
    "tencent",
    "baidu",
    "cohere",
    "nvidia",
    "xiaomi",
    "google",
    "openai",
    "aihub",
    "aihubmix",
    "qwen",
    "x-ai",
]

# Model-family prefix -> strip prefix from model id. Order matters:
# longest / most specific first.
# Model-family prefix -> strip prefix from model id. Order matters: longest /
# most specific first.
FAMILY = [
    ("doubao-deepseek", True),
    ("minimax", False),
    ("kimi", False),
    ("k2.", False),
    ("k3", False),
    ("glm", False),
    ("deepseek", False),
    ("qwen", False),
    ("gemini", False),
    ("gemma", False),
    ("claude", False),
    ("gpt-", False),
    ("o1", False),
    ("o3", False),
    ("o4", False),
    ("grok", False),
    ("ministral", False),
    ("pixtral", False),
    ("magistral", False),
    ("voxtral", False),
    ("codestral", False),
    ("devstral", False),
    ("mixtral", False),
    ("open-mistral", False),
    ("mistral", False),
    ("llama", False),
    ("nemotron", False),
    ("hy3", False),
    ("doubao", False),
    ("seed-", False),
    ("seedoss", False),
    ("ernie", False),
    ("step-", False),
    ("stepfun", False),
    ("mimo", False),
    ("longcat", False),
    ("command-", False),
    ("c4ai", False),
    ("aya-", False),
    ("north-", False),
    ("sonar", False),
    ("phi-", False),
    ("jina", False),
    ("lfm", False),
    ("muse", False),
    ("mercury", False),
    ("inkling", False),
    ("kat-", False),
    ("dots-", False),
    ("ling-", False),
    ("nova-", False),
    ("apertus", False),
    ("hermes", False),
    ("cosmos", False),
    ("solar", False),
    ("fugu", False),
    ("namazu", False),
    ("allam", False),
    ("whisper", False),
    ("compound", False),
    ("cogito", False),
    ("voyage", False),
    ("granite", False),
    ("nex-n2", False),
    ("laguna", False),
    ("unslopnemo", False),
    ("orpheus", False),
    ("mai-code", False),
    ("mai-voice", False),
    ("mai-transcribe", False),
    ("minicpm", False),
    ("hy4", False),
    ("space-bunny", False),
    ("fledge", False),
    ("ring-", False),
    ("x-preview", False),
    ("rnj", False),
    ("aion", False),
    ("prompt-guard", False),
    ("interfaze", False),
    ("relace", False),
    ("sakana", False),
    ("orion", False),
    ("kolibri", False),
    ("ergo", False),
    ("veo", False),
    ("sonic", False),
    ("big-pickle", False),
    ("ox-", False),
    ("agnes", False),
    ("venice", False),
    ("saba", False),
    ("aya", False),
    ("text-embedding", False),
    ("codex", False),
    ("cohere-embed", False),
    ("model-router", False),
    ("intellect", False),
]

# Serving qualifiers stripped into the variant when the base model exists.
VARIANT_SUFFIXES = {
    "fast",
    "free",
    "highspeed",
    "tee",
    "cloud",
    "think",
    "nothink",
    "search",
    "lightning",
    "ultraspeed",
    "ultrafast",
    "tput",
    "nvfp4",
    "fp8",
    "256k",
    "128b",
    "int4-mixed-ar",
    "flex",
    "short",
    "disc",
    "instant",
    "versatile",
    "high",
    "low",
    "us",
}

# Normalized keys that are not the literal upstream model id, mapping to the
# canonical key used by the authoritative sources.
KEY_ALIASES = {
    "ergo": "ergo-1-0",
    "claude-opus4-5": "claude-opus-4-5",
    "claude-opus4-6": "claude-opus-4-6",
    "claude-opus4-7": "claude-opus-4-7",
    "claude-opus4-8": "claude-opus-4-8",
    "claude-4-5-sonnet": "claude-sonnet-4-5",
    "claude-4-6-sonnet": "claude-sonnet-4-6",
    "kimi-k2": "kimi-k2-instruct",
    "kimi-k2-0905": "kimi-k2-instruct-0905",
    "seed-1-6-flash": "doubao-seed-1-6-flash",
    "seed-2-0-code": "doubao-seed-2-0-code",
    "seed-2-0-mini": "doubao-seed-2-0-mini",
    "seed-1-8": "doubao-seed-1-8",
    "seed-2-1-turbo": "doubao-seed-2-1-turbo",
    "llama-3-3-70b": "llama-3-3-70b-instruct",
    "nova-2-lite-v1": "nova-2-lite",
    "nova-lite-v1": "nova-lite",
    "nova-micro-v1": "nova-micro",
    "nova-pro-v1": "nova-pro",
    "north-mini-code": "north-mini-code-1-0",
    "nemotron-3-5-lightning": "nemotron-lightning-3-5-30b-a3b",
    "nemotron-3-ultra": "nemotron-3-ultra-550b-a55b",
    "nemotron-3-super": "nemotron-3-super-120b-a12b",
    "nemotron-3-nano-30b": "nemotron-3-nano-30b-a3b",
    "k2-6-code-preview": "kimi-k2-6-code-preview",
    "qwen-3-6-plus": "qwen3-6-plus",
    "qwen-3-6-max-preview": "qwen3-6-max-preview",
    "qwen-3-7-plus": "qwen3-7-plus",
    "qwen-3-7-max": "qwen3-7-max",
    "qwen-3-8-max": "qwen3-8-max",
    "qwen-3-8-flash": "qwen3-8-flash",
    "qwen-3-8-27b": "qwen3-8-27b",
    "qwen-3-8-2-4t-a95b": "qwen3-8-2-4t-a95b",
    "qwen-3-32b": "qwen3-32b",
    "gpt-61-sol": "gpt-6-1-sol",
    "llama3-1-70b-instruct": "llama-3-1-70b-instruct",
    "llama3-1-8b-instruct": "llama-3-1-8b-instruct",
    "llama3-3-70b-instruct": "llama-3-3-70b-instruct",
    "llama4-maverick-17b-instruct": "llama-4-maverick-17b-128e-instruct",
    "r1": "deepseek-r1",
    "nemotron-120b-a12b": "nemotron-3-super-120b-a12b",
}

# Explicit (provider, id) -> (model, variant) for ids the generic rules
# cannot resolve unambiguously.
OVERRIDES = {
    ("opencode-go", "kimi-k3.2-flash"): ("Kimi-K3.2-Flash", None),
    ("kimi-code", "k3.2-flash"): ("Kimi-K3.2-Flash", None),
    ("moonshotai", "kimi-k3.1-pro"): ("Kimi-K3.1-Pro", None),
    ("moonshotai", "kimi-k3.1-pro-highspeed"): ("Kimi-K3.1-Pro", "highspeed"),
    ("moonshotai-cn", "kimi-k3.1-pro"): ("Kimi-K3.1-Pro", None),
    ("moonshotai-cn", "kimi-k3.1-pro-highspeed"): ("Kimi-K3.1-Pro", "highspeed"),
    ("kimi-code", "k3"): ("Kimi-K3", None),
    ("kimi-code", "k3-256k"): ("Kimi-K3", "256k"),
    ("kimi-code", "k3.1-pro"): ("Kimi-K3.1-Pro", None),
    ("kimi-code", "k3.1-pro-highspeed"): ("Kimi-K3.1-Pro", "highspeed"),
    ("kimi-code", "kimi-for-coding"): ("kimi-for-coding", None),
    ("kimi-code", "kimi-for-coding-highspeed"): ("kimi-for-coding", "highspeed"),
    ("venice", "e2ee-deepseek-v4-flash"): ("DeepSeek-V4-Flash", "e2ee"),
    ("venice", "e2ee-glm-5-2-p"): ("GLM-5.2", "e2ee"),
    ("venice", "e2ee-glm-5-3-flash"): ("GLM-5.3-Flash", "e2ee"),
    ("venice", "e2ee-glm-5-3-p"): ("GLM-5.3", "e2ee"),
    ("venice", "e2ee-gpt-oss-120b-p"): ("gpt-oss-120b", "e2ee"),
    ("venice", "e2ee-kimi-k2-6"): ("Kimi-K2.6", "e2ee"),
    ("venice", "e2ee-kimi-k3-p"): ("Kimi-K3", "e2ee"),
    ("venice", "e2ee-qwen-2-5-7b-p"): ("Qwen2.5-7B-Instruct", "e2ee"),
    ("venice", "e2ee-qwen3-6-35b-a3b"): ("Qwen3.6-35B-A3B", "e2ee"),
    ("venice", "e2ee-qwen3-8-27b"): ("Qwen3.8-27B", "e2ee"),
    ("venice", "e2ee-qwen3-vl-30b-a3b-p"): ("Qwen3-VL-30B-A3B-Instruct", "e2ee"),
    ("venice", "e2ee-gemma-4-26b-a4b-uncensored-p"): ("gemma-4-26b-a4b-uncensored", "e2ee"),
    ("aihubmix", "cc-glm-5"): ("glm-5", None),
    ("aihubmix", "cc-glm-5.1"): ("glm-5.1", None),
    ("aihubmix", "cc-glm-5-turbo"): ("glm-5-turbo", None),
    ("aihubmix", "cc-minimax-m3"): ("MiniMax-M3", None),
    ("aihubmix", "cc-minimax-m2.7"): ("MiniMax-M2.7", None),
    ("aihubmix", "cc-minimax-m2.7-highspeed"): ("MiniMax-M2.7", "highspeed"),
    ("aihubmix", "cc-minimax-m2.5"): ("MiniMax-M2.5", None),
    ("aihubmix", "cc-minimax-m2.5-highspeed"): ("MiniMax-M2.5", "highspeed"),
    ("aihubmix", "cc-minimax-m2.1"): ("MiniMax-M2.1", None),
    ("aihubmix", "cc-minimax-m2"): ("MiniMax-M2", None),
    ("aihubmix", "cc-deepseek-v3.1"): ("DeepSeek-V3.1", None),
    ("aihubmix", "cc-ernie-4.5-300b-a47b"): ("ernie-4.5-300b-a47b", None),
    ("aihubmix", "cc-kimi-k2-instruct"): ("kimi-k2-instruct", None),
    ("aihubmix", "cc-kimi-k2-instruct-0905"): ("kimi-k2-instruct-0905", None),
    ("aihubmix", "agents-a1-free"): ("agents-a1", "free"),
    ("llamafile", "LLaMA_CPP"): ("llamafile", None),
    ("synthetic", "syn:large:text"): ("syn-large-text", None),
    ("synthetic", "syn:large:vision"): ("syn-large-vision", None),
    ("synthetic", "syn:small:text"): ("syn-small-text", None),
    ("synthetic", "syn:small:vision"): ("syn-small-vision", None),
    ("synthetic", "hf:nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"): (
        "NVIDIA-Nemotron-3-Super-120B-A12B",
        "nvfp4",
    ),
    ("aihubmix", "anthropic-opus-4-6"): ("claude-opus-4-6", None),
    ("aihubmix", "glm-5.2-fast-preview"): ("GLM-5.2", "fast-preview"),
    ("aihubmix", "ox-alpha"): ("ox-alpha", None),
    ("opencode-go", "ox-alpha-free"): ("ox-alpha", "free"),
    ("aihubmix", "agnes-2.5-flash"): ("agnes-2.5-flash", None),
    ("aihubmix", "agnes-2.5-pro"): ("agnes-2.5-pro", None),
    ("aihubmix", "agnes-2.5-pro-alpha"): ("agnes-2.5-pro", "alpha"),
    ("aihubmix", "kat-dev"): ("kat-dev", None),
    ("aihubmix", "auto"): ("auto", None),
    ("opencode-zen", "big-pickle"): ("big-pickle", None),
    ("opencode-go", "beam-contributor"): ("Beam-1.0-501b-a23b", None),
    ("groq", "allam-2-7b"): ("allam-2-7b", None),
    ("venice", "venice-uncensored-1-2"): ("venice-uncensored", "1-2"),
    ("venice", "venice-uncensored-role-play"): ("venice-uncensored", "role-play"),
    ("venice", "gemma-4-uncensored"): ("gemma-4-uncensored", None),
    ("venice", "olafangensan-glm-4.7-flash-heretic"): ("glm-4.7-flash-heretic", None),
    ("venice", "kimi-k3-fast-api"): ("Kimi-K3", "fast"),
    ("venice", "openai-gpt-61-sol-ultrafast"): ("gpt-6.1-sol", "ultrafast"),
    ("venice", "mercury-2-5"): ("mercury-2.5", None),
    ("venice", "qwen3-next-80b"): ("qwen3-next-80b-a3b-instruct", None),
    ("venice", "qwen3-vl-235b-a22b"): ("qwen3-vl-235b-a22b-instruct", None),
    ("venice", "llama-3.2-3b"): ("llama-3.2-3b", None),
    ("ionet", "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"): (
        "Llama-4-Maverick-17B-128E-Instruct",
        "fp8",
    ),
    ("azure", "llama-4-maverick-17b-128e-instruct-fp8"): (
        "Llama-4-Maverick-17B-128E-Instruct",
        "fp8",
    ),
    ("cortecs", "cosmos3-super-reasoner"): ("cosmos3-super-reasoner", None),
    ("chutes", "google/gemma-4-31B-turbo-TEE"): ("gemma-4-31B-turbo", "tee"),
    ("ollama-cloud", "mistral-large-3:675b-cloud"): ("mistral-large-3", "675b"),
    ("ollama-cloud", "qwen3.5:397b-cloud"): ("Qwen3.5-397B-A17B", None),
    ("bedrock", "us.meta.llama4-scout-17b-instruct-v1:0"): (
        "Llama-4-Scout-17B-128E-Instruct",
        None,
    ),
    ("fireworks", "accounts/fireworks/models/ember-1"): ("Ember-1", None),
    ("neuralwatt", "nw-flash"): ("nw-flash", None),
    ("neuralwatt", "nw-flash-flex"): ("nw-flash", "flex"),
    ("neuralwatt", "nw-large"): ("nw-large", None),
    ("neuralwatt", "nw-large-flex"): ("nw-large", "flex"),
    ("neuralwatt", "nw-small"): ("nw-small", None),
    ("neuralwatt", "nw-small-flex"): ("nw-small", "flex"),
    ("opencode-zen", "cat-jam-free"): ("cat-jam", "free"),
    ("opencode-go", "cat-jam-free"): ("cat-jam", "free"),
}

VENICE_ORG_PREFIXES = [
    "aion-labs-",
    "olafangensan-",
    "zai-org-",
    "openai-",
    "google-",
    "z-ai-",
    "xiaomi-",
    "abliteration-",
]


def key_of(model: str) -> str:
    return model.lower().replace(".", "-").replace("_", "-")


def strip_org_prefix(raw: str) -> tuple[str, bool]:
    if "/" in raw and not raw.startswith("accounts/"):
        org, _, model = raw.partition("/")
        if org and model and "/" not in model:
            return model, True
    return raw, False


def decode(provider: str, mid: str) -> tuple[str, list[str], bool]:
    """Decode a provider model id into (model, forced variants, has explicit org)."""
    if provider in ("bedrock", "bedrock-eu"):
        body = re.sub(r"^(?:us|eu|global|au|jp|apac)\.", "", mid)
        m = re.match(r"^([a-z0-9]+)\.(.+)$", body)
        if m:
            _, body = m.groups()
            has_org = True
        else:
            has_org = False
        body = re.sub(r"-v1(?::0)?$", "", body)
        return body, [], has_org
    if provider == "fireworks":
        body = re.sub(r"^accounts/fireworks/models/", "", mid)
        body = re.sub(r"(\d)p(\d)", r"\1.\2", body)
        model, has_org = strip_org_prefix(body)
        return model, [], has_org
    if provider == "synthetic":
        if mid.startswith("hf:"):
            model, has_org = strip_org_prefix(mid[len("hf:") :])
            return model, [], has_org
        return mid.replace(":", "-"), [], True
    if provider == "ollama-cloud":
        body, sep, tag = mid.partition(":")
        if sep:
            tag = re.sub(r"(?:^|-)cloud$", "", tag, flags=re.IGNORECASE)
            mid = f"{body}-{tag}" if tag else body
        model, has_org = strip_org_prefix(mid)
        return model, [], has_org
    if provider == "venice":
        for prefix in VENICE_ORG_PREFIXES:
            if mid.startswith(prefix):
                return mid[len(prefix) :], [], True
        return mid, [], False
    body, sep, tag = mid.rpartition(":")
    if sep and re.fullmatch(r"[a-z0-9-]+", tag):
        model, has_org = strip_org_prefix(body)
        return model, [tag], has_org
    model, has_org = strip_org_prefix(mid)
    return model, [], has_org


def family_match(model: str) -> tuple[str, bool] | None:
    """Match a model id against the family table.
    Returns (matched_prefix, strip_flag)."""
    key = key_of(model)
    for fam, strip in FAMILY:
        if key.startswith(key_of(fam)):
            return fam, strip
    return None


def resolve(model: str, has_org: bool) -> str:
    """Strip an embedded hosting prefix when the id has no explicit org."""
    if has_org:
        return model
    for prefix in ORG_PREFIXES:
        if model.lower().startswith(prefix.lower() + "-") and len(model) > len(prefix) + 1:
            rest = model[len(prefix) + 1 :]
            match = family_match(rest)
            if match is not None:
                return rest
    match = family_match(model)
    if match is None and model.lower().startswith("coding-"):
        match = family_match(model[len("coding-") :])
    if match is not None:
        _, strip = match
        if strip:
            return model.split("-", 1)[1]
    return model


def dotted_claude_version(model: str) -> str:
    match = RE_CLAUDE_VERSION.match(model)
    if match is None:
        return model
    return f"{match.group(1)}-{match.group(2)}.{match.group(3)}"


def strip_dates_and_versions(model: str, raw_keys: set[str]) -> tuple[str, bool]:
    """Strip API-alias date/version suffixes when the bare form exists.
    Returns (model, stripped_flag)."""
    for pattern in (r"-\d{8}$", r"-\d{2}-\d{4}$", r"-\d{4}-\d{2}-\d{2}$", r"-\d{6}$"):
        candidate = re.sub(pattern, "", model)
        if candidate == model or not candidate:
            continue
        if key_of(candidate) in raw_keys:
            return candidate, True
    return model, False


def extract_variant(model: str, raw_keys: set[str]) -> tuple[str, list[str]]:
    """Strip serving suffixes whose base exists; returns (model, tokens)."""

    def suffix_loop(m: str) -> tuple[str, list[str]]:
        tokens: list[str] = []
        current = m
        for _ in range(3):
            if "-" not in current:
                break
            base, _, suffix = current.rpartition("-")
            if suffix.lower() not in VARIANT_SUFFIXES:
                break
            if key_of(base) not in raw_keys:
                break
            tokens.append(suffix.lower())
            current = base
        return current, tokens

    # Leading aihubmix coding-plan prefix: `coding-<model>` -> variant `coding`.
    if model.lower().startswith("coding-"):
        base, tokens = suffix_loop(model[len("coding-") :])
        if key_of(base) in raw_keys:
            return base, ["coding"] + list(reversed(tokens))
    current, tokens = suffix_loop(model)
    if current.lower().startswith("coding-"):
        rest = current[len("coding-") :]
        if key_of(rest) in raw_keys:
            tokens.append("coding")
            current = rest
    tokens.reverse()
    return current, tokens


def fuzzy_match(model: str, canonical_keys: set[str]) -> str | None:
    """Match a flattened model id (dots lost) against canonical keys."""
    key = key_of(model)
    for m in re.finditer(r"\d+", key):
        start, end = m.span()
        if end - start < 2:
            continue
        for cut in range(start + 1, end):
            candidate = key[:cut] + "-" + key[cut:]
            if candidate in canonical_keys:
                return candidate
    for m in re.finditer(r"[a-z]\d", key):
        cut = m.end() - 1
        candidate = key[:cut] + "-" + key[cut:]
        if candidate in canonical_keys:
            return candidate
    return None


def compute_codes(entries: list[dict], casing: dict[str, dict[str, int]]) -> None:
    for e in entries:
        raw_key = key_of(e["model"])
        key = KEY_ALIASES.get(raw_key, raw_key)
        if e["provider"] in ("venice", "ollama-cloud"):
            fuzzy = fuzzy_match(e["model"], set(casing.keys()))
            if fuzzy is not None:
                key = fuzzy
        forms = casing.get(key)
        if forms:
            canonical = sorted(forms.items(), key=lambda kv: (kv[1][1], -kv[1][0], kv[0]))[0][0]
        else:
            canonical = e["model"]
        e["key"] = key
        e["canonical"] = canonical
        e["code_str"] = canonical + (f":{'-'.join(e['tokens'])}" if e["tokens"] else "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path(__file__).resolve().parent.parent / "configs")
    parser.add_argument("--check", action="store_true", help="validate only, do not write")
    parser.add_argument("--dump", metavar="PROVIDER", help="print resolved model codes for one provider and exit")
    args = parser.parse_args()

    configs: list[tuple[Path, str, dict]] = []
    for path in sorted(args.configs.glob("*.json")):
        provider = json.loads(path.read_text())
        configs.append((path, provider.get("id", path.stem), provider))

    # Pass 1: decode every id into (model_raw, forced variants); build the raw key set.
    entries = []
    for path, provider, data in configs:
        for model in data.get("models", []):
            mid = model["id"]
            if (provider, mid) in OVERRIDES:
                name, variant = OVERRIDES[(provider, mid)]
                entries.append(
                    {
                        "provider": provider,
                        "mid": mid,
                        "model": name,
                        "tokens": [variant] if variant else [],
                        "forced": [],
                        "override": True,
                    }
                )
                continue
            model, forced, has_org = decode(provider, mid)
            entries.append(
                {
                    "provider": provider,
                    "mid": mid,
                    "model": model,
                    "tokens": [],
                    "forced": forced,
                    "has_org": has_org,
                    "override": False,
                }
            )
    raw_keys = {key_of(e["model"]) for e in entries}

    # Pass 2: strip API date/version suffixes.
    for e in entries:
        if e["override"]:
            continue
        e["model"], _ = strip_dates_and_versions(e["model"], raw_keys)

    # Pass 3: strip embedded hosting prefixes.
    for e in entries:
        if e["override"]:
            continue
        e["model"] = resolve(e["model"], e["has_org"])

    # Pass 4: strip serving suffixes into the variant slot.
    for e in entries:
        if e["override"]:
            continue
        model, tokens = extract_variant(e["model"], raw_keys)
        if e["provider"] == "chutes" and model.lower().endswith("-tee") and not tokens:
            tokens, model = ["tee"], model[: -len("-tee")]
        e["model"], e["tokens"] = model, tokens + e["forced"]

    for e in entries:
        e["model"] = dotted_claude_version(e["model"])

    # Pass 5: canonical casing consensus (tiered: HF > official API > others),
    # then assemble codes. Intra-provider same-code entries are notes: they are
    # the same model offered through different endpoints.
    for _ in range(5):
        casing: dict[str, dict[str, tuple[int, int]]] = {}
        for e in entries:
            form = e["model"]
            weight = WEIGHTS.get(e["provider"], 1)
            tier = 0 if e["provider"] == "huggingface" else 1 if weight >= 45 else 2
            key = key_of(form)
            casing.setdefault(key, {})
            total, min_tier = casing[key].get(form, (0, 2))
            casing[key][form] = (total + weight, min(min_tier, tier))
        compute_codes(entries, casing)

    # Validate + collision check.
    errors: list[str] = []
    notes: list[str] = []
    seen: dict[tuple[str, str], list[str]] = {}
    for e in entries:
        if not RE_MODEL.match(e["canonical"]):
            errors.append(f"{e['provider']}: {e['mid']!r}: bad model id {e['canonical']!r}")
        if e["tokens"] and not RE_VARIANT.match("-".join(e["tokens"])):
            errors.append(f"{e['provider']}: {e['mid']!r}: bad variant {'-'.join(e['tokens'])!r}")
        seen.setdefault((e["provider"], e["code_str"]), []).append(e["mid"])

    for (provider, code), ids in sorted(seen.items()):
        if len(ids) > 1:
            notes.append(f"{provider}: same model offered twice: {code}: {ids}")

    if errors:
        print(f"{len(errors)} problem(s):")
        for err in errors:
            print(f"  - {err}")
        return 1
    if notes:
        print(f"{len(notes)} note(s):")
        for note in notes:
            print(f"  - {note}")

    if args.check:
        print("check ok")
        return 0

    if args.dump:
        for e in entries:
            if e["provider"] == args.dump:
                print(f"  {e['mid']!r:70} -> {e['code_str']}")
        return 0

    for path, provider, data in configs:
        by_mid = {e["mid"]: e["code_str"] for e in entries if e["provider"] == provider}
        rebuilt = []
        for model in data.get("models", []):
            item = {}
            for k, v in model.items():
                if k == "modelCode":
                    continue
                item[k] = v
                if k == "id":
                    item["modelCode"] = by_mid[model["id"]]
            rebuilt.append(item)
        data["models"] = rebuilt
        path.write_text(json.dumps(data, indent=2) + "\n")

    total = len(entries)
    with_variant = sum(1 for e in entries if e["tokens"])
    print(f"wrote modelCode for {total} models ({with_variant} with variant)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
