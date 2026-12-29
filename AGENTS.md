# AGENTS.md

`selune` is a Rust crate that models AI providers and models in the
Catwalk provider format (https://github.com/charmbracelet/catwalk) with
model configs in OpenCode's schema (https://models.opencode.ai/api.json). It
ships a small embedded catalog plus a client that fetches a hosted catalog
JSON. This file orients AI agents (and humans) to the layout and conventions.

## What this crate is

- **Types** (`src/types.rs`) — the wire contract, mirroring OpenCode's model
  schema (see https://models.opencode.ai/api.json) plus Catwalk's `Provider`
  wrapper: `Provider`, `Model`, `ModelLimit`, `ModelCost`, `ReasoningOption`,
  `ModelOptions`, `ProviderType`, `Dialect`, the `InferenceProvider` id wrapper,
  `Peaks`/`PeakPeriod`/`PeakExemption`/`TimeOfDay`, `Catalog`, and
  `ModelCode`/`ModelCodeError`. Field names are snake_case and match the JSON
  exactly, so serde needs no per-field renames — except `modelCode` (see
  Model codes below).
- **Client** (`src/client.rs`) — a blocking HTTP client that fetches
  `/providers.json` from a base URL and decodes the registry into `Catalog`
  (`deploy_tag` plus `providers`). The base URL is a **placeholder**
  (`DEFAULT_URL`); the user hosts the configs themselves and points the client
  at them via the `CATALOG_URL` env var or `Client::new_with_url`.
- **Embedded catalog** (`src/embedded.rs`) — the sample provider configs in
  `configs/*.json` compiled in via `include_str!`, exposed as `embedded::all()`.
- **Python generator** (`python/generate.py`) — reads `configs/*.json`,
  validates each model's `modelCode`, and emits a combined `catalog.json`
  (`{"deploy_tag": "deploy-YYYYMMDDNN", "providers": [...]}`) that the user
  hosts. The deploy tag comes from `--deploy-tag`, `SELUNE_DEPLOY_TAG`,
  `GITHUB_REF_NAME`, or the checked-out Git repository. This is the artifact
  the Rust client fetches.
- **Model code population** (`python/model_codes.py`) — derives and writes the
  `modelCode` field on every model in `configs/*.json`, with `--check` (validate
  only), `--dump <provider>` (preview), and prefix/family/override tables for
  ambiguous ids.
- **Provider generators** (`python/cmd/*.py`, helpers in `python/selune/`) —
  one Python command per upstream API, modeled after Catwalk's `cmd/*` Go
  programs. Each fetches the provider API, builds OpenCode-schema models (with
  models.dev enrichment where available), preserves repository-managed fields
  such as `peaks`, assigns `modelCode` via the same rules as
  `python/model_codes.py`, validates the result with `python/generate.py`, and
  writes `configs/<id>.json`. `python/cmd/format.py` canonicalizes config JSON;
  `python/cmd/all.py` runs every generator followed by format, model codes, and
  validation.
- **CI** (`.github/workflows/`) — `ci.yml` runs Python tests/config checks and
  Rust fmt/clippy/test; `sync.yml` runs every generator on a 6-hour schedule
  (and on manual dispatch) and opens a pull request with updated configs;
  `tag.yml` tags commits merged into `main` whose subject starts with
  `chore(registry)`, `feat(registry)`, or `fix(registry)` as `deploy-YYYYMMDDNN`
  (UTC date plus that day's sequence number) and dispatches `deploy.yml`;
  `deploy.yml` publishes the generated catalog.

## Conventions

- **Standalone crate.** `Cargo.toml` declares an empty `[workspace]` table and
  explicit package metadata so it builds on its own and can be split into its
  own repo. Do not add it to the parent workspace's `members`.
- **OpenCode parity.** Keep the model JSON shape and field names identical to
  OpenCode's model schema so configs are interchangeable. `Provider`-level
  fields follow Catwalk. When OpenCode adds a model field, mirror it here.
- **Serde cases.** Struct fields are snake_case and match JSON directly. The
  `ProviderType` and `Dialect` enums use `#[serde(rename_all = "kebab-case")]`
  with variants named so kebab-case yields the exact wire strings (`Openai` →
  `openai`, `OpenaiCompat` → `openai-compat`, `Openrouter` → `openrouter`,
  `Zai` → `zai`). Prefer `rename_all` over per-field `#[serde(rename = ...)]`.
- **Dialects.** A provider's `type` is the wire protocol kind. Vendor flavors
  that are really dialects of the OpenAI-compatible API (DeepSeek, Groq, Z.ai,
  ...) are not `ProviderType` variants: those providers keep
  `"type": "openai-compat"` and carry the vendor on `dialect` (the `Dialect`
  enum, Selune extension — Catwalk models them as separate kinds). Absent
  `dialect` means the base OpenAI dialect; `dialect` must only appear on
  `openai-compat` providers.
- **Model codes.** Every model carries a required `modelCode` string
  (`model` or `model:variant`) identifying the same model across providers. The
  model id is kebab-case, case sensitive, dots allowed; the optional variant is
  a lowercase serving qualifier (`fast`, `free`, `high`, `256k`, ...). The Rust
  field is `model_code: ModelCode` with `#[serde(rename = "modelCode")]` — the
  one deliberate camelCase exception. Derive new codes with
  `python3 python/model_codes.py` and regenerate `catalog.json` afterwards.
- **Peaks.** `peaks` on `Provider` applies to every model; `peaks` on a `Model`
  replaces the provider-wide schedule entirely, timezone included. `timezone`
  is the IANA zone (`chrono_tz::Tz`, e.g. `Asia/Shanghai`) in which the whole
  schedule is evaluated; it defaults to `UTC` and is omitted from JSON when
  UTC. `periods` lists peak windows as `HH:MM` `TimeOfDay`s in that zone:
  `start` is inclusive, `end` is exclusive, and `end < start` wraps past
  midnight. Zero-length windows are rejected at parse time. `exempt` lists the
  days without peak/off-peak pricing: `weekends`, `holidays-cn`, `holidays-us`
  (`PeakExemption`, kebab-case). Weekdays, holidays and windows all resolve in
  the schedule's zone, so holiday dates match the provider's civil calendar
  and DST is honored. Chinese and US holidays come from the `holidays2` crate
  (2001–2030; other years are non-holidays). An explicit empty `periods` list
  on a model opts it out of the provider-wide schedule.
- **Deploy tags.** Registry JSON carries the Git deployment tag
  (`deploy-YYYYMMDDNN`, e.g. `deploy-2026121501`) at top level as `deploy_tag`.
  It identifies the registry data version so consumers such as Shuvarie can
  tell whether a newer registry is available.
- **Optional fields** use `Option<T>` with `#[serde(default, skip_serializing_if = "Option::is_none")]`; collections use `#[serde(default, skip_serializing_if = "Vec::is_empty")]`.
- **Errors**: `thiserror` enum (`ClientError`). Box large variants (e.g.
  `reqwest::Error`) to keep the error type small.
- **Comments**: do not add comments unless requested.
- **Formatting/lint**: `cargo fmt` and `cargo clippy --all-targets` must pass.
- **Testing**: When creating test cases, make sure they're reliably reproducible and able to represent typical use cases or edge cases. Update or delete stale test cases after updating the logic if necessary. Do not test configs using hard-coded data.

## Build & test

```sh
cargo build
cargo test
cargo clippy --all-targets
cargo fmt --check
python3 -m unittest discover -s python/tests
python3 python/model_codes.py --check
python3 python/generate.py --output ./dist/providers.json
```

## Generating configs

Run a single provider generator (pass `--dry-run` to inspect its output without
writing, or `--configs <dir>` to target another config directory):

```sh
python3 python/cmd/openrouter.py
python3 python/cmd/hyper.py --dry-run
```

Run the whole generated set and refresh derived artifacts:

```sh
python3 python/cmd/all.py
python3 python/cmd/format.py
python3 python/model_codes.py
python3 python/generate.py
```

Generators that need credentials read them from the environment (see the
corresponding `python/cmd/<id>.py` and `.github/workflows/sync.yml`). When a
required credential is missing, the generator skips itself and leaves the
existing `configs/<id>.json` untouched, so those configs can be maintained by
hand as a fallback. If models.dev is unreachable, enrichment is skipped and
the command falls back to the upstream API data; set `SELUNE_MODELS_DEV=0` to
disable it explicitly.

## Adding a provider config

1. If the provider has an upstream models API, add a generator command at
   `python/cmd/<id>.py` (use an existing command and `python/selune/` helpers as
   a template) and add it to `.github/workflows/sync.yml` and
   `python/cmd/all.py`. Otherwise add `configs/<id>.json` by hand in OpenCode
   model format (Catwalk provider wrapper, see `configs/anthropic.json`).
2. Run `python3 python/cmd/<id>.py` (or `python3 python/model_codes.py`) so every
   model gets a `modelCode`; ambiguous ids are handled in the family/override
   tables in `python/model_codes.py`.
3. Add the config to `src/embedded.rs` (`include_str!` + the `all()` array).
4. Add a test in `src/tests.rs` or `python/tests/` if it exercises new behavior.
5. Regenerate the hosted artifact: `python3 python/generate.py`.

## Hosting

The user hosts the generated `catalog.json` themselves. The Rust client's
`DEFAULT_URL` is a placeholder; point it at the real URL (or set `CATALOG_URL`)
once hosting is in place.
