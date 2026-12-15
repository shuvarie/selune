from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))

from selune import (
    ModelsDev,
    clean_reasoning_options,
    cost,
    env_guard,
    has_env,
    model,
    reasoning_options,
)
from selune import modelsdev as modelsdev_module
from selune.cli import run as run_command
from selune.provider import write_provider


def _load_command(name: str):
    import importlib.util

    path = PYTHON_DIR / "cmd" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"cmd_{name.replace('-', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class OfflineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(modelsdev_module, "_CACHE", {})
        patcher.start()
        self.addCleanup(patcher.stop)
        env_patcher = mock.patch.dict("os.environ", {"SELUNE_MODELS_DEV": "0"})
        env_patcher.start()
        self.addCleanup(env_patcher.stop)


class ConfigHelpersTest(unittest.TestCase):
    def test_reasoning_options(self) -> None:
        self.assertEqual(reasoning_options(), [])
        self.assertEqual(
            reasoning_options(toggle=True, efforts=["low", "high"]),
            [
                {"type": "toggle"},
                {"type": "effort", "values": ["low", "high"]},
            ],
        )

    def test_cost_omits_missing_fields(self) -> None:
        self.assertEqual(cost(input=1.0, output=2.0), {"input": 1.0, "output": 2.0})
        self.assertEqual(cost(input=0.0, cache_read=0.0), {"input": 0.0, "cache_read": 0.0})

    def test_model_shape(self) -> None:
        entry = model(
            "m-1",
            "Model One",
            reasoning=True,
            options=reasoning_options(toggle=True),
            context=1000,
            output=100,
        )
        self.assertEqual(entry["id"], "m-1")
        self.assertTrue(entry["reasoning"])
        self.assertEqual(entry["limit"], {"context": 1000, "output": 100})
        self.assertEqual(entry["cost"], {})
        self.assertNotIn("reasoning_options", model("m-2", "Model Two"))

    def test_clean_reasoning_options_filters_fields(self) -> None:
        options = clean_reasoning_options(
            [
                {"type": "effort", "values": ["low"], "default": "low"},
                {"type": "toggle"},
                {"type": "budget_tokens", "min": 1024, "extra": True},
                {"values": ["ignored"]},
            ]
        )
        self.assertEqual(
            options,
            [
                {"type": "effort", "values": ["low"]},
                {"type": "toggle"},
                {"type": "budget_tokens", "min": 1024},
            ],
        )

    def test_env_guard_reports_missing_credentials(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(has_env("SELUNE_MISSING_KEY"))
            self.assertEqual(
                env_guard("SELUNE_MISSING_KEY")(),
                "SELUNE_MISSING_KEY is not set",
            )
        with mock.patch.dict("os.environ", {"KEY": "$PLACEHOLDER"}, clear=True):
            self.assertFalse(has_env("KEY"))
            self.assertIsNotNone(env_guard("KEY")())
        with mock.patch.dict("os.environ", {"KEY": "secret"}, clear=True):
            self.assertTrue(has_env("KEY"))
            self.assertIsNone(env_guard("KEY")())


class ModelsDevTest(unittest.TestCase):
    def setUp(self) -> None:
        self._previous = modelsdev_module._CACHE
        modelsdev_module._CACHE = {
            "demo": {
                "models": {
                    "demo-model": {
                        "name": "Demo Model",
                        "attachment": True,
                        "reasoning": True,
                        "reasoning_options": [
                            {"type": "effort", "values": ["low", "high"]}
                        ],
                        "limit": {"context": 1234, "output": 321},
                    }
                }
            }
        }
        self.addCleanup(setattr, modelsdev_module, "_CACHE", self._previous)

    def test_apply_enriches_model(self) -> None:
        catalog = ModelsDev("demo")
        entry = model("demo-model", "raw", context=10, output=5)
        catalog.apply(entry, limit=True)
        self.assertEqual(entry["name"], "Demo Model")
        self.assertTrue(entry["attachment"])
        self.assertTrue(entry["reasoning"])
        self.assertEqual(
            entry["reasoning_options"],
            [{"type": "effort", "values": ["low", "high"]}],
        )
        self.assertEqual(entry["limit"], {"context": 1234, "output": 321})

    def test_unknown_model_is_unchanged(self) -> None:
        catalog = ModelsDev("demo")
        entry = model("other", "Other", context=10, output=5)
        self.assertIs(catalog.apply(entry), entry)


class WriteProviderTest(unittest.TestCase):
    def test_write_assigns_codes_preserves_peaks_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            configs = Path(temporary)
            existing = {
                "name": "Demo",
                "id": "openai",
                "api_endpoint": "https://example.test/v1",
                "type": "openai",
                "doc": "https://example.test",
                "peaks": {
                    "timezone": "UTC",
                    "periods": [{"start": "09:00", "end": "10:00"}],
                },
                "models": [
                    {
                        "id": "gpt-demo",
                        "modelCode": "openai/gpt-demo",
                        "name": "Old Name",
                        "reasoning": False,
                        "attachment": False,
                        "limit": {"context": 100, "output": 10},
                        "cost": {},
                        "peaks": {"periods": [{"start": "00:00", "end": "01:00"}]},
                    }
                ],
            }
            (configs / "openai.json").write_text("{}")
            import json

            (configs / "openai.json").write_text(json.dumps(existing))

            data = {
                "name": "Demo",
                "id": "openai",
                "api_endpoint": "https://example.test/v1",
                "type": "openai",
                "doc": "https://example.test",
                "models": [
                    model("gpt-demo", "New Name", context=200, output=20),
                ],
            }
            path = write_provider(data, configs_dir=configs)
            written = json.loads(path.read_text())

            self.assertEqual(written["peaks"], existing["peaks"])
            self.assertEqual(written["default_large_model_id"], "gpt-demo")
            self.assertEqual(written["default_small_model_id"], "gpt-demo")
            written_model = written["models"][0]
            self.assertEqual(written_model["name"], "New Name")
            self.assertEqual(written_model["modelCode"], "openai/gpt-demo")
            self.assertEqual(
                written_model["peaks"],
                existing["models"][0]["peaks"],
            )
            self.assertEqual(written_model["cost"], {})

    def test_run_skips_without_touching_existing_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            configs = Path(temporary)
            existing = configs / "demo.json"
            existing.write_text('{"id": "demo"}')
            before = existing.read_text()
            fetch = mock.Mock(side_effect=AssertionError("must not fetch"))
            build = mock.Mock(side_effect=AssertionError("must not build"))

            with mock.patch(
                "sys.argv",
                ["demo.py", "--configs", str(configs)],
            ):
                code = run_command(
                    "demo",
                    fetch,
                    build,
                    skip_reason=lambda: "DEMO_KEY is not set",
                )

            self.assertEqual(code, 0)
            self.assertEqual(existing.read_text(), before)
            fetch.assert_not_called()
            build.assert_not_called()


class GeneratorBuildTest(OfflineTestCase):
    def test_hyper_builds_reasoning_and_cost(self) -> None:
        module = _load_command("hyper")
        payload = {
            "data": [
                {
                    "id": "m1",
                    "display_name": "Model One",
                    "context_window": 1000,
                    "max_output_tokens": 100,
                    "capabilities": {"vision": True},
                    "reasoning": {
                        "effort_levels": [
                            {"value": "low", "display": "Low"},
                            {"value": "high", "display": "High"},
                        ]
                    },
                    "pricing": {"input": 1, "output": 2, "cache_hit": 0.1},
                }
            ]
        }
        data = module.build(payload)
        entry = data["models"][0]
        self.assertTrue(entry["reasoning"])
        self.assertTrue(entry["attachment"])
        self.assertEqual(
            entry["reasoning_options"],
            [{"type": "toggle"}, {"type": "effort", "values": ["low", "high"]}],
        )
        self.assertEqual(entry["cost"], {"input": 1, "output": 2, "cache_read": 0.1})

    def test_avian_rounds_prices(self) -> None:
        module = _load_command("avian")
        payload = {
            "data": [
                {
                    "id": "demo/one",
                    "display_name": "One",
                    "context_length": 128000,
                    "max_output": 4096,
                    "reasoning": False,
                    "pricing": {
                        "input_per_million": 0.12755,
                        "output_per_million": 0.5,
                        "cache_read_per_million": 0.0025,
                    },
                }
            ]
        }
        entry = module.build(payload)["models"][0]
        self.assertFalse(entry["reasoning"])
        self.assertNotIn("reasoning_options", entry)
        self.assertEqual(entry["cost"]["input"], 0.12755)
        self.assertEqual(entry["limit"], {"context": 128000, "output": 4096})

    def test_atlascloud_filters_and_applies_discount(self) -> None:
        module = _load_command("atlascloud")
        payload = {
            "data": [
                {
                    "id": "ready",
                    "name": "Ready",
                    "discount_to_user": 0.5,
                    "input_modalities": [
                        {
                            "type": "text",
                            "supported_inputs": {
                                "max_context_length": {"value": 100000}
                            },
                            "pricing": [
                                {"type": "prompt", "cost_usd": "0.000002"},
                                {"type": "cached_prompt", "cost_usd": "0.000001"},
                            ],
                        },
                        {"type": "image"},
                    ],
                    "output_modalities": [
                        {
                            "type": "text",
                            "max_length": {"value": 20000},
                            "supported_parameters": {"tools": {"type": "boolean"}},
                            "pricing": [{"type": "completion", "cost_usd": "0.000004"}],
                        }
                    ],
                },
                {
                    "id": "not-ready",
                    "name": "Not Ready",
                    "is_ready": False,
                    "input_modalities": [],
                    "output_modalities": [],
                },
                {
                    "id": "no-tools",
                    "name": "No Tools",
                    "input_modalities": [
                        {
                            "type": "text",
                            "supported_inputs": {
                                "max_context_length": {"value": 100000}
                            },
                            "pricing": [{"type": "prompt", "cost_usd": "0.000002"}],
                        }
                    ],
                    "output_modalities": [
                        {
                            "type": "text",
                            "supported_parameters": {},
                            "pricing": [{"type": "completion", "cost_usd": "0.000004"}],
                        }
                    ],
                },
            ]
        }
        data = module.build(payload)
        self.assertEqual([item["id"] for item in data["models"]], ["ready"])
        entry = data["models"][0]
        self.assertEqual(entry["cost"]["input"], 1.0)
        self.assertEqual(entry["cost"]["output"], 2.0)
        self.assertEqual(entry["cost"]["cache_read"], 0.5)
        self.assertTrue(entry["attachment"])
        self.assertEqual(entry["limit"], {"context": 100000, "output": 10000})

    def test_opencode_go_skips_free_and_keeps_fields(self) -> None:
        module = _load_command("opencode-go")
        payload = {
            "a": {
                "id": "demo-free",
                "name": "Demo Free",
                "attachment": False,
                "reasoning": False,
                "cost": {"input": 0, "output": 0},
                "limit": {"context": 1000, "output": 100},
            },
            "b": {
                "id": "deepseek-v4-demo",
                "name": "DeepSeek Demo",
                "attachment": True,
                "reasoning": True,
                "cost": {"input": 1.234, "output": 2.345, "cache_read": 0.1},
                "limit": {"context": 100000, "output": 10000},
            },
        }
        data = module.build(payload)
        self.assertEqual([item["id"] for item in data["models"]], ["deepseek-v4-demo"])
        entry = data["models"][0]
        self.assertEqual(entry["cost"]["input"], 1.234)
        self.assertEqual(
            entry["reasoning_options"],
            [{"type": "toggle"}, {"type": "effort", "values": ["low", "high", "max"]}],
        )

    def test_groq_requires_pricing_and_text(self) -> None:
        module = _load_command("groq")
        payload = {
            "data": [
                {
                    "id": "whisper",
                    "name": "Whisper",
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                    "context_window": 100,
                    "max_completion_tokens": 10,
                    "pricing": None,
                    "supported_features": [],
                },
                {
                    "id": "chat",
                    "name": "Chat",
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                    "context_window": 1000,
                    "max_completion_tokens": 100,
                    "pricing": {
                        "prompt": "0.000001",
                        "completion": "0.000002",
                        "input_cache_read": "0.0000005",
                    },
                    "supported_features": ["reasoning"],
                },
            ]
        }
        data = module.build(payload)
        self.assertEqual([item["id"] for item in data["models"]], ["chat"])
        entry = data["models"][0]
        self.assertEqual(entry["cost"], {"input": 1.0, "output": 2.0, "cache_read": 0.5})
        self.assertTrue(entry["attachment"])

    def test_xai_alias_and_pricing(self) -> None:
        module = _load_command("xai")
        payload = {
            "models": [
                {
                    "id": "grok-4.5-full",
                    "aliases": ["grok-4.5"],
                    "input_modalities": ["text", "image"],
                    "prompt_text_token_price": 12500,
                    "completion_text_token_price": 25000,
                    "cached_prompt_text_token_price": 2000,
                },
                {
                    "id": "grok-4.5-multi-agent",
                    "aliases": [],
                    "input_modalities": ["text"],
                    "prompt_text_token_price": 0,
                    "completion_text_token_price": 0,
                    "cached_prompt_text_token_price": 0,
                },
            ]
        }
        data = module.build(payload)
        self.assertEqual([item["id"] for item in data["models"]], ["grok-4.5"])
        entry = data["models"][0]
        self.assertEqual(entry["cost"], {"input": 1.25, "output": 2.5, "cache_read": 0.2})
        self.assertEqual(entry["limit"]["context"], 500000)

    def test_synthetic_overrides_features(self) -> None:
        module = _load_command("synthetic")
        payload = {
            "data": [
                {
                    "id": "hf:Qwen/Qwen3-8B",
                    "name": "Qwen/Qwen3-8B",
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                    "context_length": 100000,
                    "max_output_length": 8000,
                    "pricing": {
                        "prompt": "$0.000001",
                        "completion": "$0.000002",
                        "input_cache_reads": "$0",
                        "input_cache_writes": "$0",
                    },
                    "supported_features": [],
                },
                {
                    "id": "hf:no-tools",
                    "name": "no-tools",
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                    "context_length": 100000,
                    "max_output_length": 8000,
                    "pricing": {},
                    "supported_features": [],
                },
            ]
        }
        data = module.build(payload)
        self.assertEqual([item["id"] for item in data["models"]], ["hf:Qwen/Qwen3-8B"])
        entry = data["models"][0]
        self.assertEqual(entry["name"], "Qwen3 8B")
        self.assertEqual(entry["cost"]["input"], 1.0)
        self.assertEqual(entry["cost"]["output"], 2.0)
        self.assertEqual(entry["limit"]["output"], 4000)

    def test_venice_filters_and_derives_defaults(self) -> None:
        module = _load_command("venice")
        payload = {
            "data": [
                {
                    "id": "cheap",
                    "type": "text",
                    "model_spec": {
                        "offline": False,
                        "beta": False,
                        "name": "Cheap",
                        "availableContextTokens": 100000,
                        "maxCompletionTokens": 1000,
                        "capabilities": {
                            "supportsFunctionCalling": True,
                            "supportsReasoning": False,
                            "supportsVision": False,
                        },
                        "pricing": {
                            "input": {"usd": 1},
                            "output": {"usd": 1},
                        },
                        "constraints": {"temperature": {"default": 0.7}},
                    },
                },
                {
                    "id": "expensive",
                    "type": "text",
                    "model_spec": {
                        "offline": False,
                        "beta": False,
                        "name": "Expensive",
                        "availableContextTokens": 200000,
                        "maxCompletionTokens": 2000,
                        "capabilities": {
                            "supportsFunctionCalling": True,
                            "supportsReasoning": True,
                            "supportsReasoningEffort": True,
                            "supportsVision": True,
                        },
                        "pricing": {
                            "input": {"usd": 10},
                            "output": {"usd": 20},
                            "cache_input": {"usd": 0.5},
                        },
                    },
                },
                {
                    "id": "offline",
                    "type": "text",
                    "model_spec": {
                        "offline": True,
                        "capabilities": {"supportsFunctionCalling": True},
                    },
                },
            ]
        }
        data = module.build(payload)
        self.assertEqual({m["id"] for m in data["models"]}, {"cheap", "expensive"})
        self.assertEqual(data["default_large_model_id"], "expensive")
        self.assertEqual(data["default_small_model_id"], "cheap")
        cheap = next(m for m in data["models"] if m["id"] == "cheap")
        self.assertEqual(cheap["options"], {"temperature": 0.7})
        expensive = next(m for m in data["models"] if m["id"] == "expensive")
        self.assertTrue(expensive["reasoning"])
        self.assertEqual(expensive["cost"]["cache_read"], 0.5)

    def test_vercel_uses_api_reasoning_options(self) -> None:
        module = _load_command("vercel")
        payload = {
            "data": [
                {
                    "id": "demo/model",
                    "type": "language",
                    "name": "Demo",
                    "context_window": 1000,
                    "max_tokens": 100,
                    "tags": ["tool-use", "reasoning", "vision"],
                    "reasoning_options": [{"type": "toggle"}],
                    "pricing": {"input": "0.000001", "output": "0.000002"},
                },
                {
                    "id": "embedding/model",
                    "type": "embedding",
                    "tags": ["tool-use"],
                    "pricing": {},
                },
            ]
        }
        data = module.build(payload)
        self.assertEqual([m["id"] for m in data["models"]], ["demo/model"])
        entry = data["models"][0]
        self.assertEqual(entry["reasoning_options"], [{"type": "toggle"}])
        self.assertEqual(entry["cost"], {"input": 1.0, "output": 2.0})

    def test_copilot_filters_aliases_and_versions(self) -> None:
        module = _load_command("copilot")
        payload = {
            "data": [
                {
                    "id": "alias",
                    "version": "alias-2025-01-01",
                    "name": "Alias",
                    "capabilities": {
                        "limits": {
                            "max_context_window_tokens": 100,
                            "max_output_tokens": 10,
                        },
                        "supports": {"vision": True},
                    },
                },
                {
                    "id": "alias-2025-01-01",
                    "version": "alias-2025-01-01",
                    "name": "Alias Version",
                    "capabilities": {
                        "limits": {
                            "max_context_window_tokens": 100,
                            "max_output_tokens": 10,
                        },
                        "supports": {"vision": True},
                    },
                },
                {
                    "id": "embedding-model",
                    "version": "embedding-model",
                    "name": "Embedding",
                    "capabilities": {
                        "limits": {},
                        "supports": {},
                    },
                },
                {
                    "id": "kept",
                    "version": "kept",
                    "name": "Kept",
                    "capabilities": {
                        "limits": {
                            "max_context_window_tokens": 1000,
                            "max_output_tokens": 100,
                        },
                        "supports": {"vision": False},
                    },
                },
            ]
        }
        data = module.build(payload)
        self.assertEqual([m["id"] for m in data["models"]], ["alias", "kept"])
        self.assertEqual(data["models"][1]["limit"], {"context": 1000, "output": 100})

    def test_huggingface_selects_supported_providers(self) -> None:
        module = _load_command("huggingface")
        payload = {
            "data": [
                {
                    "id": "org/model",
                    "providers": [
                        {
                            "provider": "groq",
                            "status": "live",
                            "context_length": 0,
                            "supports_tools": True,
                            "pricing": {"input": 1, "output": 2},
                        },
                        {
                            "provider": "other",
                            "status": "live",
                            "context_length": 1000,
                            "supports_tools": True,
                        },
                    ],
                }
            ]
        }
        data = module.build(payload)
        self.assertEqual([m["id"] for m in data["models"]], ["org/model:groq"])
        entry = data["models"][0]
        self.assertEqual(entry["cost"], {"input": 1, "output": 2})
        self.assertEqual(entry["limit"]["output"], 250)

    def test_neuralwatt_filters_and_maps_effort(self) -> None:
        module = _load_command("neuralwatt")
        payload = {
            "data": [
                {
                    "id": "glm-5.2",
                    "max_model_len": 100000,
                    "metadata": {
                        "display_name": "GLM 5.2",
                        "capabilities": {
                            "tools": True,
                            "vision": False,
                            "reasoning": True,
                            "reasoning_effort": True,
                        },
                        "pricing": {
                            "input_per_million": 1,
                            "output_per_million": 2,
                            "cached_input_per_million": 0.1,
                        },
                        "limits": {"max_output_tokens": 1000},
                    },
                },
                {
                    "id": "deprecated",
                    "max_model_len": 100000,
                    "metadata": {
                        "deprecated": True,
                        "capabilities": {"tools": True},
                    },
                },
            ]
        }
        data = module.build(payload)
        self.assertEqual([m["id"] for m in data["models"]], ["glm-5.2"])
        entry = data["models"][0]
        self.assertEqual(
            entry["reasoning_options"],
            [
                {"type": "toggle"},
                {"type": "effort", "values": ["minimal", "high", "xhigh"]},
            ],
        )
        self.assertEqual(entry["limit"], {"context": 100000, "output": 1000})


if __name__ == "__main__":
    unittest.main()
