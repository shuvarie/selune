from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))


def _load_generate():
    path = PYTHON_DIR / "generate.py"
    spec = importlib.util.spec_from_file_location("selune_generate", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class GenerateRegistryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.generate = _load_generate()

    def write_provider(self, configs: Path) -> None:
        provider = {
            "name": "Demo",
            "id": "demo",
            "doc": "https://example.test",
            "models": [
                {
                    "id": "demo-model",
                    "modelCode": "demo/model",
                    "name": "Demo Model",
                    "reasoning": False,
                    "attachment": False,
                    "limit": {"context": 1000, "output": 100},
                    "cost": {},
                }
            ],
        }
        (configs / "demo.json").write_text(json.dumps(provider))

    def test_registry_includes_deploy_tag(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configs = root / "configs"
            configs.mkdir()
            self.write_provider(configs)
            output = root / "providers.json"

            with mock.patch(
                "sys.argv",
                [
                    "generate.py",
                    "--configs",
                    str(configs),
                    "--output",
                    str(output),
                    "--deploy-tag",
                    "deploy-2026121501",
                ],
            ):
                self.assertEqual(self.generate.main(), 0)

            registry = json.loads(output.read_text())
            self.assertEqual(registry["deploy_tag"], "deploy-2026121501")
            self.assertEqual([item["id"] for item in registry["providers"]], ["demo"])

    def test_rejects_invalid_deploy_tag(self) -> None:
        with self.assertRaises(ValueError):
            self.generate.validate_deploy_tag("v0.5.17")

    def test_resolves_deploy_tag_from_environment(self) -> None:
        with mock.patch.dict(
            "os.environ", {"SELUNE_DEPLOY_TAG": "deploy-2026121501"}, clear=True
        ):
            self.assertEqual(
                self.generate.resolve_deploy_tag(), "deploy-2026121501"
            )


if __name__ == "__main__":
    unittest.main()
