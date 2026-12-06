from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parent.parent / "test-workspace.py"
SPEC = importlib.util.spec_from_file_location("test_workspace", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
WORKSPACE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKSPACE)


class WorkspaceTestRunnerTests(unittest.TestCase):
    def test_fast_suite_uses_serial_cargo_and_current_packages(self) -> None:
        args = SimpleNamespace(suite="fast")

        commands = WORKSPACE.commands_for(args, "nextest")
        cargo = commands[-1]

        self.assertEqual(cargo[:3], ["cargo", "nextest", "run"])
        self.assertIn("-j", cargo)
        self.assertEqual(cargo[cargo.index("-j") + 1], "1")
        for pkg in (
            "siumai-core",
            "siumai-runtime",
            "siumai-macros",
            "siumai-transport",
            "siumai-registry",
            "siumai",
        ):
            self.assertIn(pkg, cargo)

        cargo_test = WORKSPACE.commands_for(args, "cargo-test")[-1]
        self.assertNotIn("--test-threads=1", cargo_test)

    def test_flagship_suite_uses_exact_protocol_provider_packages_with_nextest(
        self,
    ) -> None:
        args = SimpleNamespace(suite="flagship")

        commands = WORKSPACE.commands_for(args, "nextest")

        self.assertEqual(
            commands,
            [
                [
                    "cargo",
                    "nextest",
                    "run",
                    "-j",
                    "1",
                    "--no-fail-fast",
                    "-p",
                    "siumai-protocol-openai",
                    "-p",
                    "siumai-provider-openai",
                    "-p",
                    "siumai-protocol-anthropic",
                    "-p",
                    "siumai-provider-anthropic",
                    "-p",
                    "siumai-provider-bedrock",
                    "-p",
                    "siumai-protocol-gemini",
                    "-p",
                    "siumai-provider-gemini",
                    "-p",
                    "siumai-providers-compat",
                ]
            ],
        )

    def test_flagship_suite_keeps_cargo_test_single_threaded(self) -> None:
        args = SimpleNamespace(suite="flagship")

        commands = WORKSPACE.commands_for(args, "cargo-test")
        cargo = commands[0]

        self.assertEqual(cargo[:4], ["cargo", "test", "-j", "1"])
        self.assertIn("--no-fail-fast", cargo)
        self.assertEqual(cargo[-2:], ["--", "--test-threads=1"])
        self.assertEqual(
            [cargo[index + 1] for index, value in enumerate(cargo) if value == "-p"],
            [
                "siumai-protocol-openai",
                "siumai-provider-openai",
                "siumai-protocol-anthropic",
                "siumai-provider-anthropic",
                "siumai-provider-bedrock",
                "siumai-protocol-gemini",
                "siumai-provider-gemini",
                "siumai-providers-compat",
            ],
        )

    def test_full_suite_runs_only_serial_workspace_tests(self) -> None:
        args = SimpleNamespace(suite="full")

        commands = WORKSPACE.commands_for(args, "nextest")

        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[-1][commands[-1].index("-j") + 1], "1")
        self.assertEqual(
            commands[-1][commands[-1].index("--profile") + 1],
            "ci",
        )
        self.assertIn("--workspace", commands[-1])
        self.assertIn("--all-features", commands[-1])

    def test_facade_examples_use_only_the_features_declared_by_cargo(self) -> None:
        metadata = {
            "packages": [
                {"name": "other", "targets": [{"name": "other_demo", "kind": ["example"]}]},
                {
                    "name": "siumai",
                    "targets": [
                        {"name": "siumai", "kind": ["lib"]},
                        {
                            "name": "vertex_gemini",
                            "kind": ["example"],
                            "required-features": ["google-vertex-gemini", "runtime"],
                        },
                        {"name": "no_features", "kind": ["example"]},
                    ],
                },
            ],
        }
        with patch.object(
            WORKSPACE.subprocess, "check_output", return_value=json.dumps(metadata)
        ):
            commands = WORKSPACE.facade_example_commands()

        check = ["cargo", "check", "-j", "1", "-p", "siumai", "--example"]
        self.assertEqual(
            commands,
            [
                check
                + [
                    "vertex_gemini",
                    "--no-default-features",
                    "--features",
                    "google-vertex-gemini,runtime",
                ],
                check + ["no_features", "--no-default-features"],
            ],
        )


if __name__ == "__main__":
    unittest.main()
