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
    def test_fast_suite_uses_default_build_jobs_and_current_packages(self) -> None:
        args = SimpleNamespace(suite="fast")

        commands = WORKSPACE.commands_for(args, "nextest")
        cargo = commands[-1]

        self.assertEqual(cargo[:3], ["cargo", "nextest", "run"])
        self.assertNotIn("-j", cargo)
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
        self.assertEqual(cargo_test[:4], ["cargo", "test", "--lib", "--tests"])
        self.assertNotIn("-j", cargo_test)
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
                    "--no-fail-fast",
                    "--all-features",
                    "-p",
                    "siumai-compat-core",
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
                    "siumai-provider-cohere",
                    "-p",
                    "siumai-provider-audio",
                    "-p",
                    "siumai-providers-compat",
                ]
            ],
        )

    def test_flagship_suite_runs_cargo_test_in_process_parallel_without_thread_cap(
        self,
    ) -> None:
        args = SimpleNamespace(suite="flagship")

        commands = WORKSPACE.commands_for(args, "cargo-test")
        cargo = commands[0]

        self.assertEqual(cargo[:4], ["cargo", "test", "--lib", "--tests"])
        self.assertNotIn("-j", cargo)
        self.assertIn("--no-fail-fast", cargo)
        self.assertIn("--all-features", cargo)
        self.assertNotIn("--test-threads=1", cargo)
        self.assertEqual(
            [cargo[index + 1] for index, value in enumerate(cargo) if value == "-p"],
            [
                "siumai-compat-core",
                "siumai-protocol-openai",
                "siumai-provider-openai",
                "siumai-protocol-anthropic",
                "siumai-provider-anthropic",
                "siumai-provider-bedrock",
                "siumai-protocol-gemini",
                "siumai-provider-gemini",
                "siumai-provider-cohere",
                "siumai-provider-audio",
                "siumai-providers-compat",
            ],
        )

    def test_full_suite_runs_workspace_tests_without_single_job_cap(self) -> None:
        args = SimpleNamespace(suite="full")

        commands = WORKSPACE.commands_for(args, "nextest")

        self.assertEqual(len(commands), 1)
        self.assertNotIn("-j", commands[-1])
        self.assertEqual(
            commands[-1][commands[-1].index("--profile") + 1],
            "ci",
        )
        self.assertIn("--workspace", commands[-1])
        self.assertIn("--all-features", commands[-1])

        cargo_test = WORKSPACE.commands_for(args, "cargo-test")[0]
        self.assertEqual(cargo_test[:4], ["cargo", "test", "--lib", "--tests"])
        self.assertIn("--workspace", cargo_test)
        self.assertIn("--all-features", cargo_test)
        self.assertNotIn("--test-threads=1", cargo_test)

        with_docs = WORKSPACE.commands_for(
            SimpleNamespace(suite="full", with_doctests=True), "cargo-test"
        )
        self.assertEqual(len(with_docs), 2)
        self.assertEqual(
            with_docs[1],
            ["cargo", "test", "--doc", "--workspace", "--all-features", "--no-fail-fast"],
        )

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

        check = ["cargo", "check", "-p", "siumai", "--example"]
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
