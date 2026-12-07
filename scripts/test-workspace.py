#!/usr/bin/env python3
"""Run local Siumai test suites and check facade examples serially."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FAST_PACKAGES = (
    "siumai-core",
    "siumai-runtime",
    "siumai-macros",
    "siumai-transport",
    "siumai-registry",
    "siumai",
)
FLAGSHIP_PACKAGES = (
    "siumai-protocol-openai",
    "siumai-provider-openai",
    "siumai-protocol-anthropic",
    "siumai-provider-anthropic",
    "siumai-provider-bedrock",
    "siumai-protocol-gemini",
    "siumai-provider-gemini",
    "siumai-providers-compat",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline Siumai tests or check facade examples one at a time."
    )
    parser.add_argument(
        "suite",
        choices=("fast", "flagship", "full", "examples"),
        help="examples checks each facade example with only its Cargo required features",
    )
    parser.add_argument(
        "--runner",
        choices=("auto", "nextest", "cargo-test"),
        default="auto",
        help="Rust test runner for fast, flagship, and full (default: auto-detect nextest)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print test or check commands without executing them",
    )
    return parser.parse_args()


def has_nextest() -> bool:
    result = subprocess.run(
        ["cargo", "nextest", "--version"],
        cwd=REPO_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def resolve_runner(requested: str) -> str:
    if requested == "auto":
        return "nextest" if has_nextest() else "cargo-test"
    return requested


def package_test_command(
    runner: str,
    packages: tuple[str, ...],
    *,
    single_threaded_tests: bool = False,
) -> list[str]:
    package_args = [argument for package in packages for argument in ("-p", package)]
    if runner == "nextest":
        return [
            "cargo",
            "nextest",
            "run",
            "-j",
            "1",
            "--no-fail-fast",
            *package_args,
        ]
    command = [
        "cargo",
        "test",
        "-j",
        "1",
        "--no-fail-fast",
        *package_args,
    ]
    if single_threaded_tests:
        command.extend(("--", "--test-threads=1"))
    return command


def workspace_test_command(runner: str) -> list[str]:
    if runner == "nextest":
        return [
            "cargo",
            "nextest",
            "run",
            "--profile",
            "ci",
            "-j",
            "1",
            "--workspace",
            "--all-features",
            "--no-fail-fast",
        ]
    return [
        "cargo",
        "test",
        "-j",
        "1",
        "--workspace",
        "--all-features",
        "--no-fail-fast",
        "--",
        "--test-threads=1",
    ]


def commands_for(args: argparse.Namespace, runner: str) -> list[list[str]]:
    if args.suite == "fast":
        return [package_test_command(runner, FAST_PACKAGES)]

    if args.suite == "flagship":
        return [
            package_test_command(
                runner,
                FLAGSHIP_PACKAGES,
                single_threaded_tests=True,
            )
        ]

    return [workspace_test_command(runner)]


def facade_example_commands() -> list[list[str]]:
    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"],
            cwd=REPO_ROOT,
        )
    )
    facade = next(package for package in metadata["packages"] if package["name"] == "siumai")
    commands = []
    for target in facade["targets"]:
        if "example" not in target["kind"]:
            continue
        command = [
            "cargo",
            "check",
            "-j",
            "1",
            "-p",
            "siumai",
            "--example",
            target["name"],
            "--no-default-features",
        ]
        features = target.get("required-features", [])
        if features:
            command.extend(("--features", ",".join(features)))
        commands.append(command)
    return commands


def run_commands(commands: list[list[str]], dry_run: bool) -> int:
    for command in commands:
        print(f"[test-workspace] {subprocess.list2cmdline(command)}", flush=True)
        if dry_run:
            continue
        result = subprocess.run(command, cwd=REPO_ROOT, check=False)
        if result.returncode != 0:
            return result.returncode
    print("[test-workspace] OK")
    return 0


def main() -> int:
    args = parse_args()
    if args.suite == "examples":
        print("[test-workspace] suite=examples", flush=True)
        return run_commands(facade_example_commands(), args.dry_run)
    runner = resolve_runner(args.runner)
    print(f"[test-workspace] suite={args.suite} runner={runner}", flush=True)
    return run_commands(commands_for(args, runner), args.dry_run)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as error:
        print(f"[test-workspace] missing executable: {error.filename}", file=sys.stderr)
        raise SystemExit(127) from error
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
