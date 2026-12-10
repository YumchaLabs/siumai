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
        help=(
            "Rust test runner for fast, flagship, and full "
            "(default: auto-detect nextest; cargo-test runs --lib --tests in-process in parallel)"
        ),
    )
    parser.add_argument(
        "--with-doctests",
        action="store_true",
        help="also run `cargo test --doc` after the selected unit and integration test suite",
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
    all_features: bool = False,
) -> list[str]:
    package_args = [argument for package in packages for argument in ("-p", package)]
    feature_args = ["--all-features"] if all_features else []
    if runner == "nextest":
        return [
            "cargo",
            "nextest",
            "run",
            "--no-fail-fast",
            *feature_args,
            *package_args,
        ]
    return [
        "cargo",
        "test",
        "--lib",
        "--tests",
        "--no-fail-fast",
        *feature_args,
        *package_args,
    ]


def package_doctest_command(
    packages: tuple[str, ...],
    *,
    all_features: bool = False,
) -> list[str]:
    package_args = [argument for package in packages for argument in ("-p", package)]
    feature_args = ["--all-features"] if all_features else []
    return ["cargo", "test", "--doc", "--no-fail-fast", *feature_args, *package_args]


def workspace_test_command(runner: str) -> list[str]:
    if runner == "nextest":
        return [
            "cargo",
            "nextest",
            "run",
            "--profile",
            "ci",
            "--workspace",
            "--all-features",
            "--no-fail-fast",
        ]
    return [
        "cargo",
        "test",
        "--lib",
        "--tests",
        "--workspace",
        "--all-features",
        "--no-fail-fast",
    ]


def commands_for(args: argparse.Namespace, runner: str) -> list[list[str]]:
    include_doctests = getattr(args, "with_doctests", False)
    if args.suite == "fast":
        commands = [package_test_command(runner, FAST_PACKAGES)]
        if include_doctests:
            commands.append(package_doctest_command(FAST_PACKAGES))
        return commands

    if args.suite == "flagship":
        commands = [package_test_command(runner, FLAGSHIP_PACKAGES, all_features=True)]
        if include_doctests:
            commands.append(package_doctest_command(FLAGSHIP_PACKAGES, all_features=True))
        return commands

    commands = [workspace_test_command(runner)]
    if include_doctests:
        commands.append(["cargo", "test", "--doc", "--workspace", "--all-features", "--no-fail-fast"])
    return commands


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
