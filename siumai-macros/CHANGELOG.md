# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `#[tool]` preserves the annotated function. Register `<name>_tool` or call `<name>_tool(state)` to construct a tool. Use `factory = "..."` to choose a different factory name.

### Added

- Typed recoverable and fatal errors, per-call approval predicates, model output mapping, binding metadata, and live tool progress.

## [0.11.0] - 2026-12-07

### Added

- Initial release of `siumai-macros` providing `#[siumai::tool]` for strongly-typed sync, async, and `blocking` tools with `#[state]` host dependency injection, `revision` fingerprinting, automatic Draft 2020-12 JSON Schema generation, and compile-time rejection of `unsafe fn` (built on `syn` 3.0).
