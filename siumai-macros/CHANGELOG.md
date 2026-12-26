# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-macros-v0.13.0...siumai-macros-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-macros-v0.12.6...siumai-macros-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-macros-v0.11.0...siumai-macros-v0.12.0) - 2026-12-10

### Fixed

- resolve round-3 four-lane audit findings across workspace

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(runtime,macros)* [**breaking**] unify single RunEngine, RunOutcome, RunStream, history compaction, and callable #[tool] macro
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

### Changed

- `#[tool]` preserves the annotated function. Register `<name>_tool` or call `<name>_tool(state)` to construct a tool. Use `factory = "..."` to choose a different factory name.

### Added

- Typed recoverable and fatal errors, per-call approval predicates, model output mapping, binding metadata, and live tool progress.

## [0.11.0] - 2026-12-07

### Added

- Initial release of `siumai-macros` providing `#[siumai::tool]` for strongly-typed sync, async, and `blocking` tools with `#[state]` host dependency injection, `revision` fingerprinting, automatic Draft 2020-12 JSON Schema generation, and compile-time rejection of `unsafe fn` (built on `syn` 3.0).
