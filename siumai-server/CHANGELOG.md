# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-server-v0.13.0...siumai-server-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-server-v0.12.6...siumai-server-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-server-v0.12.5...siumai-server-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.4](https://github.com/YumchaLabs/siumai/compare/siumai-server-v0.12.3...siumai-server-v0.12.4) - 2026-12-19

### Fixed

- *(runtime,server,core)* align streaming refusal, UI resume, repair history, and batch contracts ([#47](https://github.com/YumchaLabs/siumai/pull/47))

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/siumai-server-v0.12.0...siumai-server-v0.12.1) - 2026-12-12

### Other

- *(server)* align OpenAI Chat SSE unavailable error expectation

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-server-v0.11.0...siumai-server-v0.12.0) - 2026-12-10

### Fixed

- *(test)* resolve final 3-lane audit findings in mocks, transport, and fixtures
- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers
- resolve final v0.12 audit findings across core, runtime, server, and transport

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(server)* [**breaking**] unify RunStream UI projection, add AI SDK v7.1.4 chunks, pre-allocation bounded framing, and BoundedJson extractor
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits
- *(v0.12)* bump workspace to 0.12.0, upgrade deps, split server-ui, and fix P1 MCP/UI bugs

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add bidirectional model protocol gateway adapters (inbound decode, JSON, SSE, and Axum helpers) for OpenAI Chat Completions (`openai-sse`), OpenAI Responses (`openai-responses-sse`), Anthropic Messages (`anthropic-sse`, `Strict` and `CrossProtocol`), and Gemini GenerateContent (`gemini-sse`).
- Add Vercel AI SDK UI Message Stream Protocol v1 (`ui-stream`) with bidirectional tool approval chunks (`tool-approval-request`, `tool-approval-response`, `abort`) and `extract_ui_approval_decisions`.

### Changed

- Anthropic Messages projections require known input and output usage and reject unsigned reasoning. The framework-independent JSON encoder enforces the default 8 MiB encoded response limit.
- UI run projections issue opaque approval IDs. Hosts should persist each ID with its pending run, step, and frozen tool call, then verify that association on resume. Cancellation emits a UI Stream v1 `abort` chunk.

### Fixed

- UI tool denials carry the complete approval lifecycle. History conversion pairs denied calls with a public denial result and skips pending approval requests.
- UI run projections bound tool input per step and reconcile terminal content and tool results in response order.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Changed

- Update workspace dependency versions for beta.12; server projections and trust boundaries are unchanged.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-server-v0.11.0-beta.10...siumai-server-v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* expose direct transport configuration
- add one-shot call deadlines and retry caps
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(review)* harden facade convergence contracts

### Other

- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- *(runtime)* [**breaking**] deepen durable state ownership

### Changed

- *(gateway)* [**breaking**] replace deferred correlation identifiers and terminal deferred details
  in ordinary JSON projections with bounded aggregate counts.

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-server-v0.11.0-beta.9...siumai-server-v0.11.0-beta.10) - 2026-08-13

### Added

- *(siumai)* expose OpenAI Responses WebSocket surface
- *(provider)* [**breaking**] deepen xAI and Groq media surfaces
- *(provider)* [**breaking**] expand Deepgram and ElevenLabs audio families
- *(provider)* [**breaking**] deepen MiniMax portable and voice surfaces
- *(provider)* [**breaking**] deepen Kimi and ARK surfaces
- *(provider)* [**breaking**] expand flagship and Chinese surfaces
- *(openai)* [**breaking**] add portable families and native resources
- *(gemini)* [**breaking**] add provider-owned product surfaces
- *(gemini)* [**breaking**] add faithful Interactions language
- *(core)* [**breaking**] enforce canonical language replay semantics
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(integrations)* [**breaking**] add bounded MCP and server gateways
- *(openai)* add provider-faithful Responses and Realtime runtime
- *(openai)* ws connection aging
- *(openai)* remote cancel for websocket session
- *(openai)* add WebSocket mode for responses streaming
- clean codes, do some refactor
- improve middleware and support mcp integration in siumai-extras
- improve orchestrator and rework examples
- use workspace, extract siumai-extras crate, fix bugs
- unified methods on ChatCapability. improve structured out parity
- support telemetry
- add registry. middleware and orchestrator, support json schema
- support http interceptor, add fixture tests, fix streaming and response api, add examples
- support vertex and improve auth
- support parameters mapping and add before send, add tests
- new retry api, clean codes. version v0.10.3
- unified HTTP client across providers
- completely refactored OpenAI-compatible provider system with centralized configuration through unified registry system. Update to v0.10.0
- added type-safe embedding configuration options for each provider (GeminiEmbeddingOptions with task types, OpenAiEmbeddingOptions with custom dimensions, OllamaEmbeddingOptions with model parameters) through extension traits, enabling optimized embeddings while maintaining unified interface
- add basic openai image generation support. add siliconflow rerank support #3 , fix #4
- All client types, builders, and configuration structs now implement `Clone` for seamless concurrent usage and multi-threading scenarios
- add provider feature flags
- add send sync support to request builder
- more model constants and cleanup
- ollama support thinking and streaming
- add real llm integration test
- support embedding
- support embed
- support openai response api
- ollama support thinking
- re-work examples, improve interface, support ollama, add ci
- support ollama
- implement anthropic and openai providers
- init project

### Fixed

- fix clippy and modify changelog
- modify readme
- fix clippy and tests
- fixe SiumaiBuilder to allow Ollama provider creation without API key, as Ollama doesn't require authentication, update to v0.9.0

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- close validation ownership migration
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- *(release)* prepare v0.11.0-beta.8
- converge provider boundary architecture
- *(examples)* move extras example index
- *(examples)* tighten example guidance
- clean stale refactor docs
- add beta 7 migration guidance
- prepare beta release notes
- update stream examples for typed events
- *(refactor)* finalize fearless refactor policies and release gate
- clarify builder as compat
- *(examples)* migrate to family APIs
- *(examples)* config-first openai-compatible vendors
- align migration and websocket examples
- beta.6 recommended usage
- add beta.6 migration guide
- align docs with family APIs
- *(examples)* switch to family APIs
- *(openai)* document responses default and ws constraints
- Merge branch 'refactor'
- reorganize docs structure
- *(examples)* migrate provider_ext paths after scoping
- [**breaking**] split provider crates and extract openai-compatible base
- *(alpha.5)* provider-owned standards and extensions
- split library into modules
- clean codes, improve
- clean codes, improve
- clean codes, improve orchestrator
- refactor http config
- optimize code file structure
- remove old http mod
- remove provider model, restructure codes
- clean codes, remove provider specific streaming struct since we have executors
- continue to split codes and add tests
- refactor using transformer
- go on refactor adapter architecture
- fix doc
- simplify model constants and cleanup architecture
- prepare for v0.8.0
- prepare for v0.7.0
- separate type file
- release v0.4.0
- change interface
