# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-transport-v0.13.0...siumai-transport-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-transport-v0.12.6...siumai-transport-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-transport-v0.12.2...siumai-transport-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-transport-v0.11.0...siumai-transport-v0.12.0) - 2026-12-10

### Fixed

- *(test)* resolve final 3-lane audit findings in mocks, transport, and fixtures
- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers
- resolve final v0.12 audit findings across core, runtime, server, and transport

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- speed up slow tests and enable parallel in-process cargo-test runner
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(transport,registry)* [**breaking**] add aggregate buffer cap, TrustedHttpClient, Retry-After parser, and ImageEdit/Video routes

### Security

- *(auth)* zeroize temporary secret buffers and mark auth headers sensitive

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add `HttpClientTlsConfig` (`with_tls_config`) for custom TLS roots, client identity, and pool settings while preserving DNS, redirect, and retry guards.
- Add `EndpointConfig::public_or_loopback` covering all loopback ranges (`127.0.0.0/8`, `::1`, `localhost`).

### Changed

- [**breaking**] Default `HttpTransportRoute` to `SystemProxy` (honoring `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`/`NO_PROXY` with CGI `REQUEST_METHOD` httpoxy guard, IPv6 `NO_PROXY` matching, and guarded direct fallback); use `ProviderHttpTransportSettings::strict_direct()` for strict `Direct` networking.
- [**breaking**] Gate `tokio-tungstenite` behind the additive `websocket` feature and reject unmanaged `with_custom_client(...)` under `Direct` or `TrustedConnect`.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Added

- Add `EndpointConfig::custom` and `EndpointPolicy::TrustedCustom` for explicitly trusted HTTP(S) provider origins. Preserve separate resource/proxy authorization, exact credential audiences, request confinement, redirect rejection, retries, and bounds.

### Fixed

- Reject ambiguous request targets, enforce configured base paths, and resolve relative call deadlines at the transport boundary.
- Update shared HTTP, TLS, and async-runtime dependency selections to patched releases. Experimental WebSocket dependency logging and split socket limitations remain documented in the repository release notes.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-transport-v0.11.0-beta.10...siumai-transport-v0.11.0-beta.11) - 2026-10-13

### Added

- *(mcp)* support trusted HTTP routing
- *(transport)* add trusted CONNECT routing
- *(facade)* expose direct transport configuration
- add one-shot call deadlines and retry caps
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(review)* harden facade convergence contracts
- *(transport)* close route authority review gaps
- *(mcp)* [**breaking**] bound transport and prevent hidden replay

### Other

- align architecture records after deepening
- *(transport)* centralize compatible source resolution
- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- *(transport)* centralize provider HTTP settings
- *(options)* [**breaking**] narrow raw provider authority

### Added

- *(transport)* Add the experimental provider-author `ProviderTransportSource` seam for
  configured-versus-prebuilt transport resolution. The seam keeps settings conflict ordering and
  typed endpoint/policy compatibility in transport while leaving credentials, profiles, retry
  declarations, and provider error mapping with compatibility engines.

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-transport-v0.11.0-beta.9...siumai-transport-v0.11.0-beta.10) - 2026-08-13

### Added

- *(siumai)* expose OpenAI Responses WebSocket surface
- *(transport)* add exact RFC 6598 endpoint grant
- *(provider)* [**breaking**] deepen xAI and Groq media surfaces
- *(provider)* [**breaking**] expand Deepgram and ElevenLabs audio families
- *(provider)* [**breaking**] deepen MiniMax portable and voice surfaces
- *(provider)* [**breaking**] deepen Kimi and ARK surfaces
- *(provider)* [**breaking**] expand flagship and Chinese surfaces
- *(openai)* [**breaking**] add portable families and native resources
- *(gemini)* [**breaking**] add provider-owned product surfaces
- *(gemini)* [**breaking**] add faithful Interactions language
- *(core)* [**breaking**] enforce typed stream settlement
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(openai)* add provider-faithful Responses and Realtime runtime
- [**breaking**] establish provider-faithful family surface
- *(transport)* add bounded replay-safe provider transport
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

- *(transport)* require scoped local network grants
- *(transport)* version auth refresh and retry classification
- *(transport)* bound resource lifecycles and diagnostics
- *(transport)* share persistent SSE event IDs
- fix clippy and modify changelog
- modify readme
- fix clippy and tests
- fixe SiumaiBuilder to allow Ollama provider creation without API key, as Ollama doesn't require authentication, update to v0.9.0

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- *(openai)* [**breaking**] remove invented request validation
- close validation ownership migration
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- *(transport)* make WebSocket sessions concurrently terminal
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
