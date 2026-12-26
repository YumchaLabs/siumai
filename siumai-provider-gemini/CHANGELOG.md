# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.13.0...siumai-provider-gemini-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.12.6...siumai-provider-gemini-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.5](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.12.4...siumai-provider-gemini-v0.12.5) - 2026-12-21

### Added

- *(providers)* refresh model advisories, media controls, and stream metadata ([#49](https://github.com/YumchaLabs/siumai/pull/49))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.12.2...siumai-provider-gemini-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.2](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.12.1...siumai-provider-gemini-v0.12.2) - 2026-12-16

### Added

- List and retrieve Gemini Developer API models through `GeminiProvider::models()` and
  paginate the remote catalog through `RemoteModelCatalog` ([#43](https://github.com/YumchaLabs/siumai/pull/43)).

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.12.0...siumai-provider-gemini-v0.12.1) - 2026-12-12

### Fixed

- *(gemini)* harden partial settlement, builtin delta merge, and MCP backfill
- *(gemini)* preserve built-in step metadata in interactions streaming and replay

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.11.0...siumai-provider-gemini-v0.12.0) - 2026-12-10

### Added

- *(providers)* add Gemini Interactions/Veo/Nano Banana 3, Cohere transcription/multimodal/logprobs, Anthropic usage iterations, and Dec 2026 catalogs

### Fixed

- *(test)* resolve final 3-lane audit findings in mocks, transport, and fixtures
- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

### Security

- *(auth)* zeroize temporary secret buffers and mark auth headers sensitive

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add native Google Vertex AI Gemini support behind the additive `vertex` feature (Standard regional/`global` endpoints with OAuth 2.0 / `VertexGeminiTokenSource`, Express mode with API key, Vertex `:predict` embeddings and Imagen).
- Add `GeminiCachedContents` context-caching resource (`v1beta/cachedContents`), extended Interactions and GenerateContent options/hosted tools, Gemini 3.8 TTS WAV/PCM support, and refreshed dated model advisories.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Changed

- Add dated model hints and lifecycle corrections without widening stable-v1 support claims or changing the verified speech output contract.

### Fixed

- Inherit thought-signature, cache-usage, and future Interactions event fixes from the shared codec.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.11.0-beta.10...siumai-provider-gemini-v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* expose direct transport configuration
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(gemini)* satisfy clippy in transport observer test
- *(review)* harden facade convergence contracts

### Other

- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- simplify transport settings ownership
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- *(providers)* adopt shared HTTP transport settings
- *(providers)* [**breaking**] remove volatile model eligibility gates

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.11.0-beta.9...siumai-provider-gemini-v0.11.0-beta.10) - 2026-08-13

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
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(gemini)* [**breaking**] refresh current model policies
- *(openai)* add provider-faithful Responses and Realtime runtime
- [**breaking**] establish provider-faithful family surface

### Fixed

- *(gemini)* avoid guessed tool capability warnings

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- close validation ownership migration
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(options)* [**breaking**] replace origin layers with exact patches
- *(core)* [**breaking**] remove runtime model policy
- *(core)* [**breaking**] bind provider options to configured instances
- align beta.9 migration and downstream handoff
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- establish Siumai Next architecture baseline

### Changed

- Replaced the image-shaped `GoogleImage*` public API with product-level `Gemini*` types without
  compatibility aliases.
- Moved stable-v1 Interactions image wire mapping into `siumai-protocol-gemini` and made endpoint
  provenance independent from caller-supplied transport policy labels.
- Made `GeminiProvider` the product-level owner for Interactions language, portable text embedding,
  buffered speech, Files, and typed Veo jobs, while keeping unsupported product areas explicitly
  provider-owned or deferred.

### Added

- Added stable-v1 Interactions language and typed portable family registrations for the implemented
  embedding, image, and speech slices.
- Added bounded provider-owned Files and Veo submit/status clients with open model identifiers and
  no SDK-maintained region or availability catalog.

## [0.11.0-beta.9](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.11.0-beta.8...siumai-provider-gemini-v0.11.0-beta.9) - 2026-05-27

### Fixed

- clean ci all-features failures

### Other

- refresh provider model catalogs
- move gemini provider metadata into protocol crate
- harden clean architecture boundaries
- Merge branch 'main' of https://github.com/YumchaLabs/siumai
- isolate provider-owned response adapters
- deepen provider and bridge module boundaries

### Changed

- Re-export Gemini typed provider metadata from `siumai-protocol-gemini` so the provider crate no
  longer owns GenerateContent response metadata shapes.

## [0.11.0-beta.8](https://github.com/YumchaLabs/siumai/compare/siumai-provider-gemini-v0.11.0-beta.7...siumai-provider-gemini-v0.11.0-beta.8) - 2026-05-18

### Added

- reconnect google interactions streams
- stream google interactions events
- execute google interactions non-stream requests
- parse google interactions responses
- add google interactions agent request conversion
- add google interactions request conversion
- expose google interactions package boundary

### Other

- *(release)* prepare v0.11.0-beta.8
- converge provider boundary architecture
- harden crate boundaries
- *(examples)* move extras example index
- *(examples)* tighten example guidance
- clean stale refactor docs

### Fixed

- Gemini content-part metadata helpers now include stable `reasoning-file` and `custom` parts so
  the V4-capable content model does not regress typed metadata extraction.

## [0.11.0-beta.5] - 2026-01-15

### Added

- Gemini provider extracted into its own crate as part of the workspace split.
- Expanded tool and streaming fixtures aligned with Vercel AI SDK.

### Fixed

- Tool result encoding alignment and Imagen default behavior parity.
