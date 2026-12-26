# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-anthropic-v0.13.0...siumai-provider-anthropic-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-anthropic-v0.12.6...siumai-provider-anthropic-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-provider-anthropic-v0.12.5...siumai-provider-anthropic-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.2](https://github.com/YumchaLabs/siumai/compare/siumai-provider-anthropic-v0.12.1...siumai-provider-anthropic-v0.12.2) - 2026-12-16

### Added

- add unified RemoteModelCatalog, connection probing, and native models() resources ([#43](https://github.com/YumchaLabs/siumai/pull/43))

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-anthropic-v0.11.0...siumai-provider-anthropic-v0.12.0) - 2026-12-10

### Added

- *(providers)* add Gemini Interactions/Veo/Nano Banana 3, Cohere transcription/multimodal/logprobs, Anthropic usage iterations, and Dec 2026 catalogs

### Fixed

- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(providers)* [**breaking**] extract siumai-compat-core, siumai-provider-cohere, and siumai-provider-audio
- *(transport,registry)* [**breaking**] add aggregate buffer cap, TrustedHttpClient, Retry-After parser, and ImageEdit/Video routes
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

### Security

- *(auth)* zeroize temporary secret buffers and mark auth headers sensitive

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Absorb Vertex AI Claude support under the additive `vertex` feature (`siumai_provider_anthropic::vertex`), replacing the standalone `siumai-provider-google-vertex` crate.
- Extend Messages thinking, effort, compaction replay, versioned hosted tools, Skills metadata/version CRUD, and refreshed dated model advisories.

### Changed

- Switch internal `siumai-protocol-anthropic` dependency to workspace version inheritance.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Changed

- Refresh dated Messages model hints and basic generation/streaming advisories while preserving older constants and open model IDs.

### Fixed

- Inherit empty signed-thinking support from the shared Messages codec.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-provider-anthropic-v0.11.0-beta.10...siumai-provider-anthropic-v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* expose direct transport configuration
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(review)* harden facade convergence contracts
- *(options)* redact provider body diagnostics

### Other

- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- *(providers)* adopt shared HTTP transport settings
- *(options)* [**breaking**] narrow raw provider authority

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-provider-anthropic-v0.11.0-beta.9...siumai-provider-anthropic-v0.11.0-beta.10) - 2026-08-13

### Added

- *(anthropic)* add caller-scoped replay configuration
- *(anthropic)* [**breaking**] complete batches and skills lifecycle
- *(anthropic)* [**breaking**] add scoped files and hosted replay
- *(siumai)* expose OpenAI Responses WebSocket surface
- *(provider)* [**breaking**] deepen xAI and Groq media surfaces
- *(provider)* [**breaking**] expand Deepgram and ElevenLabs audio families
- *(provider)* [**breaking**] deepen MiniMax portable and voice surfaces
- *(provider)* [**breaking**] deepen Kimi and ARK surfaces
- *(provider)* [**breaking**] expand flagship and Chinese surfaces
- *(openai)* [**breaking**] add portable families and native resources
- *(gemini)* [**breaking**] add provider-owned product surfaces
- *(gemini)* [**breaking**] add faithful Interactions language
- *(anthropic)* [**breaking**] align current Messages contracts
- *(core)* [**breaking**] enforce typed stream settlement
- *(core)* [**breaking**] enforce canonical language replay semantics
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(anthropic)* [**breaking**] refresh Claude 5 model policies
- *(openai)* add provider-faithful Responses and Realtime runtime

### Fixed

- *(anthropic)* align resource and option contracts
- *(anthropic)* [**breaking**] preserve compaction replay semantics

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- close validation ownership migration
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(options)* [**breaking**] replace origin layers with exact patches
- *(core)* [**breaking**] remove runtime model policy
- *(providers)* [**breaking**] preserve explicit option intent
- *(core)* [**breaking**] bind provider options to configured instances
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- establish Siumai Next architecture baseline
