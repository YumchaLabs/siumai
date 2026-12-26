# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.13.0...siumai-protocol-gemini-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.12.6...siumai-protocol-gemini-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.12.5...siumai-protocol-gemini-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.5](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.12.4...siumai-protocol-gemini-v0.12.5) - 2026-12-21

### Added

- *(providers)* refresh model advisories, media controls, and stream metadata ([#49](https://github.com/YumchaLabs/siumai/pull/49))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.12.2...siumai-protocol-gemini-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.12.0...siumai-protocol-gemini-v0.12.1) - 2026-12-12

### Fixed

- *(gemini)* harden partial settlement, builtin delta merge, and MCP backfill
- *(gemini)* preserve built-in step metadata in interactions streaming and replay

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.11.0...siumai-protocol-gemini-v0.12.0) - 2026-12-10

### Added

- *(providers)* add Gemini Interactions/Veo/Nano Banana 3, Cohere transcription/multimodal/logprobs, Anthropic usage iterations, and Dec 2026 catalogs

### Fixed

- resolve round-3 four-lane audit findings across workspace

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add bidirectional GenerateContent server codecs (`decode_generate_content_request`, `encode_generate_content_response`, `GenerateContentSseEncoder`).
- Add typed hosted tools (`GoogleSearch`, `CodeExecution`, `UrlContext`, `GoogleMaps`), safety settings, media resolution, `cached_content` references, grounding citations, and portable `ReasoningEffort`.

### Fixed

- Coalesce parallel `functionResponse` parts with native `functionCall.id`, scope-bind signed media `thoughtSignature` replay, and handle Interactions `store: false` optional lifecycle fields and trailing `[DONE]` SSE sentinels.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Fixed

- Preserve signed text-part boundaries and scalar cache-read usage in Generate Content.
- Skip unknown future Interactions events until a canonical terminal outcome.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.11.0-beta.10...siumai-protocol-gemini-v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* expose direct transport configuration
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(review)* harden facade convergence contracts

### Other

- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- close trusted CONNECT milestone
- close direct transport infrastructure milestone

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-gemini-v0.11.0-beta.9...siumai-protocol-gemini-v0.11.0-beta.10) - 2026-08-13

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
- *(openai)* add provider-faithful Responses and Realtime runtime
- [**breaking**] establish provider-faithful family surface

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- close validation ownership migration
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- establish Siumai Next architecture baseline
