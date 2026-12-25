# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-audio-v0.12.6...siumai-provider-audio-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-provider-audio-v0.12.5...siumai-provider-audio-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-provider-audio-v0.12.2...siumai-provider-audio-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/siumai-provider-audio-v0.12.0...siumai-provider-audio-v0.12.1) - 2026-12-12

### Added

- *(deepgram)* decode audio intelligence, entities, and speaker metadata

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-audio-v0.0.1-alpha.0...siumai-provider-audio-v0.12.0) - 2026-12-10

### Added

- *(providers)* add Gemini Interactions/Veo/Nano Banana 3, Cohere transcription/multimodal/logprobs, Anthropic usage iterations, and Dec 2026 catalogs

### Fixed

- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(providers)* [**breaking**] extract siumai-compat-core, siumai-provider-cohere, and siumai-provider-audio
