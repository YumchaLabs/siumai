# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-cohere-v0.13.0...siumai-provider-cohere-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-cohere-v0.12.6...siumai-provider-cohere-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-provider-cohere-v0.12.5...siumai-provider-cohere-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-provider-cohere-v0.12.2...siumai-provider-cohere-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.2](https://github.com/YumchaLabs/siumai/compare/siumai-provider-cohere-v0.12.1...siumai-provider-cohere-v0.12.2) - 2026-12-16

### Added

- List Cohere models through `CohereProvider::models()` and paginate the v1 catalog
  through `RemoteModelCatalog` using the same transport as v2 operations ([#43](https://github.com/YumchaLabs/siumai/pull/43)).

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-cohere-v0.11.0-beta.12...siumai-provider-cohere-v0.12.0) - 2026-12-10

### Added

- *(providers)* add Gemini Interactions/Veo/Nano Banana 3, Cohere transcription/multimodal/logprobs, Anthropic usage iterations, and Dec 2026 catalogs
- *(wave-3)* retire 13 superseded crates and rebuild flagship siumai facade with lazy selectors and clean Siumai::builder()

### Fixed

- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(providers)* [**breaking**] extract siumai-compat-core, siumai-provider-cohere, and siumai-provider-audio
