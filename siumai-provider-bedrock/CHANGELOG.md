# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-bedrock-v0.13.0...siumai-provider-bedrock-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-bedrock-v0.12.6...siumai-provider-bedrock-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-provider-bedrock-v0.12.5...siumai-provider-bedrock-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-provider-bedrock-v0.12.2...siumai-provider-bedrock-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-bedrock-v0.11.0...siumai-provider-bedrock-v0.12.0) - 2026-12-10

### Added

- *(providers)* add OpenAI/Bedrock ImageEditModel, 4 compat VideoModel adapters, and Dec 2026 model advisories

### Fixed

- *(test)* resolve final 3-lane audit findings in mocks, transport, and fixtures
- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- speed up slow tests and enable parallel in-process cargo-test runner
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

### Security

- *(auth)* zeroize temporary secret buffers and mark auth headers sensitive

## [0.11.0] - 2026-12-07

### Added

- Initial release of `siumai-provider-bedrock` providing native Amazon Bedrock Runtime (`Converse`, `ConverseStream`, `InvokeModel` text embeddings and image generation) and Bedrock Agent Runtime (`POST /rerank`), with pure-Rust AWS SigV4 signing (`AWS4-HMAC-SHA256`), refreshable STS credentials, Bedrock Bearer API keys, and CRC32-verified AWS binary EventStream decoding.
