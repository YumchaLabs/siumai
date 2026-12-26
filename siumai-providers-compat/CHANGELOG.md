# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-providers-compat-v0.13.0...siumai-providers-compat-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-providers-compat-v0.12.6...siumai-providers-compat-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-providers-compat-v0.12.5...siumai-providers-compat-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.5](https://github.com/YumchaLabs/siumai/compare/siumai-providers-compat-v0.12.4...siumai-providers-compat-v0.12.5) - 2026-12-21

### Added

- *(providers)* refresh model advisories, media controls, and stream metadata ([#49](https://github.com/YumchaLabs/siumai/pull/49))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-providers-compat-v0.12.2...siumai-providers-compat-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.2](https://github.com/YumchaLabs/siumai/compare/siumai-providers-compat-v0.12.1...siumai-providers-compat-v0.12.2) - 2026-12-16

### Added

- add unified RemoteModelCatalog, connection probing, and native models() resources ([#43](https://github.com/YumchaLabs/siumai/pull/43))

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-providers-compat-v0.11.0...siumai-providers-compat-v0.12.0) - 2026-12-10

### Added

- *(providers)* add OpenAI/Bedrock ImageEditModel, 4 compat VideoModel adapters, and Dec 2026 model advisories

### Fixed

- *(test)* resolve final 3-lane audit findings in mocks, transport, and fixtures
- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(providers)* [**breaking**] extract siumai-compat-core, siumai-provider-cohere, and siumai-provider-audio
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

## [0.11.0] - 2026-12-07

### Added

- Initial release of `siumai-providers-compat` consolidating the OpenAI-compatible and Anthropic-compatible engines, 13 compatible presets (`ollama`, `lmstudio`, `vllm`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia`), and 10 focused vendor modules (`deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs`) behind additive Cargo features with an empty default set.
