# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-mcp-v0.12.6...siumai-mcp-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.4](https://github.com/YumchaLabs/siumai/compare/siumai-mcp-v0.12.3...siumai-mcp-v0.12.4) - 2026-12-19

### Fixed

- *(runtime,server,core)* align streaming refusal, UI resume, repair history, and batch contracts ([#47](https://github.com/YumchaLabs/siumai/pull/47))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-mcp-v0.12.2...siumai-mcp-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-mcp-v0.11.0...siumai-mcp-v0.12.0) - 2026-12-10

### Fixed

- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(mcp)* [**breaking**] separate McpSession with resources/prompts/roots/elicitation, composable HTTP auth, pre-approval schema validation, and 3-way outcomes
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits
- *(v0.12)* bump workspace to 0.12.0, upgrade deps, split server-ui, and fix P1 MCP/UI bugs

### Security

- *(auth)* zeroize temporary secret buffers and mark auth headers sensitive

### Changed

- **Breaking:** Replace `McpClient` with `McpSession` and export runtime bindings through
  `McpToolCatalog::into_tool_set()`.
- Compose HTTP origin authentication, routing, limits, tool policy, and deadlines with `McpHttpConfig`.
- Validate tool arguments locally before approval and distinguish undispatched calls, confirmed
  peer errors, and indeterminate effects.

### Added

- Expose bounded resources, resource templates, prompts, Roots, and elicitation through MCP sessions.
- Apply deadlines and cancellation across connection setup, discovery, and calls. Forward MCP
  progress notifications to the runtime stream.

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add `McpClient::{stdio, stdio_trusted, http, http_with_bearer, tools, tool_set, into_tools, into_tool_set}` quickstarts with session-retaining tool bindings.

### Changed

- [**breaking**] Default Streamable HTTP MCP routing to `HttpTransportRoute::SystemProxy` (with explicit `HttpTransportRoute::Direct` and `TrustedConnect` overrides) and upgrade `rmcp` to `3.12`.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Fixed

- Atomically order catalog invalidation, discovery publication, and tool admission without holding locks across remote calls. Admitted calls may finish; later stale-catalog admissions are rejected.
- Update the rmcp integration to 3.7 and retain compatible bounded SSE types.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-mcp-v0.11.0-beta.10...siumai-mcp-v0.11.0-beta.11) - 2026-10-13

### Added

- *(mcp)* support trusted HTTP routing

### Fixed

- *(transport)* close route authority review gaps
- *(mcp)* bound transport and diagnostics
- *(mcp)* [**breaking**] bound transport and prevent hidden replay

### Other

- close trusted CONNECT milestone
- simplify validated lifecycle helpers

### Changed

- **Breaking:** replace the lifetime notification cap with a pre-decode raw MCP message limit;
  bounded broadcast lag remains observable without permanently poisoning a drained session.

### Fixed

- disable transparent streamable-HTTP session reinitialization for tool calls, bound stdio,
  JSON, error-body, and SSE inputs before protocol decoding, and redact backend sources by
  default while retaining explicit sensitive inspection.

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-mcp-v0.11.0-beta.9...siumai-mcp-v0.11.0-beta.10) - 2026-08-13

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

- *(deps)* upgrade workspace dependency stack
- narrow Anthropic Skills support claims
- publish flagship provider journeys
- close validation ownership migration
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
