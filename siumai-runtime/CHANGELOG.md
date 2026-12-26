# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-runtime-v0.13.0...siumai-runtime-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-runtime-v0.12.6...siumai-runtime-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-runtime-v0.12.5...siumai-runtime-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.4](https://github.com/YumchaLabs/siumai/compare/siumai-runtime-v0.12.3...siumai-runtime-v0.12.4) - 2026-12-19

### Fixed

- *(runtime,server,core)* align streaming refusal, UI resume, repair history, and batch contracts ([#47](https://github.com/YumchaLabs/siumai/pull/47))

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/siumai-runtime-v0.12.0...siumai-runtime-v0.12.1) - 2026-12-12

### Added

- *(core,runtime)* add opt-in pre-output stream error failover

### Fixed

- *(core,runtime)* harden pre-output stream probe and fallback accounting

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-runtime-v0.11.0...siumai-runtime-v0.12.0) - 2026-12-10

### Fixed

- *(test)* resolve final 3-lane audit findings in mocks, transport, and fixtures
- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers
- resolve final v0.12 audit findings across core, runtime, server, and transport

### Other

- remove redundant explicit rustdoc links for -D warnings
- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(runtime,macros)* [**breaking**] unify single RunEngine, RunOutcome, RunStream, history compaction, and callable #[tool] macro
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits
- *(v0.12)* bump workspace to 0.12.0, upgrade deps, split server-ui, and fix P1 MCP/UI bugs

### Changed

- [**breaking**] Use `Agent::generate` and `Agent::stream` or the free call builders for all runs. Both return the same `RunOutcome<T>` directly or via `RunStream<T>::finish`. Configure `Output<T>` on the agent or per call. `RunBudget` owns hard limits, and `StopWhen` owns semantic stops.
- `prepare_step` is asynchronous and fallible. It can replace history, instructions, the model, active tools, tool choice, provider options, and generation settings. The start, step, tool, and finish callbacks are shared across call modes.
- Structured streams emit committed JSON after validation and optional attempt-tagged previews during generation. Repair counts as a tool-free step. Fallback projects history and lowers the wire schema for each candidate and reports the executing model and route.

### Added

- Resume a single-use approval suspension with `resume` or `resume_stream` and one decision per pending call. The original deadline and budget apply through resumption.
- Group, split, prune, map, and validate history with `history` helpers. `Conversation::commit` uses the settled transcript, and `StepUsageSummary` distinguishes unknown, partial, and complete token coverage.

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add unified `generate_text`, `stream_text`, `generate_object`, `stream_object`, `Output::{text, json, object, array, choice}`, two-stage `SchemaDialect` lowering, incremental partial JSON/element streaming, `decide` / `decide_bool` / `decide_typed`, `batch_map` / `batch_map_bounded`, and `DeferredTool` / `DeferredToolSet` / `ToolSearchOptions` dynamic tool search.
- Delegate to a configured agent with `Agent::as_tool`, including cancellation from the parent run.
- Configure tool choice, approval, typed provider options, and lifecycle callbacks on `AgentBuilder`.
- Observe finalized output with `on_finish` and streamed events with `on_chunk`.
- Use `Conversation` for serializable multi-turn history and `smooth_text_stream` for paced text chunks.
- Compose `StopWhen` conditions with `all`, `token_budget`, and `no_tool_calls`. Exhaustive matches
  on `StopWhen` must handle the corresponding new variants.
- Set a binding revision with `Tool::with_revision` or `#[tool(revision = "...")]`. Bump the
  revision when changing injected state or a delegated agent so previous approvals cannot be reused.
- Use `#[tool(blocking)]` to run synchronous blocking I/O and CPU work on a bounded blocking pool.

### Changed

- [**breaking**] Remove the v8 durable snapshot, CAS `RunStore`, tool journal, and HMAC approval crypto engine in favor of in-memory `Agent` / `ToolLoop` and host-owned state.
- Delegated runs share the parent run's model-step budget and allow up to eight levels of
  delegation. Only a clean final stop returns text as a successful tool result. Interrupted
  side effects retain the child tool's binding fingerprint and call ID for host inspection.
- `Conversation::to_json` and `Conversation::from_json` report `ConversationError`. Import defaults
  to 4 MiB and 2,048 messages. To persist URL-backed media deliberately, use
  `Conversation::to_json_allowing_media_urls` with URLs safe to store.
- Upgrade `jsonschema` to `0.64` and `schemars` to `1.2`.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Changed

- Update the core dependency and shared async-runtime selection for beta.12; public runtime contracts are unchanged.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-runtime-v0.11.0-beta.10...siumai-runtime-v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* expose direct transport configuration
- add one-shot call deadlines and retry caps
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(review)* harden facade convergence contracts
- *(runtime)* bind deferred state to replay scope
- *(runtime)* [**breaking**] harden durable snapshot state

### Other

- *(runtime)* prove external run store lease contract
- *(runtime)* isolate tool dispatch settlement
- *(runtime)* isolate model step settlement
- *(facade)* teach the typed Siumai hierarchy
- *(facade)* [**breaking**] remove redundant call and runtime helpers (U7)
- *(facade)* document unified family calls (U6)
- *(runtime)* [**breaking**] use shared language input
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- *(runtime)* [**breaking**] deepen durable state ownership
- simplify validated lifecycle helpers
- *(options)* [**breaking**] centralize exact provider patches
- *(runtime)* harden durable tool execution

### Changed

- *(runtime)* [**breaking**] move completed-step mutation behind one atomic planner and make the
  durable tool journal and provider-deferred ledger the sole owners of their state transitions.
- *(runtime)* [**breaking**] advance durable snapshots to schema v8 and execution ABI v7, remove
  `dispatch_id`, and replace public snapshot-state construction with read-only kinds and accessors.
- *(runtime)* enforce the snapshot byte budget before every store CAS and document bounded,
  authenticated storage requirements for external `RunStore` adapters.

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-runtime-v0.11.0-beta.9...siumai-runtime-v0.11.0-beta.10) - 2026-08-13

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
- *(runtime)* [**breaking**] unify durable execution with step engine
- *(runtime)* [**breaking**] add model switching and durable continuations
- *(runtime)* [**breaking**] add durable tool execution and recovery
- *(runtime)* [**breaking**] execute structured output through shared engine
- *(runtime)* [**breaking**] add bounded tool-loop execution
- *(runtime)* [**breaking**] add core-only single-call execution layer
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

- *(runtime)* validate concurrent tool checkpoint successors
- fix clippy and modify changelog
- modify readme
- fix clippy and tests
- fixe SiumaiBuilder to allow Ollama provider creation without API key, as Ollama doesn't require authentication, update to v0.9.0

### Other

- *(deps)* upgrade workspace dependency stack
- narrow Anthropic Skills support claims
- publish flagship provider journeys
- close validation ownership migration
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(options)* [**breaking**] replace origin layers with exact patches
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- *(runtime)* centralize one-model-step calls
- *(runtime)* model engine lifecycle as explicit phases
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
