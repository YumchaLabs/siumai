# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.13.0...siumai-provider-openai-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.12.6...siumai-provider-openai-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.12.5...siumai-provider-openai-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.5](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.12.4...siumai-provider-openai-v0.12.5) - 2026-12-21

### Added

- *(providers)* refresh model advisories, media controls, and stream metadata ([#49](https://github.com/YumchaLabs/siumai/pull/49))

## [0.12.2](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.12.1...siumai-provider-openai-v0.12.2) - 2026-12-16

### Added

- add unified RemoteModelCatalog, connection probing, and native models() resources ([#43](https://github.com/YumchaLabs/siumai/pull/43))

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.12.0...siumai-provider-openai-v0.12.1) - 2026-12-12

### Added

- *(openai)* add video_read, native continuation, and experimental persistent reasoning
- *(openai)* add gpt-6.3-astra catalog, responses input_audio, and overload mapping

### Fixed

- *(openai)* append OpenAiModelClass::Gpt63Astra to preserve 0.12.x discriminants
- *(openai)* resolve Astra video, continuation, persistent reasoning, and SSE audit findings

### Other

- *(openai)* modularize responses stream decoder and hosted tools

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.11.0...siumai-provider-openai-v0.12.0) - 2026-12-10

### Added

- *(providers)* add OpenAI/Bedrock ImageEditModel, 4 compat VideoModel adapters, and Dec 2026 model advisories

### Fixed

- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(providers)* [**breaking**] extract siumai-compat-core, siumai-provider-cohere, and siumai-provider-audio
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

### Security

- *(auth)* zeroize temporary secret buffers and mark auth headers sensitive

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add native OpenAI Batches resource (`OpenAiProvider::batches()`), extended language/image/speech/transcription options (including GIF/SVG image options, custom voice IDs, and transcription controls), and refreshed dated model advisories.

### Changed

- Add `OpenAiSpeechOptions::custom_voice_id`, `OpenAiServiceTier::Ultrafast`, and `Option<Vec<_>>` for `OpenAiTranscriptionOptions::known_speakers` so per-call empty speaker lists clear provider defaults explicitly.
- Switch internal `siumai-protocol-openai` dependency to workspace version inheritance.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Changed

- Refresh dated OpenAI model hints and lifecycle advice without restricting future model IDs or expanding verified option capabilities.

### Fixed

- Inherit Responses tool-settlement and Chat Completions refusal fixes from the shared codec.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.11.0-beta.10...siumai-provider-openai-v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* expose direct transport configuration
- *(providers)* add Gemini multimodal embedding and Cohere transcription
- *(openai)* [**breaking**] harden Responses WebSocket lifecycle

### Fixed

- *(review)* harden facade convergence contracts
- *(openai-compatible)* gate buffered SSE events on cancellation
- *(providers)* refresh audited model contracts

### Other

- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- *(providers)* adopt shared HTTP transport settings
- *(openai)* share stateless execution kernel
- *(openai)* [**breaking**] privatize Responses WebSocket lifecycle
- simplify validated lifecycle helpers
- *(options)* [**breaking**] narrow raw provider authority

### Added

- Exposed typed `NotSubmitted`, `Indeterminate`, and `Settled` submission state for experimental
  Responses WebSocket turns and call errors.

### Changed

- Route official Chat Completions and Responses direct and SSE execution through the shared
  stateless OpenAI-family kernel while retaining OpenAI-owned option preparation, native Responses
  carriers, replay status, resources, Realtime, WebSocket sessions, and support evidence.

### Removed

- [**breaking**] Removed the experimental Responses WebSocket `advanced` connector, socket,
  sender, and receiver exports together with `OpenAiResponsesWebSocketConfig::with_connector`.
  Applications should use the high-level config, session, and turn API; transport adapters are now
  provider-private implementation details.

### Fixed

- Responses WebSocket queue, acknowledgement, cancellation, deadline, actor-exit, and socket-close
  races now converge on one terminal result. Sessions retain and monitor their actor task, and an
  unsettled turn channel can no longer end as a clean EOF.

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.11.0-beta.9...siumai-provider-openai-v0.11.0-beta.10) - 2026-08-13

### Added

- *(openai)* [**breaking**] deepen native Responses ergonomics
- *(siumai)* expose OpenAI Responses WebSocket surface
- *(openai)* add persistent Responses WebSocket sessions
- *(provider)* [**breaking**] deepen xAI and Groq media surfaces
- *(provider)* [**breaking**] expand Deepgram and ElevenLabs audio families
- *(provider)* [**breaking**] deepen MiniMax portable and voice surfaces
- *(provider)* [**breaking**] deepen Kimi and ARK surfaces
- *(provider)* [**breaking**] expand flagship and Chinese surfaces
- *(openai)* [**breaking**] add portable families and native resources
- *(gemini)* [**breaking**] add provider-owned product surfaces
- *(gemini)* [**breaking**] add faithful Interactions language
- *(openai)* [**breaking**] expose native Responses streams
- *(openai)* [**breaking**] add typed Responses tools
- *(core)* [**breaking**] enforce typed stream settlement
- *(core)* [**breaking**] enforce canonical language replay semantics
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(runtime)* [**breaking**] add core-only single-call execution layer
- *(openai)* add provider-faithful Responses and Realtime runtime

### Fixed

- *(providers)* preserve validated future wire fields
- *(openai)* preserve future provider intent
- *(openai)* classify retryable WebSocket closes
- *(openai)* harden Responses WebSocket lifecycles
- *(openai)* preserve independent cache lifetime controls
- *(openai)* canonicalize partial responses terminals
- *(openai)* gate realtime evidence by feature
- *(openai)* harden native Responses contracts
- *(openai)* [**breaking**] model prompt cache markers faithfully
- *(openai)* [**breaking**] complete Responses tool contracts
- *(openai)* [**breaking**] align cache and token-count contracts
- *(openai)* [**breaking**] enforce current cache and usage contracts
- *(kimi)* [**breaking**] enforce model constraints and preserve error diagnostics

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- *(openai)* [**breaking**] remove invented request validation
- close validation ownership migration
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(options)* [**breaking**] replace origin layers with exact patches
- *(core)* [**breaking**] remove runtime model policy
- *(providers)* [**breaking**] preserve explicit option intent
- *(core)* [**breaking**] bind provider options to configured instances
- *(openai)* make Responses settlement dialect-owned
- *(openai)* cover remaining conversation invariants
- *(openai)* move prompt cache intent to content annotations
- *(openai)* extract shared execution errors
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- *(openai)* [**breaking**] rename Responses protocol module
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- establish Siumai Next architecture baseline

### Added

- Added portable embedding, image-generation, buffered-speech, and final-result transcription
  model handles backed by the configured OpenAI provider.
- Added typed provider-owned Conversations, Files, Vector Stores, and Skills lifecycle clients,
  including bounded multipart uploads and redacted binary-content diagnostics.
- Added per-family typed defaults, exact family support claims, model advisories, facade exports,
  and a combined five-family Registry registration.

### Changed

- `OpenAiProvider::registration()` now binds Language, Embedding, Image, Speech, and
  Transcription. Use `responses_registration()` or `chat_completions_registration()` when a
  language-only registration is required.
- Buffered speech requires an explicit voice instead of silently choosing one. Embedding
  dimensions are accepted only for model families whose official contract exposes them.
- Renamed the broad native support claim to the narrower `responses-resource-lifecycle` claim and
  added separate claims for each implemented resource slice.

## [0.11.0-beta.9](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.11.0-beta.8...siumai-provider-openai-v0.11.0-beta.9) - 2026-05-27

### Other

- guard protocol-owned provider metadata
- move openai audio sse helpers to protocol
- harden clean architecture boundaries
- Merge branch 'main' of https://github.com/YumchaLabs/siumai
- deepen provider and bridge module boundaries

### Changed

- Clarified that typed OpenAI response metadata is protocol-owned and kept here only as a stable
  provider-facing re-export path.
- Delegated OpenAI speech/transcription SSE wire-format parsing to `siumai-protocol-openai` while
  preserving the provider extension import paths.

## [0.11.0-beta.8](https://github.com/YumchaLabs/siumai/compare/siumai-provider-openai-v0.11.0-beta.7...siumai-provider-openai-v0.11.0-beta.8) - 2026-05-18

### Added

- align openai metadata package surface
- *(openai)* align model catalog with ai sdk
- *(openai)* support responses allowed tools option
- *(openai)* support gpt-image-2 image model

### Fixed

- *(openai)* preserve lossless stream deltas
- *(openai)* align image provider option wire keys
- *(openai)* align model capability gating with ai sdk

### Other

- *(clippy)* clean release lint failures
- *(release)* prepare v0.11.0-beta.8
- *(openai)* unify completion request shaping
- *(openai)* unify completion response metadata
- *(openai)* unify completion metadata helpers
- converge provider boundary architecture
- harden crate boundaries
- converge fearless architecture boundaries
- *(examples)* move extras example index
- *(examples)* tighten example guidance
- clean stale refactor docs

### Added

- Native OpenAI provider now also exposes a provider-owned `skills()` resource aligned with the
  AI SDK `OpenAISkills` surface: multipart/base64 helpers upload to `POST /v1/skills`, canonical
  `providerReference` / `providerMetadata` are returned from the stable result shape, and
  `defaultVersion` / `latestVersion` plus timestamps are preserved under the `openai` provider
  root.
- Native OpenAI provider now also exposes package-level `OpenAIProviderSettings` plus `VERSION`
  on the provider-owned/public Rust surface. The new settings carrier keeps provider construction
  model-agnostic (`into_builder()`, `into_builder_for_model(...)`, `into_config_for_model(...)`),
  and the underlying builder/config surfaces now also expose honest header helpers
  (`headers(...)`, `header(...)`, `with_headers(...)`, `with_header(...)`) instead of requiring
  indirect HTTP-config mutation for audited package-level header parity.
- Native OpenAI provider now also exposes the main AI SDK-style typed option names on the
  provider-owned/public surface:
  `OpenAILanguageModel{Chat,Responses,Completion}Options`,
  `OpenAIEmbeddingModelOptions`, `OpenAISpeechModelOptions`,
  `OpenAITranscriptionModelOptions`, `OpenAIFilesOptions`, plus the deprecated upstream
  compatibility aliases `OpenAIChatLanguageModelOptions` and `OpenAIResponsesProviderOptions`.

### Fixed

- Native OpenAI completion now follows the AI SDK completion-family execution path directly:
  non-stream and streamed calls use the real `/completions` route, structured prompts are
  materialized with the audited completion rules, completion provider options normalize
  `logitBias` / `logprobs` / `user` on the OpenAI namespace, and completion responses preserve raw
  `choices[0].logprobs` provider metadata.
- Native OpenAI completion streaming now also honors runtime-only `includeRawChunks`: the audited
  `/completions` SSE path emits stable `stream-start`, `raw`, `response-metadata`, `text-*`, and
  terminal `finish` parts while preserving legacy `ContentDelta` / `StreamEnd`.
- Native OpenAI completion streaming now also preserves first-chunk parse-failure lifecycle
  ordering: invalid SSE payloads emit `stream-start` before optional runtime `raw` and the parse
  error, even when `includeRawChunks` is disabled.
- Native OpenAI completion streaming terminal responses now preserve raw provider finish reasons on
  stable `ChatResponse.raw_finish_reason` instead of dropping them at stream end.
- Responses input warning parity middleware now tolerates the expanded reasoning-part stable shape
  after the request-side `providerOptions` rollout.
- Responses input warning parity middleware now reads reasoning request state from canonical
  `providerOptions.openai`, preserves AI SDK-style warning snapshots for malformed reasoning
  provider options, and stops treating `provider_metadata` as a request-side reasoning carrier.
- OpenAI `skills()` upload now mirrors the audited AI SDK warning behavior for `displayTitle` by
  returning stable `unsupported { feature: "displayTitle" }` warnings instead of silently
  ignoring that option.
- Best-effort remote cancel for streaming Responses now tracks structured
  `Part(ResponseMetadata)` events in addition to the legacy `openai:response-metadata` custom
  event, so HTTP and websocket wrappers still call `POST /responses/{id}/cancel` after the
  stream-part migration.
- OpenAI transcription and audio-translation clients now consume the canonical shared `audio`
  request input directly, and no longer read `file_path` inside provider client code for
  translation or streaming transcription paths.
- OpenAI provider-side transcription and audio-translation request paths now also treat the shared
  transcription `mediaType` as required input, so multipart uploads always attach the canonical
  MIME type instead of silently omitting it.
- Completion SSE test coverage compiles again after restoring the missing `SseEventConverter`
  trait import on the audited streaming lane.
- OpenAI speech/transcription typed provider options now map onto real request behavior more
  closely: TTS provider options accept `speed`, transcription provider options accept
  `language` / `timestampGranularities`, and OpenAI audio request shaping now accepts both
  camelCase and snake_case option keys instead of depending on one internal JSON spelling.

## [0.11.0-beta.5] - 2026-01-15

### Added

- Native OpenAI provider extracted into its own crate as part of the workspace split.
- Vercel-aligned Responses API request/response shaping and fixtures.

### Fixed

- Preserve transcription text on SSE EOF.
- Default moderation model selection when no model is provided.
- Parsing/validation improvements for Files API and Responses stream events.
