# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.13.0...siumai-protocol-openai-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.12.6...siumai-protocol-openai-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.12.5...siumai-protocol-openai-v0.12.6) - 2026-12-24

### Added

- *(providers)* enable openai-compatible reasoning decoding, harden wire codecs, and add Claude 5.6 updates ([#51](https://github.com/YumchaLabs/siumai/pull/51))

## [0.12.5](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.12.4...siumai-protocol-openai-v0.12.5) - 2026-12-21

### Added

- *(providers)* refresh model advisories, media controls, and stream metadata ([#49](https://github.com/YumchaLabs/siumai/pull/49))

## [0.12.4](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.12.3...siumai-protocol-openai-v0.12.4) - 2026-12-19

### Fixed

- *(runtime,server,core)* align streaming refusal, UI resume, repair history, and batch contracts ([#47](https://github.com/YumchaLabs/siumai/pull/47))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.12.2...siumai-protocol-openai-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.12.0...siumai-protocol-openai-v0.12.1) - 2026-12-12

### Added

- *(openai)* add video_read, native continuation, and experimental persistent reasoning
- *(openai)* add gpt-6.3-astra catalog, responses input_audio, and overload mapping

### Fixed

- *(openai)* resolve Astra video, continuation, persistent reasoning, and SSE audit findings

### Other

- *(openai)* modularize responses stream decoder and hosted tools

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.11.0...siumai-protocol-openai-v0.12.0) - 2026-12-10

### Fixed

- resolve round-3 four-lane audit findings across workspace

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- consolidate integration binaries, drop mockito, and reuse MockLanguageModel
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add bidirectional Chat Completions and Responses server codecs (`decode_chat_completions_request`, `encode_chat_completions_response`, `decode_responses_request`, `encode_responses_response`, `ResponsesSseEncoder`) for multi-protocol gateways.
- Support portable `ReasoningEffort`, `CallOptions::with_tools_disabled`, and `OpenAiServiceTier::Ultrafast`.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Fixed

- Emit Responses tool-call events exactly once from the final successful response, including valid incomplete outcomes; preserve failed/cancelled terminals and partial text/usage with truncated arguments.
- Retain incremental Chat Completions refusal events while merging final refusal content, and decode nested cache creation usage.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.11.0-beta.10...siumai-protocol-openai-v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* expose direct transport configuration
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(minimax)* complete chat streams without done sentinel
- *(review)* harden facade convergence contracts
- *(options)* redact provider body diagnostics

### Other

- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- close trusted CONNECT milestone
- close direct transport infrastructure milestone

### Added

- Added an explicit Chat Completions stream-end policy for evidence-backed provider dialects that
  terminate with clean SSE EOF after `finish_reason`; the generic dialect still requires `[DONE]`.

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.11.0-beta.9...siumai-protocol-openai-v0.11.0-beta.10) - 2026-08-13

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
- *(core)* [**breaking**] enforce typed stream settlement
- *(core)* [**breaking**] enforce canonical language replay semantics
- *(moonshotai)* [**breaking**] adopt current Kimi model policy
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(integrations)* [**breaking**] add bounded MCP and server gateways
- *(openai)* add provider-faithful Responses and Realtime runtime
- *(protocol)* add provider-faithful OpenAI surfaces
- *(core)* harden stable family contracts
- *(core)* add protocol decoder lifecycle
- *(provider)* add configured OpenAI-compatible engine

### Fixed

- *(openai)* reconcile compatible terminal metadata
- *(openai)* canonicalize partial responses terminals
- *(openai)* accept empty tool identity continuations
- *(openai)* harden native Responses contracts
- *(openai)* [**breaking**] enforce current cache and usage contracts
- *(kimi)* [**breaking**] enforce model constraints and preserve error diagnostics

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- *(openai)* index Responses terminal alignment
- close validation ownership migration
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(openai)* make Responses settlement dialect-owned
- *(openai)* cover remaining conversation invariants
- *(openai)* move prompt cache intent to content annotations
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- *(openai)* [**breaking**] rename Responses protocol module
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- establish Siumai Next architecture baseline

### Added

- Added bounded typed codecs for OpenAI embeddings, image generations, speech synthesis, and
  final-result transcriptions.
- Added reusable wire codecs for the implemented Conversations, Files, Vector Stores, and Skills
  lifecycle operations.

### Changed

- Portable media and resource codecs now share the protocol crate's bounded request, response,
  multipart, usage, and provider-error contracts instead of requiring provider-local wire types.

## [0.11.0-beta.9](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.11.0-beta.8...siumai-protocol-openai-v0.11.0-beta.9) - 2026-05-27

### Added

- *(cerebras)* add openai compatible provider surface

### Fixed

- preserve hosted tool result ownership
- treat stream usage as snapshots
- *(mistral)* align ai sdk request surface

### Other

- polish release changelog
- extract openai message dialect conversion
- isolate usage snapshot ledger
- centralize provider tool ownership
- enforce diagnostics metadata projection
- deepen responses serializer state
- isolate responses tool state
- isolate responses reasoning lifecycle
- isolate responses replay hints
- isolate responses terminal buffer
- define raw diagnostics contract
- add responses reasoning terminal text fixture
- guard protocol-owned provider metadata
- move openai audio sse helpers to protocol
- update changelogs for architecture boundary refactor
- harden clean architecture boundaries
- Merge branch 'main' of https://github.com/YumchaLabs/siumai
- isolate openai response compatibility boundary
- deepen provider and bridge module boundaries

### Changed

- OpenAI Responses stream and response conversion now preserves final replay/fallback content, reasoning lifecycle events, cumulative usage snapshots, raw/private diagnostics, and provider-executed tool ownership more consistently.
- OpenAI Responses hosted tool-result compatibility parts now preserve `providerExecuted`, including MCP, code interpreter, image generation, file search, web search, and computer-use outputs.
- OpenAI and OpenAI-compatible speech/transcription stream helpers and `/completions` response conversion now live in the protocol crate, with provider crates delegating to the shared implementation.
- OpenAI-compatible chat message conversion now handles OpenAI Chat, OpenAI-compatible, Perplexity, DeepSeek, xAI, and Mistral dialects through the shared protocol path while keeping existing `utils::*` entry points stable.

## [0.11.0-beta.8](https://github.com/YumchaLabs/siumai/compare/siumai-protocol-openai-v0.11.0-beta.7...siumai-protocol-openai-v0.11.0-beta.8) - 2026-05-18

### Added

- align openai metadata package surface
- *(openai)* support responses allowed tools option
- *(openai)* support gpt-image-2 image model

### Fixed

- require explicit compat completion capabilities
- *(openai-compatible)* extract generic response metadata
- *(openai)* preserve empty responses deltas
- *(openai)* preserve lossless stream deltas
- *(openai-compatible)* preserve whitespace stream deltas
- *(openai)* align image provider option wire keys
- *(openai)* align model capability gating with ai sdk

### Other

- *(openai-compatible)* centralize reasoning policy
- *(openai-compatible)* centralize usage policy
- prefer stable responses stream parts
- *(clippy)* clean release lint failures
- *(release)* prepare v0.11.0-beta.8
- *(openai)* unify completion request shaping
- *(openai)* unify completion response metadata
- *(openai)* unify completion metadata helpers
- *(openai-compatible)* enforce lossless stream deltas
- converge provider boundary architecture
- harden crate boundaries
- converge fearless architecture boundaries
- *(examples)* move extras example index
- *(examples)* tighten example guidance
- clean stale refactor docs

### Fixed

- OpenAI-compatible rerank response transformation now preserves an AI SDK-style response envelope
  with the raw response body before adapter normalization, so direct transformer usage keeps the
  same debugging metadata as the HTTP executor path.
- OpenAI and OpenAI-compatible embedding response transformation now also preserves an AI
  SDK-style response envelope with the raw response body on direct transformer usage.
- OpenAI-compatible Alibaba/Qwen chat request shaping now applies AI SDK-style prompt cache
  markers from message/part `providerOptions.alibaba|qwen.cacheControl` as Alibaba
  `cache_control` content-part fields, while keeping request-level `cacheControl` out of the
  top-level body.
- OpenAI Responses request conversion now maps prompt-side provider-owned user `image` / `file`
  references directly onto `input_image.file_id` / `input_file.file_id`, and request
  normalization converts incoming wire `file_id` items back into canonical stable
  `providerReference` parts without needing bridge-emitted `fileIdPrefixes`.
- OpenAI Responses and OpenAI-compatible usage parsing/serialization now converge on the shared AI SDK-style `inputTokens` / `outputTokens` / `raw` model, preserving provider-native `raw` usage plus `input_tokens_details.cached_tokens` and `output_tokens_details.reasoning_tokens` during JSON and SSE replay.
- OpenAI Responses request conversion now forwards `tool-approval-response.reason` on MCP approval items instead of dropping it.
- OpenAI Image request shaping now supports adapter-owned provider-options lookup hooks, so OpenAI-compatible image generation/edit/variation can merge provider-owned request fields from deprecated `openai-compatible`, canonical `openaiCompatible`, and provider-owned keys instead of hardcoding `providerOptions.openai|azure`.
- OpenAI and OpenAI-compatible image specs now surface AI SDK-style unsupported `aspectRatio` / `seed`
  warnings across generation, edit, and variation requests instead of only covering the generation
  seed case.
- OpenAI image variation multipart shaping now consumes the shared typed variation image input and
  explicitly rejects URL-backed variation inputs on the multipart path instead of assuming raw
  bytes only.
- OpenAI-compatible chat request/response shaping now also follows the audited AI SDK raw/camelCase
  provider-key contract more closely: provider-owned passthrough options merge raw + camelCase
  keys with camelCase taking precedence, non-stream and stream-finish provider metadata keep the
  resolved request-side namespace key with an explicit provider root, and Gemini-compatible
  `extra_content.google.thought_signature` now survives on compat tool calls as
  `providerMetadata.{provider}.thoughtSignature`.
- OpenAI typed metadata helpers now also expose keyed accessors for the shared provider-root
  contract (`*_metadata_with_key(...)`), bringing the OpenAI helper surface in line with the
  existing keyed Anthropic/Azure/DeepSeek patterns.
- OpenAI Responses request conversion now uses stable message/part/tool-result `providerOptions` as the canonical request-time lane for item ids, reasoning payloads, and image detail; assistant tool-call ids no longer read request-side `providerMetadata.openai`.
- OpenAI Responses request conversion now matches the stricter canonical provider boundary more closely: reasoning and compaction items no longer read request-side `provider_metadata`, encrypted reasoning without `itemId` is forwarded as a first-class reasoning item, tool-result approval-id skipping reads only output `providerOptions.openai`, image detail reads only part/tool-result `providerOptions`, and assistant tool-call ids now also stay on canonical `providerOptions`.
- OpenAI Responses request normalization now writes request-side `itemId`, `reasoningEncryptedContent`, and `imageDetail` back into canonical `providerOptions.openai` slots instead of response-style `provider_metadata.openai`, and `input_image` normalization now restores AI-SDK-shaped user image file parts rather than collapsing them into the older image-only shape.
- OpenAI Responses tool-result conversion now preserves explicit `file-data` / `file-url` / `file-id` / `image-data` / `image-url` / `image-file-id` shapes instead of collapsing them through a coarse image/file union.
- OpenAI Responses response decoding now also writes stable `raw_finish_reason` from
  `incomplete_details.reason`, so downstream response/extras layers can observe the provider-native
  raw finish cause without reparsing the raw payload.
- OpenAI-compatible chat response decoding now also preserves provider-native legacy
  `raw_finish_reason = "function_call"` while still normalizing the stable finish reason to
  `tool_calls`.
- OpenAI Responses request fixtures now lock native `file_id` roundtrips for tool-result `image-file-id` / `file-id`, and provider-keyed `ToolResultFileId` inputs now have regression coverage proving OpenAI-native ids win when projecting to Responses input items.
- OpenAI Responses fixture baselines now match the stable canonical model instead of older compatibility shapes: tool-result attachments no longer use the removed generic `file` variant, unsupported settings are asserted via `unsupported { feature }`, and exact response roundtrips now pin `Usage.inputTokens` / `Usage.outputTokens` / `Usage.raw`.
- OpenAI Responses exact request/response alignment now also preserves the audited stable tool
  structure more closely: provider-executed tool calls/results keep stable `dynamic` plus
  tool-result `input`, and hosted dynamic `local_shell` / `shell` / `apply_patch` items now
  serialize back to native Responses tool item types on the response bridge path instead of
  degrading to generic function/custom tool calls.
- OpenAI Responses SSE serialization now accepts the new runtime `ChatStreamEvent::Part(ChatStreamPart)` semantic channel directly by routing it through the typed stream-part compatibility bridge instead of requiring provider-scoped custom events first, and it now normalizes those parts before locking serializer state so direct part replay no longer self-deadlocks.
- OpenAI Responses SSE parsing now emits first-class runtime stream parts for `stream-start`, `response-metadata`, non-tool `text-*`, `reasoning-*`, `source`, successful `finish`, and provider-hosted tool / MCP / approval semantics, and document sources can now reserialize back to Responses annotations via `providerMetadata.openai.fileId` even when the stable source shape no longer carries a top-level document URL.
- OpenAI Responses same-protocol replay of provider-hosted tool / MCP / approval items now uses a dedicated runtime replay carrier for `rawItem` / `outputIndex`, so parser output, bridge output, and SSE serialization no longer depend on loose provider-scoped custom JSON extras for those hints.
- OpenAI Responses failed/unknown finish replay now preserves `null` usage totals end-to-end instead of materializing zero counts inside buffered terminal events.
- OpenAI audio multipart shaping now consumes the canonical shared transcription audio input,
  including base64-backed request payloads, instead of depending on the removed stable
  `audio_data | file_path` split.
- OpenAI STT multipart shaping now also requires and forwards the stable transcription
  `mediaType`, matching the AI SDK required-input contract instead of treating MIME attachment as
  optional.

## [0.11.0-beta.5] - 2026-01-15

### Added

- OpenAI(-like) protocol mapping split out into a dedicated crate.
- OpenAI Responses SSE stream serialization helpers (gateway/proxy use-cases).
- Protocol-level JSON response encoders for transcoding.

### Fixed

- Vercel-aligned parsing/serialization for Responses API stream parts and fixtures.
