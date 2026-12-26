# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.13.0...siumai-core-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.12.6...siumai-core-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.4](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.12.3...siumai-core-v0.12.4) - 2026-12-19

### Fixed

- *(runtime,server,core)* align streaming refusal, UI resume, repair history, and batch contracts ([#47](https://github.com/YumchaLabs/siumai/pull/47))

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.12.2...siumai-core-v0.12.3) - 2026-12-17

### Fixed

- *(errors)* propagate Retry-After, retry-after-ms, and diagnostics across providers ([#45](https://github.com/YumchaLabs/siumai/pull/45))

## [0.12.2](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.12.1...siumai-core-v0.12.2) - 2026-12-16

### Added

- add unified RemoteModelCatalog, connection probing, and native models() resources ([#43](https://github.com/YumchaLabs/siumai/pull/43))

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.12.0...siumai-core-v0.12.1) - 2026-12-12

### Added

- *(core,runtime)* add opt-in pre-output stream error failover

### Fixed

- *(core,runtime)* harden pre-output stream probe and fallback accounting

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.11.0...siumai-core-v0.12.0) - 2026-12-10

### Fixed

- *(test)* resolve final 3-lane audit findings in mocks, transport, and fixtures
- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers
- resolve final v0.12 audit findings across core, runtime, server, and transport

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- *(core)* enhance MockLanguageModel and consolidate integration tests
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(transport,registry)* [**breaking**] add aggregate buffer cap, TrustedHttpClient, Retry-After parser, and ImageEdit/Video routes
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- Add `FallbackLanguageModel` ordered cross-provider failover with pre-emission transient retry, deadline/cancellation checks, intersection tool suppression, and strict provider-option binding.
- Add composable `LanguageModelMiddleware` (`wrap_language_model`, `DefaultSettingsMiddleware`, `ExtractReasoningMiddleware`, `ExtractJsonMiddleware`, `SimulateStreamingMiddleware`, `TracingMiddleware`, `TelemetryMiddleware`, `GuardrailMiddleware`, `CacheMiddleware` / `InMemoryResponseCache`).
- Add portable `ReasoningEffort`, `Usage::no_cache_input_tokens` / `Usage::text_output_tokens`, `CallOptions::with_tools_disabled`, `MediaPart` helpers, and deterministic offline mocks for all six model families in `siumai_core::testing`.

### Changed

- [**breaking**] Remove production `tokio` dependency from `siumai-core`, migrate `VerificationDate` from unmaintained `chrono::NaiveDate` (`RUSTSEC-2026-0543`) to `jiff::civil::Date`, and allow `ContentPart::ProviderOpaque` on user messages for signed compaction replay.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Changed

- Align the package version with the beta.12 workspace release; this crate has no source or public contract changes.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.11.0-beta.10...siumai-core-v0.11.0-beta.11) - 2026-10-13

### Added

- *(core)* add shared language facade contracts
- *(facade)* expose direct transport configuration
- add one-shot call deadlines and retry caps
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(review)* harden facade convergence contracts

### Other

- *(core)* split canonical language contracts
- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- simplify transport settings ownership
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- simplify validated lifecycle helpers
- *(options)* [**breaking**] centralize exact provider patches

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.11.0-beta.9...siumai-core-v0.11.0-beta.10) - 2026-08-13

### Added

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
- *(core)* [**breaking**] enforce typed stream settlement
- *(core)* [**breaking**] enforce canonical language replay semantics
- *(core)* separate upstream support evidence
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(integrations)* [**breaking**] add bounded MCP and server gateways
- *(runtime)* [**breaking**] add core-only single-call execution layer
- *(registry)* [**breaking**] rebuild routing and provider facade
- *(openai)* add provider-faithful Responses and Realtime runtime
- *(core)* preserve provider response and session lifecycles
- [**breaking**] establish provider-faithful family surface
- *(core)* harden stable family contracts
- *(core)* add protocol decoder lifecycle
- *(core)* add configured provider profiles
- *(core)* add canonical model contracts

### Fixed

- *(core)* redact provider request identifiers
- *(registry)* preserve exact option route context
- *(kimi)* [**breaking**] enforce model constraints and preserve error diagnostics

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- close validation ownership migration
- *(core)* remove lifecycle execution warnings
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(options)* [**breaking**] replace origin layers with exact patches
- *(core)* [**breaking**] remove runtime model policy
- *(core)* [**breaking**] bind provider options to configured instances
- align beta.9 migration and downstream handoff
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- *(core)* [**breaking**] remove premature job abstractions
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- establish Siumai Next architecture baseline

### Changed

- Reworked language history, tool input, provider-owned replay items, typed stream failures, and
  terminal settlement as checked semantic contracts. Caller-executed tool calls now expose one
  bounded parsed JSON representation; provider-owned replay data stays opaque and sanitized.
- Removed premature generic video-job and streaming-transcription abstractions. Native lifecycle
  APIs remain owned by the providers that can prove their semantics.

## [0.11.0-beta.9](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.11.0-beta.8...siumai-core-v0.11.0-beta.9) - 2026-05-27

### Added

- define unsupported capability policy
- harden tool contract semantics
- *(elevenlabs)* add voice delete resources
- *(elevenlabs)* add pronunciation dictionary metadata update
- *(elevenlabs)* wire registry audio provider
- *(deepgram)* wire registry audio provider

### Fixed

- treat stream usage as snapshots
- separate safe error messages

### Other

- polish release changelog
- route legacy content through compat imports
- isolate stream assembly record
- isolate usage snapshot ledger
- centralize capability gates
- centralize provider tool ownership
- enforce diagnostics metadata projection
- close ai sdk contract workstream
- clarify cancelable stream contract
- define stream end replay contract
- deprecate core client aliases
- split stream processor response assembly
- split core tooling helpers
- split core ui helpers
- narrow registry and provider utility boundaries
- update changelogs for architecture boundary refactor
- harden clean architecture boundaries
- Merge branch 'main' of https://github.com/YumchaLabs/siumai
- isolate legacy content compatibility surface
- deepen provider and bridge module boundaries

### Changed

- Stream processing now reconciles terminal `StreamEnd.response.content` as final replay/fallback content instead of appending it as another text delta.
- Cancelable text streaming now documents `stream_with_cancel` as the recommended path while keeping local stream-consumption cancellation guarded.
- User-facing errors are safer by default; raw provider details remain available only through explicit diagnostics fields or verbose rendering.
- Provider-executed tool ownership, repeated stream usage snapshots, unsupported capability handling, and public provider metadata projection now use shared contracts instead of local ad hoc handling.
- Provider/protocol helper implementations moved to `siumai-provider-utils`, while core keeps only core-owned runtime utilities and compatibility re-exports.
- Core production legacy `ContentPart` usage now imports through explicit `compat::content` paths.

## [0.11.0-beta.8](https://github.com/YumchaLabs/siumai/compare/siumai-core-v0.11.0-beta.7...siumai-core-v0.11.0-beta.8) - 2026-05-18

### Added

- reconnect google interactions streams

### Fixed

- *(openai-compatible)* preserve whitespace stream deltas

### Other

- guard core standards boundary
- *(clippy)* clean release lint failures
- *(release)* prepare v0.11.0-beta.8
- *(openai-compatible)* enforce lossless stream deltas
- harden spec core architecture guards
- remove static-header json executor helper
- remove dedicated vision compatibility surface
- route stream text fallback through response adapter
- converge provider boundary architecture
- move provider model aliases out of core
- harden crate boundaries
- converge fearless architecture boundaries
- *(examples)* move extras example index
- *(examples)* tighten example guidance
- *(deps)* refresh integration dependencies
- clean stale refactor docs

### Added

- Add a first-class completion family surface: `traits::CompletionCapability`,
  `completion::{CompletionModel, CompletionStream, CompletionStreamHandle}`,
  and `LlmClient::as_completion_capability()` now let family-first code execute completion models
  without falling back to chat-specific abstractions.
- Add a shared skill-upload surface aligned with AI SDK `SkillsV4`: canonical
  `SkillFileContent` / `SkillUploadFile` / `SkillUploadRequest` / `SkillUploadResult` now live on
  the shared type layer, `traits::SkillsCapability` is public, and `LlmClient` exposes
  `as_skills_capability()` for provider-owned skill resources such as OpenAI and Anthropic.
- Add a shared AI SDK-style UI-message helper surface:
  `ui::{validate_ui_messages, convert_to_model_messages, convert_to_chat_request}` now converts
  stable `UiMessage` values into canonical `ChatMessage` / `ChatRequest` structures, including
  assistant `step-start` block splitting, data-part callbacks, and incomplete-tool filtering.
- OpenAI-compatible route selection now also understands `RequestType::Completion`, so compat
  providers can resolve `/completions` through the shared adapter path instead of hard-coding
  chat-only routes.
- `OpenAiCompatibleConfig` now has an explicit `auth_required` flag so generic
  OpenAI-compatible providers can honestly model AI SDK's optional `apiKey` setting for local or
  private gateways without weakening built-in hosted-provider auth validation.

### Changed

- Rename the stable Rust text-family trait from `TextModelV3` to `TextModel`. The AI SDK-facing
  `LanguageModelV4` provider contract remains separate.

### Fixed

- Core OpenAI-compatible image response transformation now accepts provider wire
  `data[].b64_json` / `data[].url` responses directly and returns an AI SDK-style response
  envelope instead of requiring callers to pre-normalize image payloads into Siumai's unified
  struct.
- Shared stream factories now treat `ChatStreamPart::TextDelta` and
  `ChatStreamPart::ReasoningDelta` as the canonical runtime text/reasoning stream model.
- OpenAI-compatible Perplexity typed metadata now also preserves hosted-search
  `usage.reasoningTokens` instead of dropping that field while normalizing the response into the
  stable provider-rooted metadata surface.
- Shared stream wrappers now keep semantic-only streams semantic-only, so `StreamFactory` tail
  injection and `SimulateStreamingMiddleware` no longer append duplicate text after typed text
  parts.
- Shared provider metadata aggregation is now aligned around the spec-level
  `ProviderMetadataMap`: stream aggregation, OpenAI-compatible terminal metadata, and typed
  metadata accessors now all keep explicit provider-rooted object payloads instead of
  lane-specific nested `HashMap` conventions.
- OpenAI Responses cross-protocol bridging now prefers the stable semantic part lane: parseable
  legacy/custom typed stream-part payloads are promoted into `ChatStreamEvent::Part` /
  `PartWithReplay`, and `TypedStreamPart::to_runtime_part()` is public so adapters can
  project the typed overlay back into the runtime contract without reusing provider-prefixed
  custom events.
- Injectable HTTP transport parity now also covers non-stream `GET` / binary `GET` executor
  paths: `execute_get_request` and `execute_get_binary` now route through
  `HttpTransport::execute_get`, preserving per-request headers and retry/401-refresh behavior
  instead of bypassing custom transport wiring on provider-owned GET resources.
- OpenAI Chat request conversion now maps prompt-side provider-owned `image` / `file`
  references onto native `file_id` payloads, while OpenAI-compatible request conversion rejects
  those unsupported provider references explicitly instead of silently degrading them.
- OpenAI-compatible chat streaming now honors runtime raw-chunk emission on the stable part lane:
  `OpenAiCompatibleEventConverter::with_include_raw_chunks(true)` emits `raw` immediately after
  `stream-start` and before `response-metadata` on the first parsed chunk, matching the upstream
  AI SDK ordering more closely.
- OpenAI-compatible chat streaming now also preserves `stream-start` ordering on first-chunk parse
  failures: invalid JSON SSE payloads emit the stable `StreamStart` event/part before optional
  `raw` output and the final parse error, keeping the lifecycle closer to AI SDK's
  `start() -> raw? -> error` behavior.
- Stable response/stream finish propagation is now closer to AI SDK: `ChatResponse` carries
  `raw_finish_reason`, shared OpenAI-compatible chat decoding fills it from provider finish
  reasons, and `StreamProcessor` preserves raw finish reasons from terminal responses or stable
  `ChatStreamPart::Finish` parts when building final responses.
- OpenAI-compatible chat request/response shaping now also follows the audited AI SDK raw/camelCase
  provider-key contract more closely: provider-owned passthrough options merge raw + camelCase
  keys with camelCase taking precedence, compat response/finish metadata keep the resolved
  request-side namespace key with an explicit provider root, and Gemini-compatible
  `extra_content.google.thought_signature` now survives on finalized compat tool calls as
  `providerMetadata.{provider}.thoughtSignature`.
- `ClientWrapper` now forwards completion operations, and `ProviderCapabilities` tracks a native
  `completion` flag plus `supports("completion")`, so completion-capable clients can flow through
  generic runtime/registry adapters without losing capability checks.
- Provider-aware OpenAI-compatible usage parsing now supports DeepInfra-specific normalization:
  inconsistent `completion_tokens` / `reasoning_tokens` totals are corrected before the stable
  `Usage` model is built, and completion/stream decoding paths now route through that provider-aware
  parser instead of the generic usage parser.
- Stable provider typing now includes `ProviderType::DeepInfra`, and provider-aware retry/default
  validator helpers no longer downgrade DeepInfra to `Custom("deepinfra")`.
- Stable provider typing now also includes `ProviderType::Azure`, so provider-aware retry/default
  validator helpers no longer downgrade Azure OpenAI to `Custom("azure")`; the validator keeps
  Azure deployment ids permissive instead of pretending they are fixed OpenAI model names.
- Family routing variants now also collapse back to their canonical provider identity at the
  stable type layer: `openai-chat`, `openai-responses`, and `azure-chat` no longer read as fake
  custom providers when provider-aware retry/default-validator helpers inspect raw provider ids.
- Stable provider typing now also includes `ProviderType::Vertex` and
  `ProviderType::AnthropicVertex`, so provider-aware retry/default validator helpers no longer
  downgrade the Google Vertex native wrappers to `Custom(...)`.
- Provider-aware retry/default-validator helpers now also understand Vertex MaaS explicitly:
  Google-family backoff, default-model suggestions, stop-sequence limits, and model-family checks
  now treat `vertex-maas` as a first-class provider instead of a generic compat alias.
- Provider-aware retry/default-validator helpers now also understand Cohere, TogetherAI, and
  Bedrock explicitly instead of degrading those built-in providers to `Custom(...)`; Cohere now
  gets native model-family checks/default suggestions, TogetherAI now follows the OpenAI-compatible
  retry family explicitly, and Bedrock keeps a deliberate generic retry fallback.
- Provider-aware retry/default-validator helpers now also understand `mistral`, `fireworks`, and
  `perplexity` explicitly instead of degrading those AI SDK-packaged compat providers to
  `Custom(...)`; all three now follow the OpenAI-compatible retry family, and `mistral` also has a
  first-class embedding-default suggestion aligned with `mistral-embed`.
- OpenAI-compatible capability inference now also distinguishes chat-surface from
  completion-surface providers: `mistral` and `perplexity` no longer inherit completion capability
  just because they expose chat, while `fireworks` keeps explicit completion support.
- OpenAI-compatible chat/stream response decoding now normalizes usage through the shared AI SDK-style `inputTokens` / `outputTokens` / `raw` model instead of only preserving legacy totals and partial detail fields.
- The `TypedStreamPart` overlay is now a V4-capable superset with first-class `custom` and `reasoning-file` parts, and OpenAI-compatible `AsText` fallback can now degrade those parts into explicit text instead of silently dropping them.
- The upgraded typed stream-part overlay now also exposes public `LanguageModelV4*` provider-facing aliases alongside provider-agnostic `TypedStream*` names.
- `TypedStreamPart` can now convert to and from the new spec-level `ChatStreamEvent::Part(ChatStreamPart)` runtime semantic channel, and `EventBuilder` exposes a first-class `add_part(...)` helper.
- `EventBuilder` now also exposes `add_part_with_replay(...)`, and the shared stream processor / encoder helpers treat runtime replay-bearing part events the same as ordinary semantic part events.
- Anthropic `reasoning-*` typed custom-event conversion now preserves stable `id` and `providerMetadata`, so protocol serializers can replay AI SDK-style reasoning signatures and redacted-thinking metadata from the semantic part surface instead of dropping to ad hoc custom payloads.
- `StreamProcessor` now preserves terminal response envelope fields from `StreamEnd`, including `id`, `model`, `audio`, `system_fingerprint`, `service_tier`, and `warnings`.
- Final stream aggregation now falls back to `StreamStart` metadata when no terminal response is available and retains terminal multimodal parts that were not rebuilt from deltas, such as sources and provider-decorated tool calls.
- `StreamProcessor` now consumes structured runtime stream parts directly, preserving streamed warnings, finish reasons, provider metadata, sources, custom content, generated files, reasoning files, tool approval requests, and completed tool result parts instead of dropping them at the transport boundary.
- OpenAI Responses stream bridging now rebuilds provider-hosted tool / MCP replay as stable part events with a runtime replay carrier instead of synthesizing provider-scoped custom payloads with embedded `rawItem` JSON.
- OpenAI-compatible stream decoding now keeps observed terminal chunk fields such as `system_fingerprint` and `service_tier` on `StreamEnd`, including the EOF fallback path when no explicit finish chunk is emitted.
- OpenAI-compatible EOF / `[DONE]` fallback now also emits the missing stable semantic suffix on
  the direct `Part` lane: active `text-*` / `reasoning-*` parts are closed, unfinished tool-call
  lifecycles are finalized, and a stable `finish` part is emitted before the legacy `StreamEnd`.
- OpenAI-compatible streaming now matches AI SDK model-router metadata timing more closely: placeholder Azure `prompt_filter_results` preludes with empty `id` / `model` and `created = 0` no longer synthesize early `response-metadata` or `1970-01-01` timestamps before the first real metadata chunk arrives.
- OpenAI-compatible response metadata extraction is now owned by provider adapters instead of a shared compat-layer whitelist, aligning more closely with AI SDK `openai-compatible` `metadataExtractor` semantics: known providers explicitly opt into `sources` / `logprobs` / prediction-token extraction, Perplexity keeps its provider-specific hosted-search metadata, and generic compat providers no longer infer those fields by default.
- The compat adapter layer now exposes a public `ResponseMetadataExtractor` hook plus `MetadataExtractingAdapter`, allowing config/builders to inject AI SDK-style OpenAI-compatible response metadata extraction without replacing the full provider adapter.
- OpenAI-compatible request settings now also include AI SDK-style `includeUsage` / `queryParams` / `transformRequestBody` concepts: compat chat streams omit `stream_options.include_usage` unless the provider config opts in explicitly, `OpenAiCompatibleRequestSettings` now also carries deterministic provider-level URL query params into compat route generation, and callers can install a public `RequestBodyTransformer` hook that runs after provider normalization on the final request body.
- The compat request-settings lane now also exposes an explicit provider-level `supportsStructuredOutputs` policy for chat-completions shaping aligned with AI SDK: JSON Schema `response_format` requests now default to wire `json_object` unless callers explicitly enable structured outputs with `supportsStructuredOutputs = true`.
- OpenAI-compatible chat request normalization now also interprets the audited AI SDK known compat provider options from canonical `openaiCompatible` and provider-owned request keys: `user`, `reasoningEffort`, `textVerbosity`, and `strictJsonSchema` are mapped onto stable wire fields instead of being forwarded as raw camelCase extras.
- Shared URL joining now preserves existing query strings when appending paths, so provider specs such as OpenAI-compatible audio can safely compose `/audio/*` endpoints on top of query-bearing base URLs.
- OpenAI-compatible SSE serialization now reuses the shared OpenAI chat-usage writer, preserving usage detail fields and provider-unknown totals instead of flattening replayed `usage` chunks to synthetic zero-valued legacy integers.
- OpenAI-compatible replay of typed V3 `finish` parts now preserves unknown usage totals as `null` when no stable prompt/completion totals are available.
- Shared URL joining now preserves existing query strings and fragments when appending paths, so
  query-bearing endpoint composition such as OpenAI Files `/files?...` no longer corrupts the
  request path.
- OpenAI-compatible stream metadata extraction now falls back to the request model when early
  provider chunks omit `model`, fixing Azure model-router placeholder chunks that previously
  dropped stable `stream-start.model`.
- OpenAI-compatible chat/non-stream response decoding now maps `message.annotations` / `delta.annotations` URL citations into stable `source` parts, and URL `source` stream parts now serialize back into chat-completions `annotations`.
- `systemMessageMode=remove` warnings now use the explicit `compatibility` warning shape instead of a generic warning string.
- OpenAI-compatible and OpenAI Chat request conversion now read canonical message/part `providerOptions` for request-only behavior such as extra params, assistant reasoning replay hints, and image detail; request-side `provider_metadata` / `message.metadata.custom` are no longer treated as input on those main paths.
- Audio helper APIs such as `transcribe_file(...)` and `translate_file(...)` now materialize local
  files into canonical shared audio inputs before execution, and the audio executor no longer owns
  request-shape `file_path` fallback behavior.
- Audio convenience helpers now also follow the required `mediaType` contract of the shared
  transcription request types: `transcribe(...)` / `translate(...)` take explicit media types, and
  file-based helpers fail fast when a local path does not imply a recognizable audio media type.
- OpenAI-compatible config defaults now treat built-in `openrouter` and `perplexity` presets as
  structured-output-capable, so config-first public paths preserve JSON Schema response formats by
  default instead of falling back to generic `json_object`.
- The shared HTTP image executor now materializes `data:` / `http(s):` URL-backed edit and
  variation inputs before synchronous multipart/inline transformers run, so OpenAI,
  OpenAI-compatible, and Vertex image paths no longer reject typed URL inputs that can be
  centralized in the executor layer.

## [0.11.0-beta.6] - 2026-03-02

### Added

- Apply per-request `HttpConfig` overrides (headers + timeout) at the HTTP executor layer, including streaming requests.
- Add convenience helpers on `dyn LlmClient` for full chat requests (`chat_request`, `chat_stream_request`).

## [0.11.0-beta.5] - 2026-01-15

### Added

- Provider-agnostic core extracted from the facade crate as part of the workspace split.
- Injectable HTTP transport (custom `fetch` parity), including streaming use-cases.
- Typed V3 stream parts and cross-protocol transcoding foundations used by gateway/proxy layers.

### Fixed

- Stricter SSE JSON parsing to reduce silent drift.
