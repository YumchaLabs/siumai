# Changelog

This file lists noteworthy changes. Sections are grouped by version to make upgrades clearer.

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/v0.13.0...v0.14.0) - 2026-12-26

> Migration guide: [docs/migration/v0.14.md](https://github.com/YumchaLabs/siumai/blob/v0.14.0/docs/migration/v0.14.md)

### Breaking Changes

- *(bedrock)* Removed retired Amazon Bedrock InvokeModel image generation and image editing surfaces (`bedrock::image`, `bedrock::image_edit`, `BedrockProvider::{image, image_edit, image_edit_model}`, `BedrockImageModel`, `BedrockImageEditModel`, `BedrockImageOptions`, `BedrockImageEditOptions`, `BedrockImageQuality`, `BedrockImageStyle`, `BedrockOutpaintingMode`, `AMAZON_NOVA_CANVAS`, `AMAZON_TITAN_IMAGE_GENERATOR_V2`) and dropped the `miniz_oxide` PNG mask dependency; Bedrock continues to provide Converse (`bedrock`), InvokeModel embeddings (`bedrock::embedding`), and Agent Runtime Rerank (`bedrock::rerank`) ([#55](https://github.com/YumchaLabs/siumai/pull/55)).
- *(perplexity)* Removed retired Perplexity `/v1/sonar` compatibility (`PerplexityApiMode`, `PerplexityLanguageModel::api_mode`, `PerplexityProvider::{api_mode, language_model_with_mode, sonar}`, `PerplexityProviderBuilder::{with_api_mode, with_chat_dialect}`, `PerplexityOptions`, `PerplexitySearchMode`, `PerplexitySearchRecency`, `PerplexitySearchContextSize`, `PerplexityWebSearchOptions`, and `PerplexityUserLocation`); `PerplexityProvider` now serves `/v1/agent` (`PerplexityAgentOptions`) and `/v1/embeddings` (`PerplexityEmbeddingOptions`) ([#55](https://github.com/YumchaLabs/siumai/pull/55)).
- *(xai)* Removed retired xAI Chat Completions `search_parameters` compatibility (`XaiChatOptions::{search_parameters, with_search, with_default_search}`, `XaiSearchParameters`, `SearchMode`, `SearchSource`, `WebSearchSource`, `NewsSearchSource`, `XSearchSource`, and `RssSearchSource`); use Responses hosted search tools (`XaiWebSearchTool`, `XaiXSearchTool`) instead ([#55](https://github.com/YumchaLabs/siumai/pull/55)).
- *(alibaba)* Removed `LEGACY_SINGAPORE_*` constants, `AlibabaProviderBuilder::{with_legacy_singapore_language, with_legacy_singapore_messages, with_legacy_singapore_embedding}`, `AlibabaVideoProviderBuilderExt::with_legacy_singapore_video`, and `AlibabaVideoRequest::with_legacy_image_url` (`EmptyLegacyImageUrl`, `InvalidLegacyImageUrl`); use `AlibabaProvider::from_env()`, `AlibabaWorkspaceEndpoint` (`with_*_workspace`), or explicit `with_*_base_url` / `with_*_endpoint`, and `AlibabaVideoRequest::image(...)` / `AlibabaVideoMedia::first_frame(...)` ([#55](https://github.com/YumchaLabs/siumai/pull/55)).
- *(openai/mistral)* Removed the dead `MistralOptions::{document_image_limit, document_page_limit}` fields (which previously failed validation unconditionally) and the redundant `experimental::skills::OpenAiSkillsProviderExt` trait (call inherent `OpenAiProvider::skills()` directly) ([#55](https://github.com/YumchaLabs/siumai/pull/55)).

### Added

- *(openai-protocol/compat)* Added `ChatCompletionsStreamIdentityPolicy` (`Strict` and `PreserveFirst`) along with `ChatCompletionsDialect::{with_stream_identity_policy, stream_identity_policy, with_allow_done_without_finish_reason, allows_done_without_finish_reason}`, re-exported through `siumai-compat-core`, `siumai-providers-compat`, and `siumai::providers::openai_compatible`; `ChatCompletionsDialect::generic()` remains strict, while `ChatCompletionsDialect::openai_compatible()` now defaults to `PreserveFirst` (keeping the first established stream `id`/`model` and recording a deduplicated sanitized `Warning::provider` notice instead of aborting) and permits `[DONE]` termination without a prior `finish_reason` ([#55](https://github.com/YumchaLabs/siumai/pull/55)).

### Fixed

- *(openai-protocol)* Hardened Chat Completions and Responses stream decoders for third-party relays and malformed tool deltas: ignored empty/whitespace SSE keepalive frames, accepted `null` choice indices and Responses `output`/`arguments` fields, filtered empty `tool_calls[].type` strings, reconciled duplicate or upgraded `finish_reason` chunks without downgrading `ToolCalls` to `Stop`, tolerated `service_tier`/`system_fingerprint` drift in Chat Completions and `response.model` drift across Responses lifecycle events (keeping `response.id` strict), rejected ambiguous parallel tool deltas omitting `index`/`id`/`name` and duplicate non-empty tool call IDs across distinct indices, and replaced quadratic streaming `logprobs`/`audio` size checks with bounded incremental byte accounting ([#55](https://github.com/YumchaLabs/siumai/pull/55)).
- *(anthropic/gemini/cohere/compat)* Hardened streaming decoders across non-OpenAI protocols: ignored empty SSE keepalive frames across Anthropic Messages, Gemini Generate Content/Interactions, and Cohere; accepted `null` Anthropic `usage`/`thinking.signature` fields and a single trailing `[DONE]` sentinel after `message_stop` on Anthropic-compatible gateways (including across chunk boundaries); ignored `"error": null` in Gemini Generate Content streams, merged partial streamed `usageMetadata` fields incrementally, preserved the first established `responseId`/`modelVersion` and separated observed vs. requested model provenance in Gemini Interactions, and tolerated `[DONE]` only after a Gemini `finishReason` or `promptFeedback` block; enforced Perplexity `/v1/agent` terminal error/status validation, `output_index` text reconciliation, and strict streaming/non-streaming tool call conflict checks; and preserved Cohere's first stream `id` while validating `tool-call-delta` fields ([#55](https://github.com/YumchaLabs/siumai/pull/55)).

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/v0.12.6...v0.13.0) - 2026-12-25

> Migration guide: [docs/migration/v0.13.md](https://github.com/YumchaLabs/siumai/blob/v0.13.0/docs/migration/v0.13.md)

### Breaking Changes

- *(core/openai/server/runtime)* **`#[non_exhaustive]` annotations and structural public type updates**:
  - Marked `siumai_core::{GenerationConfig, ToolSpecParts}`, `siumai_provider_openai::{OpenAiResponsesOptions, OpenAiChatCompletionsOptions}`, and `siumai_server::{UiMessageChunk, UiMessagePart, UiToolState, UiSteeringPart}` `#[non_exhaustive]`; construct options via `::new()` / `::default()` + `.with_*()` builders instead of struct literals and add wildcard match arms where needed. `UiMessageChunk::FinishStep` and `UiToolState::InputStreaming` are now struct variants carrying v7 wire fields (`running_tool_results`, `late_tool_call_ids`, `raw_input`), and `UiStreamOptions` added `projection` and `keep_alive_interval` fields.
  - Changed `siumai_core::TracingMiddleware` from a unit struct to a configurable struct with private fields (construct via `TracingMiddleware::new()` or `TracingMiddleware::default()`), added an optional `block_binding` field to `AnthropicThinking::{Enabled, Adaptive}`, added `ToolOutput::Parts(Vec<ToolResultPart>)` to `siumai_runtime::ToolOutput`, added `citation_options` and `priority` fields to `CohereChatOptions`, added `preserve_thinking` to `AlibabaChatOptions`, updated `ToolBinding::{with_input_examples, with_allowed_callers}` to validate against `ToolSpec` bounds and return `Result<Self, ToolBindingConfigError>`, and widened `AzureOpenAiProviderBuilder::with_endpoint` to accept `impl Into<AzureEndpoint>` (URL strings or `EndpointConfig`).
- *(runtime)* **Recoverable invalid tool arguments and cross-provider bare reasoning projection**:
  - `ToolOutcomePolicy::invalid_arguments()` now defaults to `InvalidArgumentsPolicy::Recoverable`, feeding a sanitized `ToolOutcome::ExecutionFailed` back to the model so it can self-correct instead of fatally aborting the run (restore abort-immediately behavior via `ToolOutcomePolicy::default().with_invalid_arguments(InvalidArgumentsPolicy::Fatal)`).
  - `project_history_from` now strips bare foreign `ContentPart::Reasoning` across provider/protocol boundaries in `ProjectionPolicy::BestEffort` (recording `ProjectionLossReason::ForeignReasoning`) and rejects it in `ProjectionPolicy::Strict`; use `ProjectionPolicy::BestEffortPreserveReasoning` when targeting compatible endpoints that accept plain-text cross-domain reasoning.
- *(transport)* **Pre-execution rejection retries under `ReplaySafety::Never`**:
  - Explicit pre-execution rejections (`401` with `supports_refresh()`, `425`, `429`, `503`, `529`) now consume the configured `RetryPolicy` attempt budget under `ReplaySafety::Never` (still bounded by `CallOptions::without_retry()` / `with_max_attempts()`), while ambiguous post-submission failures (transport drops, `408`, `500`, `502`, `504`) remain strictly non-replayed.
- *(compat/providers)* **Perplexity `/v1/agent` default, slice-returning `current_*_models()`, and strict portable media validation**:
  - `PerplexityProvider` now defaults to `PerplexityApiMode::Agent` (`/v1/agent`) following Perplexity's retirement of `/v1/sonar`; callers explicitly requiring the legacy endpoint can configure `PerplexityProvider::builder().with_api_mode(PerplexityApiMode::Sonar)` or `provider.sonar(model)`.
  - `siumai_provider_anthropic::current_models()`, `siumai_provider_anthropic::vertex::current_models()`, and `siumai_provider_gemini::current_interactions_models()` now return `&'static [&'static str]` slices instead of fixed-length arrays (including Claude 5.6 and Gemini Helium).
  - Portable `SpeechRequest::instructions()`, `ImageRequest::{aspect_ratio, seed}`, and `VideoRequest::{resolution, seed, fps}` are now wired where supported and rejected with `ErrorKind::Unsupported` where unsupported instead of being silently dropped.

### Added

- *(core/transport)* **Portable generation/tool contracts, multimodal tool outcomes, streaming audio contracts, and custom headers**:
  - Added portable `GenerationConfig::{top_k, presence_penalty, frequency_penalty}` (wired through `LanguageRequest`, `DefaultSettingsMiddleware`, `RunEngine`, and provider codecs), `ToolSpec::{strict, input_examples, allowed_callers}` with bounded validation, `ToolOutcome::Parts` / `ToolResultPart`, `PartialLanguageOutputPart::TruncatedToolCall`, `LanguageResponse::{reasoning_parts, reasoning_text, citations, tool_calls}`, and cache token attributes plus opt-in `with_upstream_response_model` on `TracingMiddleware`.
  - Added canonical streaming audio traits and bounded stream lifecycles (`StreamingSpeechModel`, `StreamingTranscriptionModel`, `SpeechStream`, `TranscriptionStream`, `AudioChunkStream`, `SpeechStreamCompletion`, `TranscriptionStreamCompletion`, `DEFAULT_MAX_COLLECTED_AUDIO_BYTES`, `collect_audio_with_limit`, and redacted `Debug` output) in `siumai-core` and re-exported them from `siumai`.
  - Added validated non-credential default headers on `ProviderHttpTransportSettings::{with_default_header, with_default_headers}`, per-call `CallOptions::with_header` (with automatic `CacheMiddleware` bypass for custom headers, URL-backed `ToolOutcome::Parts`, and over-budget tool examples), and `siumai::transport::{RequestBuildError, RequestHeaders, TrustedHttpClient}` re-exports.
- *(runtime/facade/registry)* **Tool repair hooks, incremental array streaming, multimodal tool outputs, video polling, chunked embeddings, and registry middleware**:
  - Added async `.repair_tool_call(...)` (`RepairToolCallFn`, `ToolCallRepairContext`, `ToolCallRepairFailureKind`) with non-double-charging argument byte budget adjustments, `ToolOutput::parts(Vec<ToolResultPart>)`, `AddToolInputExamplesMiddleware`, `Output::with_repair_text` / `strip_markdown_code_fences`, `RunCall::with_raw_provider_option`, `RunResult::{reasoning_text, citations, tool_calls}`, sanitized `tracing` spans (`siumai.agent.run`, `siumai.agent.step`, `siumai.agent.tool`), `Conversation` snapshot persistence for `source` and `projection_policy` (`Conversation::with_projection_policy`), and true incremental `RunStream::element_stream()` via `RunEvent::ArrayElement` (gated to `RepairPolicy::Disabled`).
  - Forwarded `ToolBinding::{strict, input_examples, allowed_callers}` through `#[siumai::tool]` and `Tool` into wire `ToolSpec` payloads and binding fingerprints.
  - Added `generate_video` and `wait_for_video` bounded video polling (`GenerateVideoCall`, `WaitVideoCall`), auto-chunking concurrent `embed_many` (`.chunk_size(...)`, `.max_parallel_calls(...)`, eager child-cancellation on chunk failure, and checked usage aggregation), `.with_header(...)` and `.with_raw_provider_option(...)` across fluent calls, `Siumai::{streaming_speech, streaming_transcription}`, and `Siumai::builder().openai_compatible_endpoint(...)`.
  - Added `RegistryBuilder::{with_language_middleware, with_embedding_middleware, with_image_middleware}` default middleware layering and `RegistryBuilder::{register_streaming_speech, register_streaming_transcription}` (`_named`) / `Registry::{streaming_speech_model, streaming_transcription_model}` with cross-provider route-collision checks.
- *(audio)* **Deepgram and ElevenLabs streaming audio providers**:
  - Added additive `deepgram-streaming` and `elevenlabs-streaming` features across `siumai-provider-audio` and `siumai` (`siumai-provider-audio/all-audio` now enables `streaming`), implementing `StreamingTranscriptionModel` and `StreamingSpeechModel` for Deepgram Live (`/v1/listen`), Deepgram Flux (`/v2/listen`), Deepgram Aura WebSocket (`/v1/speak`), ElevenLabs stream-input WebSocket and HTTP `/stream`, and ElevenLabs Scribe Realtime WebSocket with bounded outbound chunks, transcript/segment/turn limits, synchronized clean shutdown, and empty-audio guards.
- *(openai)* **Responses parity, Realtime Transcription, and Chat Completions dialect capabilities**:
  - Added `OpenAiRealtimeRoute::Transcription` and `OpenAiProvider::realtime_transcription` (`GPT_LIVE_TRANSCRIBE`) with route-scoped session model validation, inherent `OpenAiProvider::skills()`, `OpenAiResponsesOptions` `stream_options.include_obfuscation` (`OpenAiResponsesStreamOptions`), `SystemMessageMode`, `ResponsesMessagePhase` / `service_tier` / `logprobs` / `usage.extra` metadata preservation, official-model `prompt_cache_breakpoint` validation, and portable `SpeechRequest::instructions` support (with conflict and legacy `tts-1` guards).
  - Wired `ToolSpec::strict` and multimodal `ToolOutcome::Parts` across OpenAI Responses and Chat Completions (`with_multipart_tool_results`), promoted client `tool_search_call` and `custom_tool_call` to executable `ToolCalls` termination with strict terminal-reconciliation validation, and added Chat Completions `ContentThinkingMode` (`Disabled`, `DecodeOnly`, `MistralContentBlocks`), `ReasoningTokenAccounting` (`IncludedInCompletion`, `ExcludedFromCompletion` with split-chunk reconciliation), incremental `reasoning_details` accumulation, scoped `tool_calls[].extra_content` replay, `logprobs`/`audio` metadata capture, and outbound SSE `include_usage` / `url_citation` emission.
- *(anthropic/bedrock/cohere)* **Claude 5.6 policy & thinking binding, `code_execution_20260521`, Bedrock Converse video/S3, and Cohere v2 controls**:
  - Added Anthropic and Vertex Claude 5.6 policy/catalog coverage, `ThinkingBlockBinding` / `ThinkingPrefixMismatchBehavior` (`thinking-binding-controls-2026-08-01` beta with layer-hoisting and enabled/adaptive validation), `disable_parallel_tool_use`, `mcp_tool_listing` validation/replay, `ToolCaller` SSOT for `code_execution_20260521` (`tool_id` replay), explicit `mcp-client-*` beta override resolution with duplicate rejection, `MessagesDecodeMode` (`Strict` / `Lenient`), `AnthropicBatchResultBody::decode_message`, and wire encoding for `ToolSpec::{strict, input_examples, allowed_callers}`, `GenerationConfig::top_k`, and `ToolOutcome::Parts`.
  - Added Amazon Bedrock Claude 5.6 thinking/cache coverage, `BedrockThinkingDisplay` and `between_tools` thinking, `BedrockProvider::language_with_family` ARN hints, Converse `video/*` and `s3://` source encoding (`BedrockS3SourceAnnotation`), `redactedReasoning` decoding, `ToolOutcome::Parts`, `ToolSpec::strict`, `GenerationConfig` controls (`top_k` merging into Claude/Nova configs), and `AWS_ENDPOINT_URL_BEDROCK_RUNTIME` / `AWS_ENDPOINT_URL` env fallbacks.
  - Added Cohere v2 `MediaData::Bytes` inline image encoding (bounded to 20 MiB with strict MIME validation), multimodal `ToolOutcome::Parts`, `GenerationConfig` controls (`k`, `presence_penalty`, `frequency_penalty`), and typed `CohereCitationOptions` / `CohereCitationMode` and `priority` chat options.
- *(gemini/vertex)* **Gemini Files upload, Vertex Gemini image models, Interactions MCP servers, and Vertex `401` token refresh**:
  - Added SSRF-safe resumable `GeminiFiles::{upload, upload_with_options, wait_until_active, wait_until_active_with_options}` (`GeminiFileUploadRequest`, `GeminiFilePollOptions`) with redacted upload session URLs and polling deadline propagation.
  - Routed Vertex `gemini-*` image models through `:generateContent` with typed `VertexGeminiImageOptions` / `VertexGeminiPersonGeneration`, thought-part filtering, and full token usage decoding while retaining `:predict` for `imagen-*`.
  - Added `InteractionHostedTool::McpServer` / `InteractionMcpServerTool` with HTTPS validation, case-insensitive duplicate header rejection, and redacted `SecretString` headers; implemented `VertexGeminiAuth::supports_refresh` and monotonic credential revisions for dynamic `401` refresh; and wired `GenerationConfig` (`top_k`, penalties), `ToolOutcome::Parts`, `SpeechRequest::instructions`, and `VideoRequest` (`resolution`, `seed`, `fps`).
- *(compat/providers)* **Universal custom endpoints, Perplexity `/v1/agent` & `/v1/embeddings`, Azure Entra ID refresh, and vendor upgrades**:
  - Added `OpenAiCompatibleProvider::{custom_endpoint, embedding, image}` (with `embedding_registration` / `image_registration`), `OpenAiCompatibleProfile::{with_endpoint, endpoint}`, default `MessagesDecodeMode::Lenient` on generic Anthropic-compatible profiles, and universal `.with_endpoint(EndpointConfig)` + `.with_chat_dialect(...)` across all 13 presets.
  - Implemented Perplexity `/v1/agent` (`PerplexityApiMode::Agent`, `PerplexityAgentOptions`, streaming citations/reasoning/tool calls, and `skills` tool suppression) and `/v1/embeddings` (`base64_int8` and bit-unpacked `base64_binary`), plus reconciled streaming citations on legacy `/v1/sonar`.
  - Added Azure OpenAI refreshable Microsoft Entra ID `AzureTokenProvider` (`AzureCredential::token_provider`, `with_token_provider`) and `SpeechRequest::instructions`; enabled OpenRouter `reasoning_details` replay and raised `OpenRouterOptions::models` to 16; enabled Mistral `ContentThinkingMode::MistralContentBlocks`; configured Cerebras (`max_completion_tokens` + `reasoning`) and DeepInfra (`ExcludedFromCompletion` usage accounting); and added safe raw body overlays across all 7 branded compatible vendors, MiniMax multi-chunk `reasoning_details` streaming, Alibaba `preserve_thinking` and `ALIBABA_API_KEY`/Singapore env fallbacks, `VolcengineRegion::BytePlusSoutheast`, and MoonshotAI reasoning effort mapping + depth-bounded MFJS JSON Schema normalization.
- *(mcp/server)* **Dynamic MCP HTTP auth, `McpStdioConfig`, multimodal MCP tools, and UI Stream v7 projection controls**:
  - Added `McpHttpAuthProvider` with single-flight `401` token refresh (resetting dispatch state on pre-execution `401` so refresh failures never misreport `Indeterminate`), `McpStdioConfig` / `McpStdioStderr::PipedBounded` (`DEFAULT_STDIO_STDERR_BYTES`), multimodal `CallToolResult` mapping to `ToolOutput::parts` with MIME validation, and `McpToolDefinition::output_schema`.
  - Added `UiStreamProjectionOptions` (`send_reasoning`, `send_sources`, opt-in `send_tool_errors` defaulting to `false`, `on_error`, `message_metadata`, `UiResumeReplayMode`), `UiStreamOptions::with_keep_alive_interval`, bounded multimodal `ToolOutcome::Parts` projection in UI streams (rejecting private, loopback, link-local, CGNAT, ULA, and backslash file URLs), `OpenAiChatSseOptions`, and `into_*_sse_response_with_policy` Axum helpers across all four wire protocols plus UI streams.

### Changed

- *(core)* Enriched `siumai_core::Error`'s `Display` formatting to append sanitized diagnostic context (`provider`, `model`, `status`, `code`, `retry_after_ms`) when present.
- *(deps)* Upgraded workspace dependencies including `rmcp` (`3.13` → `3.17`, explicitly negotiating `ProtocolVersion::LATEST_WITH_INITIALIZE` in `siumai-mcp`), `jsonschema` (`0.65` → `0.67`), `uuid` (`1.0` → `1.30`), `tokio` (`1.54.1` → `1.55.0`), and locked `rustls` (`0.23.48` → `0.23.49`); declared Rust MSRV remains `1.95`.

### Fixed

- *(transport)* Evaluated transport retry decisions against unclamped `Retry-After` / `retry-after-ms` durations so unusually large server retry delays (such as `> 24h`) are declined via `RetryLimit::ServerDelayPolicy` instead of falling back to local exponential backoff.
- *(openai-protocol)* Hardened Chat Completions decoding across third-party gateways: sanitized out-of-bounds and CJK/UTF-16 `url_citation` offsets instead of failing decoding, tolerated `refusal: false` and empty `finish_reason`, normalized empty tool arguments to `{}`, accepted optional `ToolCallDeltaWire.index`, and synthesized deterministic fallback IDs for empty tool call IDs.
- *(anthropic)* Emitted Anthropic `CrossProtocol` SSE `message_start` immediately when content begins (restoring real-time TTFT instead of buffering until terminal usage), handled cross-protocol citations/media and `iterations` usage cleanly, preserved inbound `thinking` and `redacted_thinking` opaque blocks, and retained bounded truncated streaming tool calls on `max_tokens` exhaustion with `WarningKind::PartialResult` (`decode_truncated_tool_call`).
- *(gemini)* Wrapped GenerateContent tool response objects, arrays, and error details containing recursive `$ref` keys (using bounded iterative traversal), injected `skip_thought_signature_validator` once for portable `ToolCall` replay on Gemini 3+ models, tolerated omitted or `null` streaming `candidate.content.parts`, and preserved `CrossProtocol` SSE `candidatesTokenCount`.
- *(bedrock/cohere/compat)* Preserved bounded partial output, usage, and `provider_code` on Bedrock Converse stream errors and auto-deduplicated colliding media document names; normalized whitespace and `"null"` Cohere tool arguments to `{}` and mapped unknown Cohere `finish_reason` strings to `LanguageCompletionReason::Other`; enabled tool suppression on custom and loopback URLs for local OpenAI-compatible presets (Ollama, LM Studio, vLLM); and replaced Azure OpenAI's hardcoded speech `api-version` allowlist with date-based `>= 2025-04-01` validation.
- *(mcp/server)* Preserved bounded sanitized `isError: true` MCP tool error messages and sent `notifications/cancelled` on per-request timeout or cancellation without tearing down shared `McpSession` instances; omitted `providerExecuted: true` hosted tool parts during Turn-2 `convert_ui_messages_to_model_messages` instead of rejecting history with `UiMessageError::InvalidPart`; validated UI stream `Start` chunks against `sse_event_bytes`; emitted protocol-formatted SSE error frames across all four Axum protocol adapters on mid-stream errors; and set `x-accel-buffering: no` on SSE gateway responses.

### Security

- *(runtime/openai-protocol)* Sanitized serde tool-argument deserialization diagnostics (redacting quoted input literals as `<redacted>`) and structured-output repair schema pointers to prevent leaking raw caller or model payloads, and enforced a 256-entry cap on active streaming tool calls (`MAX_STREAM_TOOL_CALLS`) in `ChatCompletionsStreamDecoder`.

## [0.12.6](https://github.com/YumchaLabs/siumai/compare/v0.12.5...v0.12.6) - 2026-12-24

### Added

- *(openai-compatible)* **Default `reasoning_content` / `reasoning` decoding, multi-turn history replay, and public Chat dialect customization** ([#51](https://github.com/YumchaLabs/siumai/pull/51)):
  - Added `ChatCompletionsDialect::openai_compatible()` decoding `reasoning_content` with `reasoning` fallback (ignoring empty strings and non-string fallback values) and replaying assistant `reasoning_content` across multi-turn / tool-loop calls, while keeping `ChatCompletionsDialect::generic()` strict for official OpenAI Chat Completions.
  - Enabled `ChatCompletionsDialect::openai_compatible()` by default on generic `openai_compatible` endpoints (`OpenAiCompatibleProfile::custom_endpoint`, `OpenAiCompatibleProvider::custom`, `Siumai::builder().openai_compatible`), Azure OpenAI custom chat, and all 13 OpenAI-compatible presets (including OpenRouter, Ollama, vLLM, LM Studio, SiliconFlow, Together, Fireworks, DeepInfra, NVIDIA, Cerebras, Mistral, Perplexity).
  - Exposed public `OpenAiCompatibleProfile::with_chat_dialect`, `OpenAiCompatibleProviderBuilder::{with_chat_dialect, with_responses_wire_dialect}`, ordered `ChatCompletionsDialect::{with_reasoning_output_fields, without_reasoning_output_fields, without_reasoning_input_field, reasoning_output_fields}`, and facade re-exports under `siumai::providers::openai_compatible`.
- *(anthropic/bedrock)* **Claude 5.6 model hints, thinking titles, and Bedrock document citations** ([#51](https://github.com/YumchaLabs/siumai/pull/51)):
  - Added `CLAUDE_OPUS_5_6` and `CLAUDE_SONNET_5_6` model constants across `siumai-provider-anthropic`, `siumai-provider-bedrock`, and `siumai` facade modules.
  - Added `ThinkingDisplay::Titles` to Anthropic Messages options with automatic `thinking-display-titles-2026-12-01` beta header propagation.
  - Added `BedrockDocumentCitations::enabled()` annotation for Bedrock Converse document citations (`source.text` encoding for UTF-8 `text/plain` documents) and sanitized `ResponseWarning` reporting when non-replayable assistant `ProviderOpaque` items are omitted.
- *(openai/elevenlabs/volcengine)* **Web Search image results, `GPT_LIVE_1_2`, ElevenLabs batch metadata, and ARK video getters** ([#51](https://github.com/YumchaLabs/siumai/pull/51)):
  - Automatically included `"web_search_call.results"` when OpenAI Responses `web_search` or `web_search_preview` requests `OpenAiWebSearchContentType::Image`, added typed `OpenAiWebSearchResponseExt` / `OpenAiWebSearchResult` inspection helpers (preserving opaque replay), added `GPT_LIVE_1_2`, and added `code_interpreter_call` `store: false` replay regression tests.
  - Preserved ElevenLabs batch transcription `character-cost` header (`character_cost`), `transcription_id`, and word-level `logprob` in `response.provider["elevenlabs"]` while keeping unknown token usage semantics intact.
  - Added `ArkVideoTask::{resolution, ratio, duration}` typed getters for rendered Volcengine ARK video output parameters.

### Fixed

- *(openai-protocol)* **Chat Completions & Responses wire resilience across gateways and server round-trips** ([#51](https://github.com/YumchaLabs/siumai/pull/51)):
  - Accepted explicit JSON `null` for Chat Completions `tool_calls`, SSE `delta`, and usage-only `choices`, and for Responses `annotations`, `reasoning.summary`, `reasoning.content`, and `message.content` while keeping completed tool `arguments` strict.
  - Filtered empty `""` text and reasoning deltas before emitting `TextStart` / `ReasoningStart` (preserving whitespace deltas like `" "` and `"\n"`), ordered reasoning before text consistently across JSON/SSE/inbound paths, rejected legacy `function_call` explicitly with `ErrorKind::Unsupported`, and accepted `reasoning` fallback in inbound Chat Completions messages.
  - Accepted empty `""` Responses SSE deltas without protocol errors and preserved previously observed `in_progress` token usage when `response.completed` carries null or partial usage.
  - Enforced reserved assistant field conflict validation (`role`, `content`, `refusal`, `tool_calls`, `function_call`) on Chat Completions reasoning fields.
- *(anthropic/bedrock/gemini/cohere)* **Schema enforcement failure safety and cross-protocol null/empty-delta guards** ([#51](https://github.com/YumchaLabs/siumai/pull/51)):
  - Mapped `schema_enforcement_failed` stop reasons on Anthropic Messages and Bedrock Converse to `LanguageTermination::Incomplete` and preserved usage. The runtime emits `RunEvent::StepReset` with `StepResetReason::SchemaEnforcementFailed` to retract provisional text and tool-input previews. Failed drafts never become executable tool calls.
  - Accepted explicit `"citations": null` on Anthropic Messages text blocks without raising `ProtocolViolation`.
  - Rejected non-boolean Gemini `thought` flags, suppressed phantom empty reasoning/text deltas across Gemini (Generate Content & Interactions), Bedrock Converse, and Cohere streams while preserving signed/redacted opaque replay state.

## [0.12.5](https://github.com/YumchaLabs/siumai/compare/v0.12.4...v0.12.5) - 2026-12-21

### Added

- *(google/vertex)* **Gemini Helium model advisory, request-level `cacheControl`, and video processing controls** ([#49](https://github.com/YumchaLabs/siumai/pull/49)):
  - Added `GEMINI_HELIUM` (`gemini-helium`) to `siumai-provider-gemini`, `GeminiProfile` (Interactions & Generate Content), `VertexGeminiProfile`, and facade `siumai::providers::{google, google_vertex_gemini}::models` with all five thinking levels (`minimal`..=`xhigh`).
  - Added `GenerateContentCacheControl` / `GenerateContentCacheControlMode` and `#[non_exhaustive]` `GeminiGenerateContentControls` / `VertexGeminiGenerateContentControls` to opt requests out of implicit cache writes (`cacheControl: { mode: "OFF" }`), routing Developer API calls to `v1beta` when present.
  - Added video `mediaProcessing` (`AUTO` / `AGENTIC` / `STATIC`) content-part annotations for Generate Content (`GeminiGenerateContentMediaProcessing`) and video content blocks plus `processing` (`auto` / `agentic` / `static`) annotations for Interactions (`GeminiInteractionsVideoProcessing`).
- *(openai)* **GPT Image 2.6 `svg_usage` metadata and image-edit SVG/complexity controls** ([#49](https://github.com/YumchaLabs/siumai/pull/49)):
  - Preserved `svg_usage` (`model`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `total_tokens`) in `ImageResponse.provider["svg_usage"]` across generation and edit responses.
  - Added `complexity` and `svg` author controls (`with_complexity`, `with_svg_author`) to `OpenAiImageEditOptions`, encoding `svg[model]` / `svg[reasoning][effort]` in multipart form uploads, JSON `svg` on URL-backed edits, and validating `n == 1` for SVG outputs.
- *(mistral)* **Mistral 5 Flash and Nano model hints** ([#49](https://github.com/YumchaLabs/siumai/pull/49)):
  - Added `MISTRAL_5_FLASH` (`mistral-5-flash`), `MISTRAL_5_NANO` (`mistral-5-nano`), current rolling aliases (`mistral-large-latest`, `mistral-medium-latest`, `mistral-small-latest`, `codestral-latest`), and embedding hints (`mistral-embed`, `codestral-embed`).
- *(volcengine)* **Seedance 2.6 / 2.5 video advisories, 4K resolution, omni-reference task types, and `mov` output** ([#49](https://github.com/YumchaLabs/siumai/pull/49)):
  - Added `DREAMINA_SEEDANCE_2_6_261215`, `DREAMINA_SEEDANCE_2_5_260628`, `DREAMINA_SEEDANCE_2_5_FLASH_261115`, and `DREAMINA_SEEDANCE_2_0_MINI_260615`.
  - Added `ArkVideoResolution::K4` (`"4k"`), `ArkVideoOmniReferenceTaskType` (`auto` / `reference` / `edit` / `extend`), `ArkVideoOutputFormat` (`mp4` / `mov`), `ArkVideoCreateRequest::{with_auto_duration, with_omni_reference_task_type, with_output_format}`, and `video/quicktime` media-type reporting on `mov` tasks.
- *(alibaba)* **HappyWan video models, audio references, edit/extend options, and Chat `input_audio`** ([#49](https://github.com/YumchaLabs/siumai/pull/49)):
  - Added `HAPPYWAN`, `HAPPYWAN_PRIME`, `HAPPYWAN_PRIME_US`, `AlibabaVideoMediaType::ReferenceAudio` (accepting inline `data:audio/` URIs), `AlibabaVideoReferenceTaskType`, `AlibabaVideoOutputFormat`, `AlibabaVideoParameters::{with_auto_duration, with_reference_task_type, with_return_last_frame, with_output_format}`, `AlibabaVideoJob::last_frame_url()`, and `video/quicktime` detection for `.mov` results.
  - Added `ChatCompletionsAudioInput::DataUrlOrRemote` in `siumai-protocol-openai` and enabled `input_audio` (and `video_url`) user content parts on Alibaba Qwen Chat Completions.

### Fixed

- *(anthropic)* **Preserve or cleanly settle client `tool_use` blocks interrupted by `max_tokens` and accept empty SSE deltas** ([#49](https://github.com/YumchaLabs/siumai/pull/49)):
  - Allowed `MessagesStreamDecoder` to finalize open `tool_use` blocks when `message_stop` arrives with `stop_reason: "max_tokens"` and Anthropic omits `content_block_stop`, emitting complete calls or discarding truncated partial JSON while preserving `LanguageTermination::Incomplete(MaxOutputTokens)`.
  - Accepted empty `partial_json`, `thinking`, `text`, and `signature` string deltas emitted by Anthropic's SSE stream without raising protocol violations or emitting empty delta events.
- *(google/docs)* **Updated post-2026-12-15 Gemini 4 Argon lifecycle & provider advisory docs** ([#49](https://github.com/YumchaLabs/siumai/pull/49)):
  - Marked `gemini-4-argon` deprecated in favor of `gemini-4-carbon` in `VertexGeminiProfile` (matching Gemini API's 2026-12-15 routing) and aligned `docs/providers/{model-advisories,google,google-vertex-gemini,openai-compatible,support-policy}.md` with current verified catalogs (including `gemini-nano-banana-3`, DeepSeek `DeepSeek-V4.1-Flash-1214`, and Moonshot Kimi K2.6/K2.7 retirement window).

## [0.12.4](https://github.com/YumchaLabs/siumai/compare/v0.12.3...v0.12.4) - 2026-12-19

### Added

- *(runtime/server/core)* **Resumable UI projection, borrowed approval validation, and cache/preview/budget controls** ([#47](https://github.com/YumchaLabs/siumai/pull/47)):
  - Added `StepResetReason` and `RunEvent::StepReset` in `siumai-runtime` (and `siumai` facade) so authoritative streaming refusals cleanly retract provisional step drafts without tripping protocol-divergence errors.
  - Added `ResumedStepProgress` on `RunStream` plus serializable `UiStreamResumeState`, `UiStreamStateHandle`, and `project_run_stream_to_ui_chunks_with_state` in `siumai-server` so approval continuations for the same UI `messageId` avoid duplicating previously displayed text, citations, or tool inputs.
  - Added `ApprovalContinuation::{validate_decisions, try_resume, try_resume_stream}` so invalid approval inputs can be corrected without losing the single-use continuation.
  - Added `CacheMiddleware::cache_structured_output(bool)` (defaulting to `false`) so schema-validation retries bypass raw wire caching by default.
  - Added `Output::{with_provisional_preview_min_bytes, with_provisional_preview_min_interval}` throttling for large streaming structured-output previews, `BudgetLedger::check_before_model_step`, and clearer token-limit aliases (`max_output_tokens`, `max_known_total_tokens`).

### Fixed

- *(runtime/server/core)* **Aligned run records, committed history, and UI display across refusal, approval, repair, and batching paths** ([#47](https://github.com/YumchaLabs/siumai/pull/47)):
  - Handled Anthropic-style streaming refusals that retract streamed drafts cleanly in `RunEngine` and emitted `UiMessageChunk::ResetStep` in `siumai-server` so only the refused step rolls back while preserving prior completed steps.
  - Fixed duplicate visible assistant text when resuming tool approvals on the same `messageId` (verified against both `ai@7.1.4` and `ai@7.1.15` `readUIMessageStream`).
  - Kept `prepare_step` `with_messages` overrides during `ctx.is_repair` request-scoped so repair prompts never overwrite committed `Conversation` history or misattribute cross-provider native history sources.
  - Unified tool-result sorting at `settle_tools` so `StepRecord::tool_results()` and committed tool messages preserve model call order even when planning or approval stops early.
  - Required uniform vector widths within single `EmbeddingResponse` batches when `dimensions` is omitted, and stopped launching an extra model step once known token/cost budgets have already been reached.
  - Updated `siumai-core/src/model.rs` doc header and marked `docs/adr/0017` as `Superseded` to reflect the v0.12 in-process `ApprovalContinuation` model.

## [0.12.3](https://github.com/YumchaLabs/siumai/compare/v0.12.2...v0.12.3) - 2026-12-17

### Added

- *(core/transport/mcp)* **Complete `Retry-After` and error-diagnostics propagation** ([#45](https://github.com/YumchaLabs/siumai/pull/45)):
  - Added `Error::request_id()` and `Error::provider_type()` convenience accessors on `siumai_core::Error`, matching `status()`, `retry_after()`, and `provider_code()`.
  - Added `parse_retry_after_ms`, `retry_after_from_headers`, and `ResponseHeaders::retry_after()` in `siumai-transport`, preferring valid sub-second `retry-after-ms` over RFC 9110 `Retry-After`, resolving identical duplicate headers while clearing conflicting/malformed duplicates, and recognizing `x-goog-request-id` and `x-amzn-requestid` in `ResponseHeaders::diagnostics()`.
  - Added `siumai_protocol_gemini::error` bounded parsing for Google RPC `error.status` and `google.rpc.RetryInfo.retryDelay`, plus `OpenAiErrorMetadata::{retry_after, merge_retry_after}` for HTTP error bodies.
  - Added `McpError::diagnostics()` and `McpError::retry_after()` forwarding HTTP status, `retry_after`, and `request_id` diagnostics from Streamable HTTP failures.

### Fixed

- *(providers/transport)* **Closed remaining `Retry-After` and status-classification gaps across providers** ([#45](https://github.com/YumchaLabs/siumai/pull/45)):
  - Preserved `Retry-After`, `retry-after-ms`, `x-goog-request-id` / `x-amzn-requestid`, and `provider_code` in Gemini (including Vertex Gemini HTTP and in-band SSE `RetryInfo.retryDelay`) and Amazon Bedrock HTTP error diagnostics.
  - Updated `CapturedResponse::from_stream` so mid-body I/O errors while draining a rejected streaming response (such as `429` + `Retry-After`) mark `body_truncated` and retain the HTTP status and headers instead of collapsing into a bare transport error (while still honoring explicit caller cancellation).
  - Merged OpenAI-family JSON body `retry_after` / `retry_after_ms` into HTTP error diagnostics (not only in-band SSE errors) and aligned `siumai_compat_core::http::retry_delay` onto `ResponseHeaders::retry_after()`.
  - Treated HTTP `529` (overloaded) as retryable (`RetryReason::ServerUnavailable`) in `ProviderTransport` and exposed its `server_retry_after` on `ResponseHeadReceived`.
  - Preserved header diagnostics and transient status classification (`429` / `5xx` / `408` / `504` / `529`) across WebSocket handshake/I/O HTTP failures, `ResourceDownloader`, `response_limit_error`, Cohere, `siumai_compat_core::media`, MiniMax, and Volcengine decode failures so `Error::is_retryable()` and `Error::retry_after()` stay consistent.

## [0.12.2](https://github.com/YumchaLabs/siumai/compare/v0.12.1...v0.12.2) - 2026-12-16

### Added

- *(core/facade/providers)* **Unified remote model catalog and non-billable connection probing** ([#43](https://github.com/YumchaLabs/siumai/pull/43)):
  - Added provider-neutral `RemoteModelCatalog` trait (`: Provider`), `ModelListRequest`, `ModelListPage` (with `validate()`), `RemoteModelInfo`, `ModelListLimits`, `ConnectionProbe`, bounded `list_all_models`, non-billable `probe_catalog_connection`, `Arc<dyn RemoteModelCatalog>` forwarding, and `siumai_core::testing::MockModelCatalog` in `siumai-core`.
  - Added fluent `IntoFuture` facade helpers `siumai::list_models(&catalog)`, `siumai::list_models_page(&catalog)`, and `siumai::probe_connection(&catalog)` alongside `Siumai<P>::catalog()` / `Siumai<P>::into_catalog()` (`Arc<dyn RemoteModelCatalog>`) and `Provider` / `RemoteModelCatalog` forwarding on `Siumai<P>`.
  - Implemented `RemoteModelCatalog` and provider-native `models()` resources across OpenAI (`GET /v1/models` + `OpenAiModels::{list, retrieve}`), Anthropic (`GET /v1/models` with `limit`/`after_id`/`before_id` + `AnthropicModels::{list, retrieve}`), Google Gemini (`GET /v1beta/models` with `pageSize`/`pageToken` and `"models/"` prefix normalization + `GeminiModels::{list, get}`), and Cohere (`GET /v1/models` with `page_size`/`page_token` + `CohereModels::list` sharing the configured transport).
  - Implemented `RemoteModelCatalog` across `OpenAiCompatibleProvider` (standard `{"data": [...]}` envelopes and bare JSON arrays with bounded decoding), `AnthropicCompatibleProvider` (versioned `GET /v1/models` with `after_id` pagination), all 11 preset providers (`Ollama`, `OpenRouter`, `Together`, `Fireworks`, `Perplexity`, `Cerebras`, `DeepInfra`, `SiliconFlow`, `Nvidia`, `LmStudio`, `Vllm`), and all 9 dedicated compatible vendors (`AzureOpenAi` on resource `/openai/v1` with fail-closed `Unsupported` on legacy deployment endpoints, `Mistral`, `DeepSeek`, `Groq`, `xAI`, `Alibaba`, `Moonshot`, `Volcengine`, `MiniMax`).

### Fixed

- *(compat)* Fixed standalone `--features volcengine` compilation in `siumai-providers-compat` where `media_scope` imports were missing the `volcengine` feature gate.

## [0.12.1](https://github.com/YumchaLabs/siumai/compare/v0.12.0...v0.12.1) - 2026-12-12

### Added

- *(openai)* **GPT-6.3 Astra full Responses support**:
  - Added `GPT_6_3_ASTRA` (`"gpt-6.3-astra"`) and `OpenAiModelClass::Gpt63Astra` across Responses and Chat Completions profiles, marked expired 2026-12-11 `gpt-5` / `o3` / `o3-pro` entries as `Retired`, and published the [GPT-6.3 Astra guide](docs/providers/openai-astra.md).
  - Added native Responses direct audio input (`input_audio` via inline base64 `audio_url` or `ProviderScope`-bound `OpenAiFileReference`, supporting container audio, raw mono PCM16 LE at 8,000–48,000 Hz, `WAVE_FORMAT_EXTENSIBLE`, and `prompt_cache_breakpoint` + TTL) via `OpenAiResponsesContentOptions` while keeping `OpenAiContentOptions` `Copy` and backwards-compatible.
  - Added native Responses video understanding (`OpenAiResponsesTool::VideoRead` in `server` and `client` modes, `OpenAiVideoReference` / `input_video_reference`, typed `video_metadata_call`/`output` and `video_read_call`/`output` decoding, sparse streaming reconciliation, and stateless/stored HTTP replay) and `OpenAiResponsesInput` native continuation (`generate_native_input`, `stream_native_input`, `create_background_input`) supporting > 1 MiB hosted video outputs without weakening `siumai-core`'s 1 MiB opaque limit.
  - Added experimental Persistent Reasoning (`experimental::responses::OpenAiPersistentReasoning`, `"24h"` deadline, `OpenAiResponsesTool::Clock`, timing item replay, `configuration_update` renewal, and merged request conflict validation) and mapped `server_is_overloaded` / `service_unavailable_error` to `ErrorKind::Unavailable` across HTTP, Responses SSE, and Chat Completions SSE round-trips.
- *(core/runtime)* **Opt-in pre-output stream error failover**:
  - Added `FallbackPolicy::fail_over_on_pre_output_stream_errors(bool)` (default `false`) shared cleanly across `FallbackLanguageModel` and `RunEngine`'s `FallbackPlan` path, safely probing only before any visible output, partial content, or usage while preserving cancellation, deadline classification (`Total` / `ModelStep`), non-downgradeable `Interrupted` markers, and actual executing identity/route attribution.
- *(deepgram)* **Prerecorded audio intelligence response metadata**:
  - Decoded Deepgram `/v1/listen` `summary`, `topics`, `intents`, `sentiments`, `entities` (including `raw_value`), `paragraphs`, `speaker_labels` (aligned by `segment_index` with `speaker_confidence`), and audio-intelligence usage under `response.provider["deepgram"]`.

### Fixed

- *(gemini)* Hardened Gemini Interactions built-in tool streaming and multi-turn replay: scalar metadata fields update on non-empty deltas without string concatenation, identical consecutive payload deltas append without silent deduplication, top-level identity and subtree depth/array bounds are enforced consistently, terminal reconciliation verifies relative step ordering, `mcp_server_tool_result` backfills missing `server_name` strictly from earlier calls within replay budgets, and trailing SSE read errors or over-budget `PartialLanguageOutput` construction preserve settled usage and cancellation evidence.

### Changed

- *(openai)* Modularized `siumai-provider-openai/src/configured/tools/` and `siumai-protocol-openai/src/responses/stream/` into cohesive submodules with zero public path changes.

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0...v0.12.0) - 2026-12-10

> Migration guide: [docs/migration/v0.12.md](docs/migration/v0.12.md)

### Breaking Changes

- *(core)* **Unified error and model contracts**:
  - Removed `LanguageCallError`; `LanguageModel::generate` now returns `Result<LanguageResponse, Error>` with partial output on `Error::partial()` plus `status()`, `retry_after()`, `provider_code()`, and `is_retryable()` helpers.
  - Replaced provider-name string matching for structured output with provider-owned `LanguageModel::structured_output_schema_rules()`.
- *(facade)* **Dual-namespace selectors, upgraded `Siumai<P>`, and slimmed prelude**:
  - Removed the 6 redundant `*Client` wrappers (`LanguageClient`, `EmbeddingClient`, `ImageClient`, `SpeechClient`, `TranscriptionClient`, `RerankClient`); `Siumai<P>` now implements `Deref<Target = P>` and returns concrete model handles directly.
  - Replaced 36+ flat root `*_embedding` / `*_image` / `*_speech` / `*_transcription` / `*_rerank` selectors with vendor module selectors (`openai::embedding`, `bedrock::rerank`, `deepgram::transcription`, etc.).
  - Converted `embed_text` and `embed_many` to fluent `IntoFuture` builders and moved middleware/fallback/low-level error types out of `siumai::prelude` into dedicated modules.
  - Split server features into granular `server-ui` (zero downstream `siumai-protocol-*` dependencies), `server-openai`, `server-openai-responses`, `server-anthropic`, `server-gemini`, and `server`.
- *(runtime/macros)* **Single unified execution engine & callable `#[siumai::tool]`**:
  - Removed obsolete duplicate types (`ToolLoop`, `StructuredOutputRunner`, `OutputDescriptor`, `Runtime`, `SchemaDialect`, `GenerateTextResult`, `StreamText`, `StreamPart`, `RunTerminal`, `SuspensionReason`); all agent and fluent runs settle to `RunOutcome<T>` and stream via `RunStream<T>`.
  - Removed `StopWhen::step_count` in favor of `.max_steps(n)` / `RunBudget`, and made `.prepare_step(...)` async and fallible.
  - Kept `#[siumai::tool]` functions directly callable in unit tests while generating `<fn_name>_tool(...) -> Tool` factories.
- *(workspace)* **19-crate dependency topology**:
  - Extracted `siumai-compat-core`, `siumai-provider-cohere`, and `siumai-provider-audio` so flagship providers no longer depend on `siumai-providers-compat`.
- *(transport/registry)* Renamed `TransportLimits::max_connections` to `max_idle_connections_per_host` and `with_custom_client` to `with_trusted_client(TrustedHttpClient::new(...))`; `Registry` lookups now accept `impl TryIntoModelReference`.
- *(server/mcp)* Replaced `project_stream_text_to_ui_chunks` / `into_run_ui_message_sse_response` with `project_run_stream_to_ui_chunks` / `into_ui_message_sse_response` over `RunStream<T>`; separated `McpSession` + composable `McpHttpConfig` from `McpClient`.

### Added

- *(core/facade/registry)* **Eight-family multimodal surface**: added portable `ImageEditModel` (`edit_image`, `MaskSemantics`, `openai::image_edit`, `bedrock::image_edit`) and `VideoModel` (`start_video`, `video_status`, `VideoPollOptions`, `google::video`, `vertex_gemini::video`, `alibaba::video`, `volcengine::video`, `xai::video`, `minimax::video`), plus `EmbeddingModelMiddleware`, `ImageModelMiddleware`, and fallback execution provenance (`executed_descriptor()`, `executed_route()`).
- *(providers)* **December 2026 provider parity**:
  - Added OpenAI & Amazon Bedrock `ImageEditModel`, 4 compatible `VideoModel` adapters, Gemini Interactions/Veo/Nano Banana 3, Cohere v2 transcription (`cohere::transcription`), multimodal & logprobs support, Anthropic usage iterations, and refreshed December 2026 model advisory catalogs.
- *(runtime)* Added history compaction utilities (`group_exchanges`, `split_messages`, `prune_messages`, `map_tool_results`, `validate_messages`) and `Conversation::commit(&outcome)`.
- *(transport/server/mcp)* Added aggregate buffered response cap (`max_total_buffered_response_bytes`), public `parse_retry_after`, AI SDK v7.1.4 UI stream chunks with pre-allocation bounded framing and `BoundedJson<T>`, and MCP resources/prompts/roots/elicitation with pre-approval JSON Schema validation and 3-way outcomes.
- *(testing)* Enhanced `siumai_core::testing::MockLanguageModel` with `with_route_id`, `with_structured_output_schema_rules`, `recorded_options`, `stream_only`, and byte-bounded call-option recording.

### Security

- *(auth)* Zeroized temporary bearer/API-key header buffers (`Zeroizing<String>`) and marked credential `HeaderValue`s `set_sensitive(true)` across OpenAI, Anthropic, Google Gemini/Vertex, Bedrock SigV4, Cohere, MCP, and compatible providers.
- *(packaging/ci)* Added `LICENSE-MIT` and `LICENSE-APACHE` to all 19 publishable workspace crates with automated presence and drift verification in `scripts/check_package_file_list.py`, and enforced a same-SHA CI success gate and fail-closed tag check in `.github/workflows/release-plz.yml`.

### Changed

- *(tests)* Consolidated 54 → 13 integration test binaries (73 → 32 total binaries, -56%), unified all HTTP test mocking on `wiremock` (removing `mockito` and 6 unused transitive crates from `Cargo.lock`), eliminated all `>= 1s` slow tests, and removed stale `--test-threads=1` caps in `scripts/test-workspace.py` (with `--with-doctests` support).
- *(deps)* Upgraded workspace dependencies across major versions (`reqwest 0.13`, `rmcp 3.13`, `jsonschema 0.65`, `axum 0.8`, `schemars 1.2`, `jiff 1.1`, etc.).

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Added

- *(providers)* **Wave 10 provider and model advisory refresh (2026-12-07)**
  - Added native Amazon Bedrock Agent Runtime Rerank with SigV4 and Cohere v2 Chat with streaming, tools, thinking, and JSON output.
  - Expanded Azure OpenAI to five model families with explicit resource-v1 Responses. Added Mistral text embeddings and final-result transcription, OpenRouter routing and usage options, and Perplexity Sonar search controls and citations. Updated the Together base URL to `https://api.together.ai/v1`.
  - Extended OpenAI language and media options, Anthropic Messages thinking and compaction, Gemini Interactions controls, and Bedrock Converse options.
  - Refreshed model IDs and lifecycle advice across the native and focused vendor providers. [Model advisories](docs/providers/model-advisories.md) · [Provider support policy](docs/providers/support-policy.md)
- *(protocols/server)* **Multi-protocol gateway kernel (4 bidirectional model wire protocols + Vercel UI Stream v1)**:
  - Added inbound request decoders and outbound JSON/SSE encoders across `siumai-protocol-openai` (`decode_chat_completions_request`, `encode_chat_completions_response`, `decode_responses_request`, `encode_responses_response`, `ResponsesSseEncoder`), `siumai-protocol-anthropic` (`decode_messages_request`, `MessagesProjectionMode::{Strict, CrossProtocol}`, mode-aware JSON/SSE encoders), and `siumai-protocol-gemini` (`decode_generate_content_request`, `encode_generate_content_response`, `GenerateContentSseEncoder`).
  - Wired all four model wire protocols (inbound decode, JSON, SSE, and Axum helpers) alongside Vercel UI Message Stream v1 (UI history/approval decoding and UI SSE) into `siumai-server` (adding `openai-responses-sse` and `gemini-sse` features) and enabled them under `siumai`'s `server` feature for cross-protocol projection of canonical text, tool calls, and supported streaming events.
- *(core/runtime/facade)* **Production failover, decision routing, bounded batching & dynamic tool search**:
  - Added `FallbackLanguageModel` (`FallbackLanguageModelBuilder`, `FallbackPolicy`, `FallbackEvent`, `FallbackObserver`, `FallbackConfigError`, `MAX_FALLBACK_CANDIDATES`) in `siumai-core` (zero production `tokio`) with pre-emission failover on transient errors, shared deadline/cancellation checks, intersection `supports_tool_suppression()`, strict provider-option binding with opt-in stripping, and zero mid-stream failover.
  - Added `decide` / `decide_bool` / `decide_typed` (`DecideCall`, `DecideChoice`, `DecideResult`), order-preserving bounded concurrency `batch_map` / `batch_map_bounded` (`BatchOptions`), and `DeferredTool` / `DeferredToolSet` / `ToolSearchOptions` dynamic tool discovery wired into `GenerateTextCall`, `StreamTextCall`, and `AgentBuilder`.
  - Added opt-in `#[ignore]` live smoke test suite (`siumai/tests/live_smoke.rs`) and `docs/migration/from-other-sdks.md` comparing `siumai` V2 against Vercel AI SDK, `rig-core`, and `async-openai`.
- *(runtime/macros/facade)* **V2 high-level AI SDK & Agent runtime**:
  - Unified `generate_text`, `stream_text`, `generate_object`, `stream_object`, `Output::{text, json, object, array, choice}`, `StopWhen::{step_count, has_tool_call, all, any, token_budget, no_tool_calls, custom}`, `prepare_step`, `on_step_finish`, `on_finish`, `on_chunk`, and `Agent::builder(...)` (including `Agent::as_tool` multi-agent delegation with shared step/depth budgets, cancellation propagation, and indeterminate-effect preservation) combining multi-step tool execution, final structured outputs, and one-shot tool-free `repair_once()` in one loop.
  - Added `siumai-macros` (`#[siumai::tool]`) for zero-boilerplate strongly-typed async & sync tools with `#[state]` dependency injection (excluded from JSON Schema), optional `blocking` bounded pool execution, host-controlled `revision` fingerprinting, automatic Draft 2020-12 JSON Schema generation, type-system `Result` alias dispatch, and compile-time rejection of `unsafe fn`.
  - Added stateful `Conversation` multi-turn history helper (atomic on failure, strict cross-model history projection, tool-group-safe truncation, safe default URL-media snapshot policy, and bounded sanitized JSON import) and `SmoothStream` (`smooth_text_stream` with word/line/char CJK-aware chunking, cancellation-aware delays, and shared cursor preservation).
  - Added two-stage `SchemaDialect` (`OpenAiStrict`, `Anthropic`, `Gemini`, `Generic`) with `$defs` hoisting, `$ref` rewriting, synthesized-optional null restoration, and iterative pre-clone depth/node bounds, plus O(N) incremental partial JSON & array-element streaming (`partial_output_stream`, `typed_partial_stream`, `element_stream`).
- *(facade/core)* **All-6-family zero-ceremony selectors, multimodal helpers & offline testing harness**:
  - Added fluent `IntoFuture` builders and process-shared lazy selectors across all 6 model families: language (`openai`, `anthropic`, `google`/`gemini`, `vertex_gemini`, `ollama`, `lmstudio`, `vllm`, `openrouter`, `azure_openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia`, `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`), embeddings (`embed_text`, `embed_many`, `cosine_similarity`, `*_embedding`), images (`generate_image`, `*_image`), speech (`generate_speech`, `*_speech`), transcription (`transcribe`, `*_transcription`, with bounded public HTTPS / `data:` URL ingestion), and reranking (`rerank`, `cohere_rerank`).
  - Added `MediaPart` / `ContentPart` / `MessagePart` helpers (`text`, `image_bytes`, `image_url`, `audio_bytes`, `file_bytes`, `file_url`, `pdf_bytes`, `pdf_url`).
  - Added `siumai::testing` (`siumai_core::testing`) providing deterministic, zero-network mocks (`MockLanguageModel`, `MockEmbeddingModel`, `MockImageModel`, `MockSpeechModel`, `MockTranscriptionModel`, `MockRerankModel`) with scripted queues, streaming simulation, cancellation/deadline checks, and byte-bounded call recording.
- *(core)* **Composable middleware & unified reasoning**:
  - Added `LanguageModelMiddleware`, `wrap_language_model`, `DefaultSettingsMiddleware`, `ExtractReasoningMiddleware`, `ExtractJsonMiddleware`, `SimulateStreamingMiddleware`, OpenTelemetry GenAI SemConv `TracingMiddleware`, `TelemetryMiddleware`, `GuardrailMiddleware` (pre-request, post-response, stream-text, and partial-output enforcement), and `CacheMiddleware` / `InMemoryResponseCache` (SHA-256 namespaced keys with optional HMAC salt, byte/entry budgets, and guardrail bypass awareness).
  - Added portable `ReasoningEffort` on `GenerationConfig` with orthogonal native option merging across OpenAI, Anthropic (including Vertex capability checks), and Gemini, plus protocol-owned `Usage::no_cache_input_tokens` and `Usage::text_output_tokens`.
- *(providers)* **Native Amazon Bedrock, Google Vertex AI Gemini, flagship native depth & 13 compatible presets**:
  - Added native Amazon Bedrock provider crate `siumai-provider-bedrock` and facade feature `aws-bedrock` (`Siumai::builder().aws_bedrock*()`, `bedrock` / `bedrock_embedding` / `bedrock_image` selectors, `Registry` registration), with zero new external dependencies: pure-Rust AWS SigV4 signing (`AWS4-HMAC-SHA256`), dynamic refreshable STS credentials, Amazon Bedrock Bearer API keys (`AWS_BEARER_TOKEN_BEDROCK`), pure-Rust IEEE CRC32 verified AWS binary EventStream decoding, `Converse` / `ConverseStream` (tools, reasoning, `BedrockCachePoint` annotations, structured `outputConfig`, guardrails), Titan & Cohere embeddings, and Nova Canvas / Titan image generation.
  - Deepened Gemini & Vertex AI Gemini GenerateContent with typed hosted tools (`GoogleSearch`, `CodeExecution`, `UrlContext`, `GoogleMaps`), safety settings, media resolution, `cached_content` references, grounding citations, opaque code-execution preservation, and the provider-owned `GeminiCachedContents` context-caching resource (`v1beta/cachedContents`).
  - Added native OpenAI Batches resource (`OpenAiProvider::batches()` across `create`, `retrieve`, `cancel`, `list`, all documented endpoints, `output_expires_after`, and opaque ID segment encoding).
  - Added native Google Vertex AI Gemini support in `siumai-provider-gemini` (additive feature `vertex`) and the facade (`google-vertex-gemini`, `Siumai::builder().google_vertex_gemini*()`, `vertex_gemini*` selectors with dynamic per-request env token rotation), covering Standard Mode (regional and `global` `aiplatform.googleapis.com` with OAuth2 Bearer / dynamic `VertexGeminiTokenSource` across language, SSE streaming, Vertex embeddings `:predict`, and Imagen `:predict`), Express Mode (`x-goog-api-key`), custom endpoints with explicit auth and isolated `ReplayDomain`, and `from_env()`.
  - Added `OllamaProvider`, `LmStudioProvider`, `VllmProvider`, `OpenRouterProvider`, `AzureOpenAiProvider` (with resource `/openai/v1` and legacy deployment validation), `MistralProvider`, `TogetherProvider`, `FireworksProvider`, `PerplexityProvider`, `CerebrasProvider`, `DeepInfraProvider`, `SiliconFlowProvider`, and `NvidiaProvider` inside `siumai-providers-compat`.
- *(server/mcp)* **Full-stack streaming gateways, bidirectional UI tool approvals & MCP quickstarts**:
  - Added Anthropic `/v1/messages` downstream JSON and SSE encoding (`siumai-protocol-anthropic` + `siumai-server/anthropic-sse`, including `encode_language_response_as_anthropic_json`, `encode_language_stream_as_anthropic_sse`, and Axum JSON/SSE helpers with strict usage, `thinking.signature`, and tool-call reconciliation).
  - Added Vercel AI SDK UI Message Stream Protocol v1 (`x-vercel-ai-ui-message-stream: v1`, `UiMessage` conversion with bounded inline `data:` URL decoding, Axum SSE helper, bidirectional tool approval chunks `tool-approval-request` / `tool-approval-response` / `abort`, `extract_ui_approval_decisions`, `project_run_stream_to_ui_chunks`, and `into_run_ui_message_sse_response`) and OpenAI `/v1/chat/completions` SSE projection to `siumai-server`.
  - Added `McpClient::{stdio, stdio_trusted, http, http_with_bearer, tools, tool_set, into_tools, into_tool_set}` quickstarts to `siumai-mcp`.

### Changed

- *(providers)* **Source-compatibility updates from the Wave 10 provider refresh**:
  - `OpenAiSpeechOptions` added `custom_voice_id: Option<String>` (construct with builder methods or `..Default::default()` instead of exhaustive struct literals).
  - `OpenAiTranscriptionOptions::known_speakers` changed from `Vec<OpenAiTranscriptionSpeakerReference>` to `Option<Vec<OpenAiTranscriptionSpeakerReference>>` so per-call `with_known_speakers([])` explicitly clears provider defaults instead of falling back to them.
  - `OpenAiServiceTier` added the `Ultrafast` variant (update exhaustive `match` arms accordingly).
  - `XaiMcpTool::server_url` now stores `XaiMcpSecret` for diagnostic redaction (assign via `.into()` and inspect via `.expose_secret()`).
- *(workspace)* [**breaking**] Consolidated the workspace from 26 legacy crates into **16 focused crates** (including the new native `siumai-provider-bedrock` crate):
  - Merged `siumai-openai-compatible`, `siumai-anthropic-compatible`, and 10 focused vendor crates (`deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs`) behind additive Cargo features in `siumai-providers-compat`, and deduplicated shared auth, configured-client, HTTP, language-codec, and media internals across all 28 single-feature configurations (-2,513 LOC with public API preservation).
  - Absorbed `siumai-provider-google-vertex` into `siumai-provider-anthropic` behind feature `vertex`.
  - Removed production `tokio` dependency from `siumai-core` and gated `tokio-tungstenite` behind `siumai-transport/websocket`.
- *(facade)* [**breaking**] Kept and upgraded `Siumai::builder()` (`SiumaiProviderBuilder`, 1-line `*_from_env()`, `.ollama()`, `.openai_compatible(name, url)?`), deleting 15 duplicated typestate files and 36 `*Stage` root exports.
- *(runtime)* [**breaking**] Removed the v8 durable snapshot, CAS `RunStore`, tool journal, and HMAC approval crypto engine (-14,216 lines) from `siumai-runtime`.
- *(transport)* [**breaking**] Defaulted `HttpTransportRoute` to `SystemProxy` (honoring `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`/`NO_PROXY` with CGI `REQUEST_METHOD` httpoxy guard and IPv6 `NO_PROXY` matching, and enforcing full `EndpointConfig` DNS and peer validation whenever connecting directly). Hardened multi-tenant deployments use `ProviderHttpTransportSettings::strict_direct()` (`Direct`) or `TrustedConnect`. Added typed `with_tls_config(HttpClientTlsConfig)` (preserving DNS/redirect/retry guards) and rejected combining unmanaged `with_custom_client(...)` with `Direct` or `TrustedConnect`.
- *(dependencies)* [**breaking**] Replaced unmaintained `chrono` (`RUSTSEC-2026-0543`) with `jiff` `1` (`jiff::civil::Date` and `jiff::Timestamp`, with `default-features = false, features = ["std", "serde"]`), and upgraded `jsonschema` to `0.64`, `rmcp` to `3.12`, `schemars` to `1.2`, and `syn` (in `siumai-macros`) to `3.0`.

### Fixed

- *(security/runtime/protocols)* Hardened per-step active tool enforcement, duplicate tool-call ID rejection, sequential barriers & per-binding concurrency limits, shared call deadlines & parent cancellation across approvals/tools/repair, provider-enforced tool suppression (`CallOptions::with_tools_disabled`) during structured-output repair, redacted `Debug` across runtime/middleware/error types, single-owner `partial` between `Error` and `LanguageCallError`, `EndpointConfig::public_or_loopback` across all loopback IP ranges (`127.0.0.0/8`, `::1`, `localhost`), Gemini Interactions `store: false` optional lifecycle fields and single trailing `[DONE]` SSE sentinel tolerance, Gemini parallel `functionResponse` coalescing with native `functionCall.id` and scope-bound signed media `thoughtSignature` replay, Vertex embedding batch/dimension and `ReplaySafety::Never` enforcement, and strict Anthropic SSE/JSON usage, thinking signature, and Vercel UI approval lifecycle fidelity. See [the V2 migration guide](https://github.com/YumchaLabs/siumai/blob/v0.11.0/docs/migration/siumai-next.md).

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Added

- *(transport/facade)* support explicitly trusted self-hosted HTTP(S) origins on public, private, and loopback networks through `EndpointConfig::custom`, `OpenAiCompatibleProfile::custom`, and `.unauthenticated()`. Credential audiences, redirect rejection, request confinement, and independent download/proxy guards remain enforced ([#33](https://github.com/YumchaLabs/siumai/issues/33), [#34](https://github.com/YumchaLabs/siumai/pull/34); reported by @longzou).
- *(providers)* refresh dated model advisories for OpenAI, Anthropic, Gemini, DeepSeek, MiniMax, and Groq. Model IDs remain open, and the additions do not expand verified protocol capabilities; see the [model advisory evidence](https://github.com/YumchaLabs/siumai/blob/v0.11.0-beta.12/docs/providers/model-advisories.md).

### Fixed

- *(openai)* emit executable Responses tool-call events exactly once from the final successful response projection, including valid incomplete responses. Preserve failed/cancelled outcomes and their partial text/usage when function arguments are truncated; retain incremental refusal events while merging final refusal content.
- *(protocols)* preserve empty signed Anthropic thinking and Gemini thought signatures, decode Gemini and Alibaba cache usage, and tolerate unknown future Gemini Interactions events until a terminal outcome.
- *(mcp)* atomically order catalog invalidation, discovery publication, and tool admission without holding locks across network calls. Calls admitted before invalidation may finish; later admissions reject the stale catalog. Update the rmcp integration to 3.7.
- *(transport)* reject ambiguous request targets, enforce configured base paths, and resolve relative deadlines at the transport boundary.

### Changed

- *(transcription)* keep ElevenLabs language identification probability in `response.provider["language_probability"]` instead of exposing it as generic transcription confidence; `confidence` is now `None`.

### Security

- *(dependencies)* update the locked HTTP, TLS, async-runtime, certificate-root, and MCP dependency graph to patched releases. The final 320-dependency RustSec audit reports no vulnerability records or warnings; the declared Rust 1.95 MSRV is unchanged.

### Known limitations

- *(websocket)* tungstenite 0.30 can log handshake credentials and message contents at debug/trace levels. Applications using the experimental WebSocket features must keep the `tungstenite` and `tokio_tungstenite` logging targets at `info` or lower verbosity. Siumai does not change the application's global logging configuration; see the [transport contract](https://github.com/YumchaLabs/siumai/blob/v0.11.0-beta.12/docs/architecture/transport-contract.md#websocket-dependency-logging).
- *(websocket)* transport-level split receivers cannot independently flush a queued peer-close acknowledgement. Retaining a split half can retain its socket after session admission is released; close acknowledgement and split socket ownership remain follow-up work for these experimental features.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.10...v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* add typed stages for curated providers (U6)
- *(facade)* restore the typed Siumai provider hub
- *(facade)* demonstrate provider switching (U5)
- *(facade)* add canonical language calls
- *(transport)* add trusted CONNECT routing
- *(facade)* expose direct transport configuration
- add one-shot call deadlines and retry caps
- *(providers)* add Gemini multimodal embedding and Cohere transcription
- *(openai)* [**breaking**] harden Responses WebSocket lifecycle

### Fixed

- *(review)* harden typed facade contracts
- *(review)* harden facade convergence contracts
- *(providers)* refresh audited model contracts
- *(facade)* [**breaking**] expose complete message and OpenAI option types

### Other

- *(facade)* share family call wrapper plumbing
- *(facade)* keep one builder entry point
- *(facade)* teach the typed Siumai hierarchy
- *(facade)* [**breaking**] remove redundant call and runtime helpers (U7)
- *(facade)* complete provider family boundaries (U6)
- *(facade)* prove native and registry interoperability (U5)
- *(example)* reuse canonical language call
- *(facade)* document unified family calls (U6)
- *(facade)* [**breaking**] converge model family APIs
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- *(providers)* adopt shared HTTP transport settings
- *(registry)* remove execution middleware surface
- *(openai)* [**breaking**] privatize Responses WebSocket lifecycle

### Added

- *(facade/core)* Added a typed `Siumai::builder()` provider hub with zero-argument provider selectors, required-input stages, reusable family clients, method-style portable calls, and concrete `provider()`/`model()` access. The six root family modules remain the canonical generic and Registry seam, and separate compile-checked provider-switching and Registry examples demonstrate both paths without reviving a universal client or capability matrix.
- *(core/transport/facade)* Added invocation-relative `CallOptions` timeouts, caller attempt caps,
  the transport-owned `ProviderHttpTransportSettings`, and the curated `siumai::transport`
  configuration/attempt-observation namespace. Relative timeouts resolve once at the outer call
  boundary, while attempt caps can only narrow provider policy and replay proof.
- *(transport/MCP/facade)* Added explicit trusted CONNECT routing for public HTTPS provider and streamable HTTP MCP origins through `HttpTransportRoute`, `ProxyEndpoint`, and optional bounded `ProxyBasicCredential`. Provider settings use `ProviderHttpTransportSettings::with_route(...)`, MCP uses `McpClientConfig::with_http_transport_route(...)`, Direct remains the default, and proxy/origin credentials stay in separate phases. Facade users construct provider routes through `siumai::transport`.

### Changed

- *(core/runtime/facade/transport)* Deepen private language, model-step, tool-dispatch, and family-call
  implementation boundaries while preserving the existing public paths, terminal behavior, and
  checkpoint ownership. The compatibility engines now share transport-owned configured/prebuilt
  source resolution without introducing a universal builder or middleware layer.

- *(facade/runtime)* [**breaking**] Restored the familiar `Siumai::builder().<provider>().<required inputs>.build()?.<family>(model)?` direct-call journey as a typed provider hub. OpenAI `language` is Responses with explicit `chat_completions`; Gemini `language` is Interactions with explicit `generate_content`. Language inputs accept strings, messages, message lists, and complete requests through `LanguageInput`; complete family responses, typed provider intent, and provider-native APIs remain intact.
- *(providers)* [**breaking**] All configured providers and compatibility engines now accept
  stateless HTTP limits, retry policy, connect/call/read timeouts, and payload-free observation
  through `with_http_transport_settings(...)`. Provider WebSocket/Realtime sessions and Alibaba
  video downloads retain independent lifecycle-specific controls.
- *(transport)* Retry observation now reports one correlated structural attempt loop and finishes at buffered response return or stream establishment. Server `Retry-After` advice has a ceiling independent of local backoff. Direct networking still disables environment proxy discovery; trusted CONNECT validates the proxy endpoint/peer and explicitly delegates destination DNS/peer selection without weakening inner TLS, credential audience, replay, deadline, or bounds enforcement.

### Fixed

- *(minimax)* Complete Chat Completions streams at clean EOF only after a validated
  `finish_reason`, preserving streamed tool identity when MiniMax omits the OpenAI `[DONE]`
  sentinel.

### Removed

- *(facade/runtime)* [**breaking**] Removed the `siumai::families` umbrella, seven `*_with_options` helpers, flat root/prelude `*Call` re-exports, bare facade/runtime `generate` and `stream` helpers, and the duplicate `siumai_runtime::AgentInput` type. Use typed family clients for direct calls, root family call builders for generic/Registry code, `Runtime::{generate, stream}` for orchestration, and `LanguageInput`; see the one-step beta.10/intermediate migration map in `docs/migration/siumai-next.md`.
- *(registry)* [**breaking**] Removed `RegistryMiddleware`, its builder/snapshot APIs, facade
  exports, and execution-decoration tests. Registry now owns only deterministic lookup and private
  canonical-route projection; `RegistryModelContext` remains public for typed resolve errors.
- *(providers)* [**breaking**] Removed duplicated provider-level HTTP
  `with_limits`/`with_transport_limits`, retry, connect/call/read timeout, and OpenAI-only observer
  setters. No compatibility aliases, middleware replacement, raw client/custom-fetch hook,
  fallback/cache engine, or OpenTelemetry integration were added.

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.9...v0.11.0-beta.10) - 2026-08-13

### Added

- *(anthropic)* [**breaking**] complete batches and skills lifecycle
- *(anthropic)* [**breaking**] add scoped files and hosted replay
- *(openai)* [**breaking**] deepen native Responses ergonomics
- *(siumai)* expose OpenAI Responses WebSocket surface
- *(provider)* [**breaking**] deepen xAI and Groq media surfaces
- *(provider)* [**breaking**] expand Deepgram and ElevenLabs audio families
- *(provider)* [**breaking**] deepen MiniMax portable and voice surfaces
- *(provider)* [**breaking**] deepen Kimi and ARK surfaces
- *(provider)* [**breaking**] expand flagship and Chinese surfaces
- *(openai)* [**breaking**] add portable families and native resources
- *(gemini)* [**breaking**] add provider-owned product surfaces
- *(gemini)* [**breaking**] add faithful Interactions language
- *(anthropic)* [**breaking**] align current Messages contracts
- *(openai)* [**breaking**] expose native Responses streams
- *(openai)* [**breaking**] add typed Responses tools
- *(core)* [**breaking**] enforce typed stream settlement
- *(core)* [**breaking**] enforce canonical language replay semantics
- *(moonshotai)* [**breaking**] adopt current Kimi model policy
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(deepseek)* [**breaking**] adopt verified V4 model routes
- *(runtime)* [**breaking**] add core-only single-call execution layer
- *(registry)* [**breaking**] rebuild routing and provider facade
- *(openai)* add provider-faithful Responses and Realtime runtime
- [**breaking**] establish provider-faithful family surface

### Fixed

- *(openai)* preserve future provider intent
- *(facade)* make packaged rustdoc self-contained
- *(facade)* export responses wire dialect
- *(openai)* [**breaking**] complete Responses tool contracts
- *(openai)* [**breaking**] align cache and token-count contracts
- *(kimi)* [**breaking**] enforce model constraints and preserve error diagnostics

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- *(openai)* [**breaking**] remove invented request validation
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(core)* [**breaking**] remove runtime model policy
- *(openai)* make Responses settlement dialect-owned
- *(openai)* move prompt cache intent to content annotations
- *(openai)* extract shared execution errors
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- *(core)* [**breaking**] remove premature job abstractions
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- establish Siumai Next architecture baseline

### Added

- Added six Rust-first provider-neutral model-family contracts, configured provider APIs, typed provider options and annotations, an immutable caller-configured Registry, and a provider-neutral runtime for tool loops, structured output, approvals, budgets, and durable runs.
- Added current, narrowly scoped provider surfaces for OpenAI Chat/Responses/Realtime plus
  embedding, image, speech, transcription, and lifecycle resources; Anthropic Messages and native
  resources; Gemini Interactions language/image plus portable embedding/speech and provider-owned
  Files/Veo slices; Alibaba and DeepSeek Chat/Responses/Messages; Moonshot AI and Volcengine ARK;
  MiniMax language/media; xAI language/media/resources; Groq language/audio/MCP; Cohere embedding/
  rerank; and Deepgram and ElevenLabs audio families.
- Added explicit `google-vertex-anthropic` facade and Registry integration without an SDK-owned region or model-availability catalog.
- Added dated native support profiles for Cohere v2 embedding/rerank and Deepgram prerecorded transcription, including current Embed v4, Rerank v4/v3, and Nova-3/Nova-2 model hints.
- Added provider-owned support manifests for composite portable and native surfaces, including an exact Groq transcription claim and a dated facade support matrix.
- Added `siumai-protocol-gemini` as the wire owner for stable-v1 Gemini Interactions.
- Added OpenAI portable embedding, image-generation, buffered-speech, and final-result
  transcription families, plus typed provider-owned Conversations, Files, Vector Stores, and
  Skills lifecycle clients.
- Added provider-owned Anthropic-compatible Messages modes for Alibaba and DeepSeek, plus an
  explicit DeepSeek beta Chat lane for strict tools and assistant-prefix completion.

### Changed

- Rebuilt the unified API as an ergonomic family-level portability layer that preserves provider-direct APIs instead of routing all capabilities through a universal client.
- Moved network execution, retry safety, endpoint validation, sanitized diagnostics, and stream lifecycle into shared transport/protocol owners; compatible providers now reuse bounded Chat/Responses engines with provider-owned dialect policy.
- Made provider construction synchronous and network-free, kept model identifiers open, and separated provider execution from host-owned account, region, availability, pricing, compliance, health, and fallback policy.
- Reduced the base `Provider` trait to canonical identity. `ProviderScope` now describes one execution surface, while each non-empty `ProviderRegistration` family binding owns only its exact scope and factory; alternate modes for one family remain explicit registrations.
- Removed model catalogs and lifecycle policy from Registry execution. Unknown, private, rolling, deprecated, and retired model IDs remain constructible; hosts own allowlists and commercial policy, while providers reject only stable technical request constraints they can prove locally.
- Replaced public route/model/step/call provider-option origins with bounded ordered patches targeted to an opaque configured-provider instance, exact family, API mode, and optional Registry route. Typed explicit intent reaches the wire or fails with a typed structural error; raw body options are provider-owned, exact-target escape hatches and cannot alter authentication, endpoints, signing, or transport.
- Added family projection for combined registrations, opaque configured-instance isolation for sensitive provider options, and typed facade registration errors for native-resource-only configurations.
- Reworked Alibaba construction around caller-supplied workspace/family endpoints and named legacy Singapore opt-ins instead of SDK-maintained regions or a separate DashScope provider identity.
- Added Alibaba's provider-owned Anthropic-compatible Messages mode with explicit endpoint/replay
  ownership, typed thinking and cache annotations, while preserving Responses as the default
  Registry language route and using `max_completion_tokens` for Chat output limits.
- Reduced CI and local automation to focused Python orchestration, repository schema checks, one fast package lane, and one serial workspace/all-features release lane.
- Replaced the image-shaped `GoogleImage*` public surface with product-level `Gemini*` types, moved
  Interactions image encoding and decoding into the protocol crate, and made caller-controlled
  endpoints require a custom replay audience.
- Made `OpenAiProvider::registration()` bind its five portable families while keeping explicit
  Responses and Chat Completions registrations language-only. OpenAI speech now requires an
  explicit voice, and unsupported embedding-dimension overrides fail before transport.
- Made direct and streaming language paths share canonical tool-input, typed failure, terminal
  settlement, replay-identity, and usage semantics. `LanguageResponse` now has one completed-or-
  incomplete termination axis; direct failures use `LanguageCallError`, established failed or
  cancelled streams retain only bounded non-executable partial output, and usage updates declare
  snapshot or delta semantics. Provider-owned replay payloads remain opaque native data instead of
  becoming executable portable tool calls.
- Advanced durable runtime snapshots to schema version 6 for the new language termination, partial
  failure, and exactly-once usage-settlement contracts.

### Removed

- Removed the deprecated Google Imagen `models/*:predict` surface instead of shipping an endpoint scheduled to stop functioning on August 17, 2026.
- Removed the legacy universal client, capability/downcast traits, compatibility builders, completion aliases, duplicate request/response systems, source-shape tests, and the obsolete `siumai-spec`, `siumai-provider-utils`, and `siumai-extras` packages.
- Removed runtime `ModelPolicy`/support-state evaluation, `ProviderRegistration::evaluate`,
  `Registry::evaluate`, the public provider-option origin/layer/merger stack, and the former
  `LanguageResponseStatus`/`FinishReason` terminal axes. Lifecycle warning kinds for unknown,
  deprecated, retired, and rolling-alias models are also removed; inspect provider support evidence
  in host policy instead.
- Removed Azure OpenAI, Amazon Bedrock, AI Gateway, Ollama, Together AI, broad Gemini/Vertex clients, and unverified named compatibility presets from the workspace, facade, and release feature graph.
- Removed provider surfaces that still lack a bounded contract, including Cohere chat, OpenAI
  moderation and broad legacy compatibility resources, unverified compatibility presets, and
  experimental realtime/batch/media operations that are not yet represented by typed provider APIs.

### Migration

- This is an intentionally breaking API reset. Migrate to configured providers, family model traits, typed provider options/annotations, and explicit Registry registrations by following [`docs/migration/siumai-next.md`](https://github.com/YumchaLabs/siumai/blob/v0.11.0/docs/migration/siumai-next.md).

## [0.11.0-beta.9](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.8...v0.11.0-beta.9) - 2026-05-27

### Added

- *(elevenlabs)* add voice edit resources
- *(elevenlabs)* add PVC verification resources
- *(elevenlabs)* add PVC sample resources
- *(elevenlabs)* add PVC voice metadata resources
- *(elevenlabs)* add IVC voice creation
- *(elevenlabs)* add voice delete resources
- *(elevenlabs)* add voice settings resources
- *(elevenlabs)* add pronunciation dictionary download
- *(elevenlabs)* add pronunciation dictionary rule mutations
- *(elevenlabs)* add pronunciation dictionary metadata update
- *(elevenlabs)* add pronunciation dictionary file creation
- *(elevenlabs)* add pronunciation dictionary rule creation
- *(elevenlabs)* add pronunciation dictionary resources
- *(elevenlabs)* add voice resources
- *(elevenlabs)* expose facade audio provider
- *(deepgram)* expose facade provider surface
- *(cerebras)* add openai compatible provider surface
- *(gateway)* add vercel ai gateway provider

### Fixed

- harden feature matrix clippy
- clean ci all-features failures
- preserve hosted tool result ownership
- *(bedrock)* align enterprise provider package surface

### Other

- route legacy content through compat imports
- deepen provider harness contracts
- clarify cancelable stream contract
- refresh provider model catalogs
- retire minimaxi ollama model constants
- narrow facade compat types
- classify compatibility shims
- split video facade helpers
- split image facade helpers
- split prelude facade module
- split experimental facade module
- split facade namespace modules
- narrow tooling facade exports
- guard openai-compatible provider aliases
- narrow retry facade exports
- narrow ui facade exports
- guard google provider facade alias
- scope legacy provider params
- scope prompt data helpers out of unified prelude
- narrow registry and provider utility boundaries
- harden clean architecture boundaries
- isolate legacy content compatibility surface
- deepen provider and bridge module boundaries

### Added

- Added `siumai-provider-utils` as the shared home for AI SDK-style provider/protocol helpers.
- Added explicit content namespaces: `siumai::content::prompt`, `siumai::content::output`, and `siumai::content::compat`.
- Added first-class provider surfaces for Cerebras, Vercel AI Gateway, and ElevenLabs voice/pronunciation-dictionary resources.

### Changed

- Aligned streaming, tool ownership, usage, diagnostics, and unsupported-capability behavior with Vercel AI SDK semantics across spec, core, protocol, bridge, registry, and facade APIs.
- OpenAI Responses now preserves provider-executed hosted tool results, final response text/reasoning replay, cumulative usage snapshots, and private raw diagnostics more consistently.
- Registry and provider construction now prefer family-first handles for language, embedding, image, rerank, speech, transcription, and video models, while compatibility `LlmClient` paths stay scoped to migration and extension use.
- Bridge request normalization and OpenAI-compatible message conversion now preserve existing public helpers while improving provider-specific OpenAI Responses, Chat Completions, Anthropic Messages, Gemini GenerateContent, Perplexity, DeepSeek, xAI, and Mistral behavior.
- Errors shown through normal user-facing APIs are safer by default; raw provider messages, headers, bodies, and request/response details stay in explicit diagnostics paths.
- Legacy `ContentPart` remains available from explicit compatibility namespaces, and high-value production use now imports those paths directly while the broader root-path move remains gated by ADR-0008.

### Removed

- Removed the no-op `SiumaiBuilder` capability flag methods: `with_capability()`, `with_audio()`, `with_embedding()`, and `with_image_generation()`.

### Migration Notes

- New provider/protocol code should import shared helpers from `siumai-provider-utils` instead of older `siumai-core::utils::*` paths.
- Import legacy `ContentPart` from explicit compatibility paths such as `siumai::compat::content::ContentPart` or `siumai::content::compat::ContentPart`.
- Prefer registry family handles and provider-specific builders for stable model execution; keep generic `LlmClient` construction for compatibility or extension-only integration paths.
- Replace removed `SiumaiBuilder::with_*` capability flags with explicit provider builders, registry family handles, or extension modules.

## [0.11.0-beta.8] - 2026-05-18

Stabilization release after `0.11.0-beta.7`. Most chat/text users can upgrade by changing the Cargo
version only. Review the notes below if you use OpenAI-compatible streaming, SiliconFlow, Gemini
Interactions, MCP HTTP, or deprecated beta-era aliases.

### Fixed

- Fixed OpenAI-compatible streaming dropping whitespace and line-break-only text deltas. This fixes
  [#19](https://github.com/YumchaLabs/siumai/issues/19); thanks @longzou for the report.
- Fixed SiliconFlow streaming usage reporting for the built-in preset. This fixes
  [#20](https://github.com/YumchaLabs/siumai/issues/20); thanks @longzou for the report.
- Improved OpenAI and OpenAI-compatible streaming metadata, including final usage and raw finish
  reasons.

### Added

- Added Gemini Interactions request, response, streaming, and reconnect support across the public
  provider paths.
- Added OpenAI support for `gpt-image-2` image models and Responses allowed-tools options.

### Changed

- Updated `siumai-extras` MCP integration to the current streamable HTTP transport and refreshed
  the related examples.
- Aligned more provider package surfaces with the AI SDK-style construction model, including
  OpenAI, Azure, Google Vertex, xAI, and OpenAI-compatible vendors.

### Upgrade Notes

- If you used deprecated beta-era root/prelude/provider aliases, move to registry, model-family
  modules, or `provider_ext::*`.
- If you used `execute_json_request_with_headers(...)`, use `execute_json_request(...)` with
  `HttpExecutionConfig` and `ProviderSpec`.
- If your tests snapshot raw stream chunks, update snapshots that assumed whitespace-only deltas
  were omitted.
- For MCP HTTP integrations, prefer `siumai_extras::mcp::mcp_tools_from_http`.

## [0.11.0-beta.7] - 2026-05-05

This beta focuses on AI SDK compatibility, provider metadata correctness, and making the public
facade easier to use. Most regular chat/text callers should not need code changes, but users who
inspect raw provider metadata, AI SDK projection structs, or serialized compatibility types should
read the upgrade notes below.

### Highlights

- Much broader AI SDK-style facade coverage for text, structured output, embedding, rerank, image,
  video, speech, transcription, tools, telemetry, downloads, JSON helpers, schema helpers, and
  provider utility functions.
- More complete provider response metadata across text, completion, streaming, structured output,
  embedding, rerank, image, video, audio, and transcription helpers.
- Simpler model-family APIs across embedding, image, rerank, speech, transcription, and video:
  helpers now use the canonical `*Model` traits directly, with AI SDK-facing V4 markers reserved
  for provider-contract alignment.
- Stronger OpenAI Responses API and OpenAI-compatible provider alignment, including xAI, Groq,
  DeepSeek, TogetherAI, Perplexity, Alibaba/Qwen, Mistral, Fireworks, MoonshotAI, DeepInfra, and
  Vertex MaaS paths.
- Google Vertex and Anthropic-on-Vertex now have a more complete settings/model surface and better
  image, video, base-url, auth, and metadata behavior.
- Live smoke coverage now verifies OpenAI, Anthropic, Gemini, DeepSeek, and Groq through both
  builder and registry construction paths.

### Migration from `0.11.0-beta.6`

Most chat/text applications can upgrade by changing the Cargo version only. Review the migration
items below if your code implements models, matches stream events, uses struct literals for shared
types, or snapshots serialized responses.

- Replace transitional Rust text-family trait imports such as `TextModelV3` with `TextModel`.
  Use `LanguageModel` for normal text-generation models and reserve `LanguageModelV4` for
  AI SDK provider-contract integrations.
- Prefer the canonical family traits in application generics:
  `TextModel`, `EmbeddingModel`, `ImageModel`, `RerankingModel`, `SpeechModel`,
  `TranscriptionModel`, and `VideoModel`. Only use `ImageModelV4` / `VideoModelV4` when calling
  the explicit AI SDK V4 helper surface or implementing provider-contract adapters.
- If you match stream events directly, read semantic stream data through
  `event.text_delta()`, `event.reasoning_delta()`, `event.finish_usage()`, or
  `event.part_ref()` instead of matching older text/reasoning/tool delta variants or provider
  custom payloads.
- If you construct `Usage` with struct literals or read legacy usage fields directly, switch to
  `Usage::new(...)`, `Usage::builder()`, `prompt_tokens()`, `completion_tokens()`,
  `total_tokens()`, `input_tokens`, and `output_tokens`.
- Update JSON snapshots for AI SDK-aligned public field names and metadata shapes, especially
  `ToolChoice`, `FinishReason`, `Warning`, `Usage`, `ResponseMetadata`, `providerMetadata`, and
  stream parts.
- If you need raw provider envelopes for audit/debugging, opt into the new request/response body
  retention controls instead of parsing formatted debug strings.

The historical migration guide is available through Git history.

### Added

- Added AI SDK-style `generate_text` projection controls, including optional request/response body
  retention for callers that need raw provider envelopes.
- Added AI SDK-style structured output helpers such as `generate_object`, `generate_array`,
  `generate_enum`, schema-less JSON helpers, repair callbacks, and partial JSON parsing utilities.
- Added AI SDK-style result views for embedding, rerank, image, video, speech, transcription, and
  media helpers while keeping the existing provider-owned runtime APIs available.
- Added provider utility helpers for downloads, serial job execution, headers, user-agent suffixes,
  URL support checks, JSON parsing/instruction injection, schema validation, provider references,
  reasoning options, binary/base64 conversion, and tool-name mapping.
- Added more package-level provider settings surfaces, including OpenAI-compatible vendors,
  Anthropic, Cohere, DeepSeek, Groq, xAI, TogetherAI, Google Vertex, Anthropic-on-Vertex, and
  Vertex MaaS.
- Added an Axum text stream response helper in `siumai-extras` for exposing `ChatStream` text as a
  `text/plain; charset=utf-8` HTTP response.
- Added broader unified-prelude exports for shared AI SDK-style types, request options, model call
  options, usage helpers, prompt/message shapes, tools, middleware, and provider factories.

### Changed

- `RequestOptions` are now honored more consistently across facade helpers: retry defaults,
  headers, total timeout, and cancellation are propagated where the underlying runtime supports
  them.
- `ToolChoice` and `FinishReason` now serialize with AI SDK-compatible public values while still
  accepting older Rust/provider spellings on input where possible.
- AI SDK V4-facing provider options, provider metadata, tool results, generated files, warnings,
  usage, and stream part overlays are stricter and closer to upstream shapes.
- OpenAI, Azure, Bedrock, Google Vertex, Anthropic-on-Vertex, Gemini, xAI, Groq, DeepSeek, Ollama,
  and OpenAI-compatible provider paths now preserve more raw usage, finish reason, source,
  hosted-tool, and response metadata.
- Streaming now uses AI SDK-style `ChatStreamPart` as the canonical public stream model for text,
  reasoning, tools, usage, sources, and metadata.
- Rust model-family trait names are now consistent: `TextModel`, `EmbeddingModel`, `ImageModel`,
  `RerankingModel`, `SpeechModel`, `TranscriptionModel`, and `VideoModel` are the primary public
  extension points.
- Google Vertex Gemini image generation now uses the Gemini content-generation path for Gemini
  image models, with provider-specific image options scoped to the Vertex provider options lane.

### Fixed

- Fixed many cases where provider request or response metadata was dropped from `generate_text`,
  structured output, completion, streaming, audio, image, embedding, and rerank helpers.
- Fixed missing response bodies and response headers on several OpenAI, OpenAI-compatible, Google,
  Cohere, Bedrock, TogetherAI, and completion paths.
- Fixed streaming metadata loss on synthetic stream endings and improved streamed usage/finish
  reason preservation across providers.
- Fixed several OpenAI Responses API hosted-tool event mappings, including web/file search,
  computer use, code interpreter, MCP, local shell, apply-patch, and image generation stream parts.
- Fixed provider-specific JSON response format, structured output, reasoning, thinking, prompt
  cache, usage, and citation handling for multiple OpenAI-compatible vendors.
- Stabilized the live provider smoke test so it is less sensitive to model sampling and token
  budget differences.

### Upgrade Notes

- Google Vertex Gemini image requests now reject unsupported mask and multi-image count settings on
  the Gemini image path instead of silently routing them through the wrong provider mode.
- Live provider smoke tests now default Gemini to `gemini-2.5-flash-lite` and retry transient
  network/provider errors. Set `SIUMAI_ENV_SMOKE_STRICT=1` to fail instead of self-skipping known
  account, region, or quota denials.

## [0.11.0-beta.6] - 2026-03-24

### Highlights

- Fearless Refactor V3 introduces family-first Rust APIs (`siumai::{text,embedding,image,rerank,speech,transcription}`) while moving legacy method-style entry points into an explicit compatibility module (`siumai::compat`).
- The recommended construction path now clearly favors registry/config-first provider clients; builder-style entry points remain available as migration-friendly compatibility conveniences.
- Advanced bridge/gateway support becomes much more usable, with request normalization plus cross-protocol request/response/stream transcoding for proxy and gateway scenarios.
- Provider parity improved across native and OpenAI-compatible integrations, so facade, registry, and direct provider clients behave more consistently.
- Family calls now support richer per-call overrides, and config-first providers can attach interceptors and model middlewares directly from `*_Config`.

### Added

- Model-family V3 traits in `siumai-core` for text, embedding, image, rerank, speech, and transcription.
- New family API modules in the `siumai` facade: `siumai::{text,embedding,image,rerank,speech,transcription}`.
- `siumai::tooling`, a runtime tool surface that binds tool schemas to executable handlers for orchestrator/tool-loop workflows.
- `siumai::compat`, an explicit home for legacy compatibility entry points.
- Per-request `HttpConfig` overrides (headers + timeout), including streaming requests.
- Convenience methods on `dyn LlmClient` for full chat requests: `chat_request` and `chat_stream_request`.
- Experimental bridge APIs for inbound request normalization and outbound response/stream transcoding, with customization hooks for hosted tools and gateway adapters.
- Axum gateway runtime and policy helpers, plus reference examples for OpenAI, Anthropic, Gemini, and cross-protocol proxy flows.
- Broader config-first constructors/helper aliases across native and OpenAI-compatible providers, with more consistent exposure of provider params and metadata on the facade.
- OpenAI Responses WebSocket session helpers, including incremental sessions, remote cancellation, and recovery/fallback controls.
- Public batch embedding helpers for Gemini and Vertex models.

### Changed

- Documentation and examples now consistently prefer registry/config-first construction and family APIs for inference (for example, `text::generate`).
- Focused provider wrapper packages, provider factories, and handle routing were aligned so text/image/rerank/embedding flows behave more consistently across registry, facade, and direct provider construction paths.
- Provider request normalization and default base URL behavior are more consistent across facade, registry, and gateway paths.

### Deprecated

- `Siumai::builder()` remains available, but is deprecated as the primary construction style. Prefer `registry::global().language_model("provider:model")` or `*Client::from_config(...)` for new code.

### Fixed

- Streaming and bridge fidelity across OpenAI Responses/Chat, Anthropic, Gemini, and Vertex now preserves more wire-level details, including finish reasons, citations, reasoning metadata, approval items, provider tool results, and web/file search source identity.
- Structured output mapping and JSON-repair/content-filter handling are more reliable across both provider-native and bridged responses.
- OpenAI defaults no longer leak Responses-only settings into non-chat requests; audio fallback defaults and chat default backfilling were corrected.
- Family-model and registry paths now preserve per-request config, capability forwarding, and parity for embedding/image/rerank flows more reliably.

### Migration guide

- The historical migration guide is available through Git history.

## [0.11.0-beta.5] - 2026-01-15

### Highlights

- The public API is explicitly Vercel-aligned and fixed to the 6 stable model families: Language / Embedding / Image / Rerank / Speech (TTS) / Transcription (STT).
- Provider-specific features (web search, file search stores, thinking replay, etc.) are **extensions by design**: provider-hosted tools (`hosted_tools::*`) + `providerOptions` + typed `provider_ext::*`.
- Gemini now supports a clean Vertex AI setup (regional base URL helper, ADC token provider, and resource-style model id normalization).
- Fearless refactor phase: workspace split into `siumai-core` (runtime/types/standards), provider crates (`siumai-provider-*`), and `siumai-registry` (factories/handles); `siumai` remains the recommended facade crate.

### Breaking changes

- Unified web search was removed. Use provider-hosted tools instead:
  - OpenAI: `siumai::hosted_tools::openai::web_search()` (Responses API via `OpenAiOptions::with_responses_api`)
  - Anthropic: `siumai::hosted_tools::anthropic::web_search_20250305()`
  - Gemini: `siumai::hosted_tools::google::*` (e.g. `google_search()`, `file_search()`)
- `siumai::providers::<provider>::*` is now a stable alias for `siumai::provider_ext::<provider>::*` (Vercel-aligned).
  - Use `siumai::prelude::unified::*` for the unified surface.
  - Use `siumai::provider_ext::<provider>::*` for provider-specific APIs.
  - For protocol-layer helpers, use `siumai::experimental::*` (advanced) or depend on the relevant provider crate directly (e.g. `siumai-provider-openai`).
- The facade surface was tightened to reduce accidental cross-layer coupling.
  - Removed stable entry points: `siumai::{types,traits,error,streaming}::*`
  - Prefer: `use siumai::prelude::unified::*;`
  - For non-unified extension capabilities: `use siumai::extensions::*;` + `use siumai::extensions::types::*;`
- `LlmBuilder` is no longer re-exported from `siumai::prelude::unified::*` (breaking).
  - Prefer `registry::global()` for new code, or use builder-style construction via `Siumai::builder()` (unified) / `Provider::<provider>()` / `siumai::provider_ext::<provider>::*` (provider-specific).
- Provider-specific capability traits were removed from the core surface (e.g. `traits::{OpenAiCapability, AnthropicCapability, GeminiCapability, ...}`).
  - Use `siumai::prelude::unified::*` for the stable surface, and `siumai::prelude::extensions::*` / `siumai::provider_ext::<provider>` for opt-in provider-specific features.
- 鈥淎udio鈥?is no longer a first-class unified family: prefer `SpeechCapability` (TTS) and `TranscriptionCapability` (STT).
  - For OpenAI SSE audio/transcript streaming, use provider extensions: `siumai::provider_ext::openai::{speech_streaming, transcription_streaming}`.
- OpenAI鈥檚 public API does not expose a rerank endpoint.
  - If you call rerank with the default OpenAI base URL (`https://api.openai.com/v1`), Siumai returns `UnsupportedOperation`.
  - For rerank, use a rerank-capable provider (e.g. `cohere`, `togetherai`, `bedrock`) or an OpenAI-compatible vendor that exposes `/rerank` (e.g. `siliconflow`).
- Vertex base URL helper now prefers the regional host (`https://{location}-aiplatform.googleapis.com`); if you hardcoded `https://aiplatform.googleapis.com` you may want to update.

### Added

- New unified prelude modules:
  - `siumai::prelude::unified::*` (6 model families only; recommended for new code)
  - `siumai::prelude::extensions::*` (non-family capabilities; opt-in)
- Registry handles for all six model families:
  - `registry.reranking_model(..)`, `registry.speech_model(..)`, `registry.transcription_model(..)`
- Local test tier scripts for faster iteration during fearless refactors:
  - `./scripts/test-fast.sh`, `./scripts/test-smoke.sh`, `./scripts/test-full.sh`
- M1 鈥渃ore trio鈥?smoke scripts (fixture audit + transcoding + tool-loop gateway):
  - Windows: `./scripts/test-m1.bat`
  - Unix: `./scripts/test-m1.sh`
- Historical split-phase architecture documents were consolidated into the current guides under
  `docs/architecture/`.
- Vertex (Gemini) example:
  - `siumai/examples/04-provider-specific/google/vertex_chat.rs` (`--features "google gcp"`)
- Vercel-aligned provider-hosted tools (provider-executed tools)
  - OpenAI Responses API: `hosted_tools::openai::{web_search,web_search_preview}`
  - Anthropic Messages: `hosted_tools::anthropic::web_search_20250305`
  - Gemini: `hosted_tools::google::{google_search,file_search,code_execution,url_context,enterprise_web_search}`
- OpenAI provider extensions (non-unified streaming)
  - TTS SSE audio streaming: `siumai::provider_ext::openai::speech_streaming::tts_sse_stream`
  - STT SSE transcript streaming: `siumai::provider_ext::openai::transcription_streaming::stt_sse_stream` (see `examples/04-provider-specific/openai/stt_sse_streaming.rs`)
- Anthropic provider extension example
  - Thinking replay: `examples/04-provider-specific/anthropic/thinking-replay-ext.rs`
- Gateway/proxy streaming utilities (Vercel-aligned `parseStreamPart` / `formatStreamPart` concept):
  - Stream encoders: `siumai::experimental::streaming::{encode_chat_stream_as_sse, encode_chat_stream_as_jsonl}` (serialize `ChatStreamEvent` back into provider-native wire formats)
  - Non-streaming JSON encoders: `siumai::experimental::encoding::{JsonResponseConverter, encode_chat_response_as_json}` (serialize `ChatResponse` back into provider-native JSON responses)
  - Bidirectional SSE support for proxying:
    - OpenAI Responses SSE stream serialization (Vercel-aligned `openai:*` stream parts)
    - OpenAI-compatible Chat Completions SSE stream serialization
    - Gemini GenerateContent SSE stream serialization
  - Cross-provider stream part bridge for gateway output:
    - `siumai_core::streaming::OpenAiResponsesStreamPartsBridge` (maps `gemini:*` / `anthropic:*` custom parts into `openai:*` parts)
  - Fixture drift audit script (against `repo-ref/ai`): `./scripts/audit_vercel_fixtures.py`
- Historical provider parity reports and workstream journals were removed from the active
  documentation tree; released behavior remains documented by this changelog and Git history.

### Changed

- OpenAI-compatible builder `provider_specific_config` is now applied to chat requests via the compat adapter layer.
- Model listing and model retrieval endpoints are now spec-driven (`ProviderSpec::{models_url, model_url}`) to support non-OpenAI routes (e.g. Anthropic `/v1/models`, Ollama `/api/tags`) without provider-specific URL plumbing.
- Advanced orchestrator examples are now maintained under `siumai-extras/examples/*` (the `siumai` facade focuses on low-level provider/client APIs).
- HTTP execution now supports an injectable transport (`fetch` / `HttpTransport`) across providers, including streaming use-cases (gateway parity with Vercel's `fetch(customTransport)`).
- OpenAI moderation now defaults to `omni-moderation-latest` when no model is provided.
- Gateway/proxy streaming policies are now explicit:
  - Typed stream parts that cannot be represented in a target wire format follow `UnsupportedStreamPartBehavior` (drop in strict mode, lossy text downgrade in `AsText` mode), including `tool-approval-request`, `raw`, and `file` parts.
- Gateways can also transcode non-streaming results into provider JSON responses:
  - `siumai-extras::server::axum::{to_transcoded_json_response, TargetJsonFormat}`

### Deprecated

- `AudioCapability` (compat trait): prefer `SpeechCapability` + `TranscriptionCapability` on the unified surface.
- `ModelListingCapability`, `ModerationCapability`, `FileManagementCapability` on the top-level: prefer `siumai::prelude::extensions::*`.

### Removed

- Legacy unified web search types and helpers:
  - `siumai::types::web_search` (`WebSearchConfig` etc.)
  - `siumai-extras::web_search`
- Provider-specific capability traits from the core surface:
  - `traits::{OpenAiCapability, AnthropicCapability, GeminiCapability, ...}`
  - Use `siumai::provider_ext::<provider>`, provider-hosted tools (`siumai::hosted_tools::<provider>`), and `providerOptions` instead.
- Dedicated vision compatibility:
  - `VisionCapability`, `VisionCapabilityProxy`, `Siumai::vision_capability()`,
    `SiumaiBuilder::with_vision()`, `ImageGenRequest`, `ImageResponse`, `VisionRequest`, and
    `VisionResponse`
  - Use multimodal chat messages for image understanding and image-family APIs for image creation.
- Low-level HTTP helper `execute_json_request_with_headers`:
  - Use `HttpExecutionConfig` + `execute_json_request` and a `ProviderSpec` with a stable
    `build_headers()` implementation.
- Deprecated registry speech-handle inherent method `SpeechModelHandle::text_to_speech(...)`:
  - Use `SpeechModel::synthesize(...)` for raw `TtsResponse` values or
    `siumai::speech::synthesize(...)` for helper results.
- Deprecated `SiumaiBuilder::provider(ProviderType)`:
  - Use `.provider_id("...")` or provider-specific builder helpers such as `.openai()`.
- `OpenAiCompatibleSpec` (legacy fallback): use `OpenAiCompatibleSpecWithAdapter` (adapter-injected spec only).

### Fixed

- Gemini base URL defaults are now consistent across protocol and provider metadata (`https://generativelanguage.googleapis.com/v1beta`).
- Gemini Vertex AI URLs now accept resource-style model names (e.g. `models/gemini-2.0-flash`) and normalize them to prevent duplicate `/models/...` segments.
- Gemini tool result encoding is now Vercel-aligned (tool role maps to `function_call_output`/`functionResponse`; assistant URL-based `fileData` is rejected).
- Vertex `base_url_for_vertex(...)` now prefers the regional host (`https://{location}-aiplatform.googleapis.com`) to match official docs (location `global` still uses `https://aiplatform.googleapis.com`).
- Vertex enterprise auth now auto-enables ADC bearer token wiring (and does not overwrite user-provided `Authorization` headers), matching Vercel behavior.
- Vertex Imagen requests in API-key mode now append `?key=...` to the endpoint URL (Vercel parity).
- Anthropic on Vertex now matches Vercel request shaping:
  - Uses `:rawPredict` / `:streamRawPredict` (instead of `?alt=sse`)
  - Injects `anthropic_version: "vertex-2023-10-16"` and omits the `model` field from the request body
- Anthropic orchestrator steps now forward `providerMetadata.anthropic.container.id` into `providerOptions.anthropic.container.id` automatically.
- OpenAI rerank response parsing no longer panics on missing optional fields (runtime unwrap removal).
- OpenAI Responses API now matches Vercel warning semantics:
  - `conversation` and `previousResponseId` may both be sent (warning emitted instead of hard error).
  - Unsupported standardized settings (`seed`, `topK`, `stopSequences`, penalties) are ignored with warnings.
- OpenAI transcription SSE streaming now preserves accumulated deltas when the stream ends via `[DONE]`/EOF (best-effort `Done.text`).
- Gemini/Anthropic system instruction semantics are now Vercel-aligned (system/developer messages must appear at the beginning; provider-specific exceptions handled internally).
- Anthropic streaming metadata is preserved and surfaced via `provider_metadata["anthropic"]` (thinking replay signatures, redacted thinking, and normalized sources/citations).
- SSE decoding is stricter for JSON payloads (invalid frames no longer silently corrupt downstream state).
- CI no longer depends on `zsh` for local test scripts (`./scripts/test-*.sh` now use `bash`).
- CI clippy steps no longer build examples (reduces disk pressure and avoids `No space left on device` in runners).
- `MessageContent::Json` now downgrades to text where the provider does not define an input JSON content part (compile-clean across feature matrices).

### Migration guide (beta.5)

- The historical migration guide is available through Git history.
- If you used unified web search, switch to provider-hosted tools:
  - OpenAI: `siumai::hosted_tools::openai::web_search()` + Responses API (`OpenAiOptions::with_responses_api`)
  - Anthropic: `siumai::hosted_tools::anthropic::web_search_20250305()`
  - Gemini: `siumai::hosted_tools::google::google_search()` / `file_search()` / `url_context()` / `enterprise_web_search()`
  - Current provider extension policy is documented under `docs/architecture/`.
- If you want the smallest stable API surface, prefer `use siumai::prelude::unified::*;` and only opt into extensions when needed.
- If you previously relied on provider-specific capability traits, prefer `siumai::provider_ext::<provider>` or downcast via `Siumai::downcast_client::<T>()` for typed provider APIs while still constructing via the unified builder.

## [0.11.0-beta.4] - 2025-12-03

### Added

- Provider factories for Anthropic on Vertex AI and MiniMaxi
  - New factory types: `AnthropicVertexProviderFactory`, `MiniMaxiProviderFactory`
  - Both fully support the shared `BuildContext` (HTTP client/config, tracing, middlewares, retry)
- Default registry factory wiring
  - `registry::helpers::create_registry_with_defaults()` now pre-registers factories for:
    - Native providers: `openai`, `anthropic`, `anthropic-vertex`, `gemini`, `groq`, `xai`, `ollama`, `minimaxi`
    - All built-in OpenAI-compatible providers (DeepSeek, SiliconFlow, OpenRouter, Together, Fireworks, etc.)
- `siumai-extras` workflow and memory abstractions
  - New `WorkflowBuilder<M>` + `Workflow<M>` on top of `Orchestrator<M>` and `ToolLoopAgent<M>`
  - Semantic worker role helpers and constants: `WORKER_PLANNER`, `WORKER_CODER`, `WORKER_RESEARCHER`
  - Pluggable `WorkflowMemory` trait and in-process `InMemoryWorkflowMemory` implementation
  - Example `workflow_planner_coder` showing planner + coder + in-memory memory using OpenAI
- Unified structured output decoding helpers in `siumai-extras`
  - `structured_output::OutputDecodeConfig` used by high-level object helpers, agents, orchestrator, and workflows
  - Shared JSON repair, shape hints, and optional JSON Schema validation (via `schema` feature)

### Changed

- Base URL override semantics for native providers
  - Custom `base_url` values for OpenAI, Gemini, Anthropic, Ollama, xAI, and MiniMaxi are now treated as full API prefixes
  - When a custom `base_url` is set, Siumai no longer appends provider default paths such as `/v1` or `/v1beta`; callers must include any required path segments explicitly
  - Default base URLs (e.g. `https://api.openai.com/v1`, `https://generativelanguage.googleapis.com/v1beta`) are still used when no override is provided
- Unified construction path for `SiumaiBuilder` and Registry
  - `SiumaiBuilder::build()` no longer calls provider helpers directly
  - Instead, it builds a `BuildContext` and delegates to the corresponding `ProviderFactory::language_model_with_ctx()`
  - Ensures that HTTP config, custom `reqwest::Client`, API keys, base URLs, tracing, interceptors, middlewares, and retry options behave identically across:
    - `Siumai::builder()...build()`
    - `registry::global().language_model("provider:model")`
- Anthropic / Gemini / Groq / xAI / Ollama / MiniMaxi registry factories
  - All providers now construct clients via the shared helper functions in `registry::factory` (or their own config/client types) using `BuildContext`
  - Registry-level HTTP interceptors and model middlewares are consistently installed across all clients
- Retry option propagation (builder + registry)
  - `BuildContext.retry_options` is now applied uniformly to all supported providers (OpenAI, Anthropic, Anthropic Vertex, Gemini, Groq, xAI, Ollama, MiniMaxi, and all OpenAI-compatible adapters)
  - `Siumai::builder().with_retry(...)` and `RegistryOptions.retry_options` configure the underlying provider clients via their unified `set_retry_options` / `with_retry` APIs, rather than adding separate ad hoc layers
- Siumai outer retry wrapper semantics
  - `SiumaiBuilder::build()` no longer automatically wraps the resulting `Siumai` instance in an additional retry layer
  - Recommended usage: configure retry via the builder or registry; `Siumai::with_retry_options(...)` remains available as an explicit, opt-in wrapper for advanced scenarios
- Orchestrator and high-level object helpers moved to `siumai_extras`
  - `siumai::orchestrator::*` and `siumai::highlevel::object::*` are now provided by `siumai_extras::orchestrator` and `siumai_extras::highlevel::object`
  - Core `siumai` focuses on low-level provider/client APIs; application-level workflows (agents, structured objects with schema validation) live in `siumai_extras`
- `siumai-extras` structured output API clean-up
  - Renamed extras-side decode config from `StructuredOutputConfig` to `OutputDecodeConfig` to clarify separation from provider-native structured output configs (e.g., OpenAI)
  - High-level `generate_object` / `stream_object`, `ToolLoopAgent` structured output, `Orchestrator::run_typed`, and `Workflow::run_typed` are all backed by the same decode pipeline
- Orchestrator / workflow ergonomics
  - Added `tool_choice(...)` and `active_tools(...)` builders on `OrchestratorBuilder`, `Orchestrator`, and `WorkflowBuilder`
  - These are thin sugar over `prepare_step`, mirroring Vercel AI SDK's `toolChoice` / `activeTools` for common cases
- Provider registry metadata
  - Added a native `anthropic-vertex` entry (with alias `google-vertex-anthropic` and `claude` model prefix) to align routing between builder and registry

### Removed

- Deprecated top-level helper modules from the core crate
  - Removed `siumai::benchmarks`; benchmarking and diagnostics helpers now live in `siumai-extras` or in user code
  - Removed the `siumai::telemetry` shim; telemetry is now wired via `siumai::experimental::observability::telemetry` in the core crate and `siumai-extras::telemetry` for subscriber setup

## [0.11.0-beta.3] - 2025-11-09

### Added

- Unified model-level middleware on `Siumai::builder()`
  - New APIs: `add_model_middleware(...)`, `with_model_middlewares(...)`
  - Auto middlewares now also apply to the unified builder path
- OpenTelemetry 0.31 compatibility
  - Switch to `SdkTracerProvider`, use `Resource::builder_*`, update `PeriodicReader::builder(...)`
  - Updated example under `siumai-extras/examples/opentelemetry_tracing.rs`

### Changed

- MiniMaxi moved to factory flow for consistency
  - Middlewares and interceptors are installed uniformly across all providers
- Consolidated builder helpers and advanced HTTP options
  - Shared utilities for API key/base URL/model normalization
  - Parity of advanced HTTP options between `Siumai::builder()` and `LlmBuilder`

### Fixed

- Applied gzip/brotli/cookie_store flags when building HTTP client
- Correct model propagation for OpenAI鈥慶ompatible in unified builder
- Env var loading for OpenAI鈥慶ompatible (`{PROVIDER_ID}_API_KEY`)
- Default/alias model handling across providers

## [0.11.0-beta.2] - 2025-11-08

### Added

- MiniMaxi provider support with multi-modal capabilities (text, speech, image generation).
- **Gemini File Search (RAG) support** - Provider-specific implementation for Gemini's File Search API
  - File Search Store management (create, list, get, delete)
  - Example: `siumai/examples/04-provider-specific/google/file_search.rs`

## [0.11.0-beta.1] - 2025-10-28

This beta delivers a major refactor of module layout, execution/streaming, and provider integration. Design inspired by Cherry Studio鈥檚 transformer design and the Vercel AI SDK鈥檚 adapter architecture.

### Added

- Provider Registry and model handles (`siumai/src/registry/*`)
  - Unified string-based `provider:model` resolution with LRU caching and optional TTL
  - Customizable registry options (middlewares, interceptors, retry)
- HTTP Interceptors (`execution::http::interceptor`)
  - Request/response hooks and SSE event observation
  - Built-in `LoggingInterceptor`
- Execution layer and middleware system (`execution::{executors,transformers,middleware}`)
  - Auto middlewares based on provider/model (defaults/clamping/reasoning extraction)
- Orchestrator rework (`siumai-extras/src/orchestrator/*`)
  - Multi-step tool calling, agent pattern, tool approval, streaming tool execution
  - See examples under `siumai/examples/03-advanced-features/orchestrator/`
- High-level object APIs (`siumai_extras::highlevel::object`)
  - `generate_object` / `stream_object` for provider-agnostic typed JSON outputs
  - Optional JSON repair and schema validation; partial object streaming
- `siumai-extras` crate
  - Optional features: `schema`, `telemetry`, `opentelemetry`, `server`, `mcp`
- Example rework (`siumai/examples/`)

### Changed

- Workspace split into `siumai` and `siumai-extras`.
- Unified streaming events (start/delta/usage/end); improved UTF鈥?-safe chunking and tag extraction.
- Unified retry facade (`retry_api`) with idempotency and 401 token refresh retry.
- OpenAI鈥慶ompatible providers consolidated via adapter; consistent transformers/executors paths.
- Clippy cleanups; boxed large enum variants internally (minor internal breaking).

### Removed

- Top-level `examples/` moved to `siumai/examples/`.
- Removed obsolete `docs/openapi.documented.yml`.

### Fixed

- Ensure `before_send_hook` is correctly applied across providers.
- UTF鈥? safety: tag extraction, string slicing, streaming chunk boundaries, and token masking.
- Reliability fixes in streaming, headers, and parameter mapping; expanded fixture-based tests.

### Known Issues

- OpenAI Responses API `web_search` is not implemented; calling returns `UnsupportedOperation`.

### Stability

- This is a beta pre-release; minor API adjustments may follow.

### Roadmap

- Starting with `0.11.0-beta.5`, the workspace will be split into multiple crates (core / providers / extras) to mirror the architectural separation already present in the code. The `0.11.0-beta.4` release focuses on closing the feature loop and stabilizing the unified crate API before this split.

### API Keys and Environment Variables

- OpenAI: `.api_key(..)` or `OPENAI_API_KEY` (env fallback)
- Anthropic: `.api_key(..)` or `ANTHROPIC_API_KEY` (env fallback)
- Groq: `.api_key(..)` or `GROQ_API_KEY` (env fallback)
- Gemini: `.api_key(..)` or `GEMINI_API_KEY` (env fallback)
- xAI: `.api_key(..)` or `XAI_API_KEY` (env fallback)
- Ollama: no API key (local service, default `http://localhost:11434`)
- OpenAI鈥慶ompatible via Builder: `.api_key(..)` or `{PROVIDER_ID}_API_KEY`
- OpenAI鈥慶ompatible via Registry: reads `{PROVIDER_ID}_API_KEY` (e.g., `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`)

### Migration Guide

#### Tracing Subscriber Initialization

**Before (v0.10.3 and earlier):**

```rust
use siumai::tracing::{init_default_tracing, init_debug_tracing, TracingConfig, OutputFormat};

// Initialize with default configuration
init_default_tracing()?;

// Or with custom configuration
let config = TracingConfig::builder()
    .log_level_str("debug")?
    .output_format(OutputFormat::Json)
    .build();
init_tracing(config)?;
```

**After (v0.11.0):**

Option 1: Use `siumai-extras::telemetry` for advanced configuration:

```rust
use siumai_extras::telemetry;

// Add to Cargo.toml:
// For the beta release:
// siumai-extras = { version = "0.11.0-beta.3", features = ["telemetry"] }

// Initialize with default configuration
telemetry::init_default()?;

// Or with custom configuration
let config = telemetry::SubscriberConfig::builder()
    .log_level_str("debug")?
    .output_format(telemetry::OutputFormat::Json)
    .build();
telemetry::init_subscriber(config)?;
```

Option 2: Use `tracing-subscriber` directly for simple cases:

```rust
// Add to Cargo.toml:
// tracing-subscriber = "0.3"

// Simple console logging
tracing_subscriber::fmt::init();
```

#### JSON Schema Validation

**Before:**

```rust
// Schema validation was not available in core siumai
```

**After:**

```rust
use siumai_extras::schema;

// Add to Cargo.toml:
// For the beta release:
// siumai-extras = { version = "0.11.0-beta.3", features = ["schema"] }

// Validate JSON against schema
schema::validate_json(&instance, &schema)?;

// Or use the validator for multiple validations
let validator = schema::SchemaValidator::new(&schema)?;
validator.validate(&instance)?;
```

#### MCP Integration (NEW)

MCP integration is now available as an optional feature in `siumai-extras`:

```toml
[dependencies]
siumai = { version = "0.11", features = ["openai"] }
siumai-extras = { version = "0.11", features = ["mcp"] }
```

**Quick Start:**

```rust
use siumai::prelude::unified::*;
use siumai_extras::mcp::mcp_tools_from_stdio;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Connect to MCP server
    let (tools, resolver) = mcp_tools_from_stdio("node mcp-server.js").await?;

    // 2. Create model (registry is recommended for new code)
    let model = registry::global().language_model("openai:gpt-4o-mini")?;

    // 3. Use with orchestrator
    let (response, _) = siumai_extras::orchestrator::generate(
        &model,
        messages,
        Some(tools),
        Some(&resolver),
        vec![siumai_extras::orchestrator::step_count_is(10)],
        Default::default(),
    ).await?;

    Ok(())
}
```

**Supported Transports:**

- **Stdio**: `mcp_tools_from_stdio("node server.js")` - Local development
- **SSE**: `mcp_tools_from_sse("http://localhost:8080/sse")` - Remote servers
- **HTTP**: `mcp_tools_from_http("http://localhost:3000/mcp")` - Stateless

**Documentation:**

- Integration examples: `siumai-extras/examples/`
- API reference: `https://docs.rs/siumai-extras/latest/siumai_extras/mcp/`
- Examples: `siumai-extras/examples/mcp-stdio-tools.rs`

## [0.10.3] - 2025-10-10

### Added

- Unified retry API `retry_api` (`retry`, `retry_for_provider`, `retry_with`).
- Builder-level retry options: `with_retry(...)` for `Siumai` and provider builders (OpenAI, Gemini, Anthropic, Groq, xAI, Ollama, OpenAI-compatible).
- Convenience methods: `chat_with_retry`, `ask_with_retry` on `ChatExtensions`.
- Stream processor: overflow handler now accepts closures.

### Deprecated

- `retry_strategy` (planned removal in 0.11).

### Changed

- SiliconFlow and OpenRouter now use the OpenAI-compatible adapter path.
- Simplified tracing guard type and provider identification; removed an unused `Siumai` field.

### Fixed

- Responses API `web_search` now returns `UnsupportedOperation` when not implemented.

### Migration

- Replace `retry_strategy` usage with the unified `retry_api` facade:
  - Use `retry`, `retry_for_provider`, or `retry_with(RetryOptions::...)`.
  - Prefer builder-level `with_retry(...)` for chat operations (applies to Siumai and provider builders).
- `retry_strategy` is deprecated and will be removed in `0.11`.

## [0.10.2] - 2025-10-04

- Unified HTTP client across providers, exposed fine-grained HTTP options on SiumaiBuilder, added with_http_client for Gemini/Custom, and updated docs/examples.

## [0.10.1] - 2025-09-14

### Fixed

- **OpenAI StreamDelta Thinking Field Support** - Fixed #7: Added unified thinking field priority handling (reasoning_content > thinking > reasoning) to OpenAI StreamDelta, matching OpenAI-compatible adapter behavior for consistent thinking content processing across all providers
- **OpenAiCompatibleBuilder Base URL Configuration** - Fixed #7: Added base_url() method to OpenAiCompatibleBuilder enabling custom base URLs for self-deployed OpenAI-compatible servers, alternative endpoints, and local development scenarios

## [0.10.0] - 2025-08-29

### Added

- **Provider-Specific Embedding Configurations** - Added type-safe embedding configuration options for each provider (GeminiEmbeddingOptions with task types, OpenAiEmbeddingOptions with custom dimensions, OllamaEmbeddingOptions with model parameters) through extension traits, enabling optimized embeddings while maintaining unified interface
- **Enhanced ChatMessage System** - Improved ChatMessage with better serialization/deserialization support
- **OpenAI-Compatible Adapter System** - Completely refactored OpenAI-compatible provider system with centralized configuration through unified registry system, supporting 36 providers: DeepSeek, OpenRouter, Together AI, Fireworks, Perplexity, Mistral, Cohere, Zhipu, Moonshot, Doubao, Qwen, 01.AI, Baichuan, SiliconFlow (with comprehensive chat, embeddings, image generation, and document reranking capabilities), Groq, xAI, GitHub Copilot, GitHub Models, Nvidia, Hyperbolic, Jina AI, VoyageAI, StepFun, MiniMax, Infini AI, ModelScope, Hunyuan, Baidu Cloud, Tencent Cloud TI, Xirang, 302.AI, AiHubMix, PPIO, OcoolAI, Poe, and enhanced OpenAI-compatible builder with comprehensive HTTP configuration support including timeout, proxy, and custom headers.
- **Secure Debug Trait Implementation** - Implemented custom Debug trait for all client types with complete sensitive information hiding (API keys, tokens) using clean `has_*` flags instead of masked values, providing production-safe debugging output.

### Fixed

- **StreamStart Event Generation** - Fixed missing StreamStart events in streaming responses across all providers, now properly emitting metadata (id, model, created, provider, request_id) at stream beginning. Implemented multi-event emission architecture that preserves all content while ensuring StreamStart events.

### Changed

- **Streaming Architecture** - Refactored streaming traits to support multi-event emission (breaking change for internal APIs only, user-facing APIs unchanged)
- **Provider Implementations** - All providers now use optimized multi-event conversion logic for better content preservation and consistency

## [0.9.1] - 2025-08-28

### Added

- **Comprehensive Clone Support** - All client types, builders, and configuration structs now implement `Clone` for seamless concurrent usage and multi-threading scenarios

## [0.9.0] - 2025-08-27

### Added

- **Provider Feature Flags** - Added optional feature flags for selective provider inclusion (`openai`, `anthropic`, `google`, `ollama`, `xai`, `groq`) with build-time validation

### Fixed

- **Ollama API Key Requirement** - Fixed SiumaiBuilder to allow Ollama provider creation without API key, as Ollama doesn't require authentication

## [0.8.1] - 2025-08-25

### Added

- **RequestBuilder Send+Sync Support** - Added Send+Sync constraints to RequestBuilder trait for better multi-threading support

### Fixed

- **Type Downcasting Anti-pattern** - Replaced runtime type downcasting with capability methods in `LlmClient` trait
- **Memory Limits in Stream Processing** - Added configurable buffer limits (10MB content, 5MB thinking, 100 tool calls) with overflow handlers
- **Inconsistent Macro Return Types** - All message macros now consistently return `ChatMessage` instead of mixed types
- **Send+Sync Static Assertions** - Added compile-time verification for error type thread safety

### Added

- **Application-Level Timeout Support** - New `TimeoutCapability` trait provides timeout control for complete operations including retries, complementing existing HTTP-level timeouts

## [0.8.0] - 2025-08-13

### Breaking Changes

- **Security and Reliability Improvements** - Introduced `secrecy` crate for secure API key handling, `backoff` crate for professional retry mechanisms.
- **Streaming Infrastructure Overhaul** - Replaced custom streaming implementations with `eventsource-stream` for professional SSE parsing and UTF-8 handling across all providers.

### Added

- OpenAI Responses API support (sync, streaming, background, tools, chaining)
- **Simplified Model Constants** - Introduced simplified namespace for model constants (`siumai::models`) with direct access to model names. Replaced complex categorization system with intuitive model selection: `models::openai::GPT_4O`, `models::anthropic::CLAUDE_OPUS_4_1`, `models::gemini::GEMINI_2_5_FLASH`. Provides better IDE auto-completion and faster model discovery without abstract groupings.

### Fixed

- **URL Compatibility** - Fixed URL construction across all providers to handle base URLs with and without trailing slashes correctly, preventing double slash issues in API endpoints.
- **Anthropic API Compatibility** - Fixed Anthropic API max_tokens requirement by automatically setting default value (4096) when not provided, resolving "max_tokens: Field required" errors.
- **xAI Grok Streaming** - Implemented complete streaming support for xAI Grok models with reasoning capabilities. Added `XaiEventConverter` and `XaiStreaming` components that handle real-time content streaming, reasoning content processing (`reasoning_content` field), tool calling, and usage statistics including reasoning tokens. The implementation follows the same reliable eventsource-stream architecture used by other providers.
- **Common Parameters Not Applied** - Fixed issue where `common_params` (temperature, max_tokens, top_p, etc.) were not being applied in certain scenarios when using ChatCapability trait methods. The parameter passing mechanism has been corrected to ensure both common parameters and provider-specific parameters are properly merged and sent to API endpoints in both streaming and non-streaming modes across all providers.

### Internal

- **Request Builder Refactoring** - Internally refactored parameter construction and request builder implementation for improved maintainability and consistency across all providers.
- **Enhanced Test Coverage** - Added comprehensive test suites including mock framework, concurrency safety tests, network error handling tests, resource management tests, and configuration validation tests to ensure production-ready reliability.
- **Architecture Cleanup** - Removed redundant `UnifiedLlmClient` struct that was a thin wrapper around `ClientWrapper`, simplifying the architecture and reducing API confusion. Removed unused `ClientFactory` that duplicated functionality already provided by `SiumaiBuilder`. Fixed misleading error messages in embedding capability that incorrectly stated OpenAI and Gemini don't support embeddings. Corrected inconsistent documentation examples and parameter type formats across README and examples. All Clippy warnings have been resolved and code consistency has been improved throughout the codebase.

## [0.7.0] - 2025-08-02

### Fixed

- **Code Quality and Documentation** - Fixed all clippy warnings, documentation URL formatting, memory leaks in string interner and optimized re-exports to reduce namespace pollution
- **Tool Call Streaming** - Fixed incomplete tool call arguments in streaming responses. Previously, only the first SSE event from each HTTP chunk was processed, causing tool call parameters to be truncated. Now all SSE events are properly parsed and queued, ensuring complete tool call arguments in streaming mode. [#1](https://github.com/YumchaLabs/siumai/issues/1)
- **StreamEnd Events** - Fixed missing or incorrect StreamEnd events in streaming responses. StreamEnd events are now properly sent when `finish_reason` is received, with correct finish reason values (Stop, ToolCalls, Length, ContentFilter).
- **Send + Sync Markers** - Added Send + Sync bounds to all capability traits and stream types for proper multi-threading support. [#2](https://github.com/YumchaLabs/siumai/issues/2)

## [0.6.0] - 2025-08-01

### Added

- **Unified Embedding API** - Unified embedding API through `Siumai` client with builder patterns and provider-specific optimizations for OpenAI, Gemini, and Ollama

## [0.5.1] - 2025-07-27

### Added

- **Unified Tracing API** - All provider builders (Anthropic, Gemini, Ollama, Groq, xAI) now support tracing methods (`debug_tracing()`, `json_tracing()`, `minimal_tracing()`, `pretty_json()`, `mask_sensitive_values()`)

## [0.5.0] - 2025-07-27

### Added

- **Enhanced Tracing and Monitoring System** - Complete HTTP request/response tracing with security features

  - **Pretty JSON Formatting** - `.pretty_json(true)` enables human-readable JSON bodies and headers

    ```rust
    .debug_tracing().pretty_json(true)  // Multi-line indented JSON
    ```

  - **Sensitive Value Masking** - `.mask_sensitive_values(true)` automatically masks API keys and tokens (enabled by default)

    ```rust
    // Default: "Bearer sk-1...cdef" (secure)
    .mask_sensitive_values(false)  // Shows full keys (not recommended)
    ```

  - **Comprehensive HTTP Tracing** - Automatic logging of request/response headers, bodies, timing, and status codes
  - **Multiple Tracing Modes** - `.debug_tracing()`, `.json_tracing()`, `.minimal_tracing()` for different use cases
  - **UTF-8 Stream Handling** - Proper handling of multi-byte characters in streaming responses
  - **Security by Default** - API keys automatically masked as `sk-1...cdef` to prevent accidental exposure

## [0.4.0] - 2025-06-22

### Added

- **Groq Provider Support** - Added high-performance Groq provider with ultra-fast inference for Llama, Mixtral, Gemma, and Whisper models
- **xAI Provider Support** - Added dedicated xAI provider with Grok models support, reasoning capabilities, and thinking content processing
- **OpenAI Responses API Support** - Complete implementation of OpenAI's Responses API
  - Stateful conversations with automatic context management
  - Background processing for long-running tasks (`create_response_background`)
  - Built-in tools support (Web Search, File Search, Computer Use)
  - Response lifecycle management (`get_response`, `cancel_response`, `list_responses`)
  - Response chaining with `continue_conversation` method
  - New types: `ResponseStatus`, `ResponseMetadata`, `ListResponsesQuery`
  - New trait: `ResponsesApiCapability` for Responses API specific functionality
- Configuration enhancements for Responses API
  - `with_responses_api()` - Enable Responses API mode
  - `with_built_in_tool()` - Add built-in tools (WebSearch, FileSearch, ComputerUse)
  - `with_previous_response_id()` - Chain responses together
- Comprehensive documentation and examples for Responses API usage

### Changed

- **BREAKING**: Simplified `ChatStreamEvent` enum for better consistency
  - Unified `ThinkingDelta` and `ReasoningDelta` into single `ThinkingDelta` event
  - Removed duplicate `Usage` event (kept `UsageUpdate`)
  - Removed duplicate `Done` event (kept `StreamEnd`)
  - Reduced from 10 to 7 stream event types while maintaining full functionality
- Enhanced `OpenAiConfig` with Responses API specific fields
- Updated examples to demonstrate Responses API capabilities

### Fixed

- Updated all examples to use new `StreamEnd` event instead of deprecated `Done` event
  - Fixed `simple_chatbot.rs`, `streaming_chat.rs`, and `capability_detection.rs` examples
  - Ensured all streaming examples work with the simplified event structure

## [0.3.0] - 2025-06-21

### Added

- `ChatExtensions` trait with convenience methods (ask, translate, explain)
- Capability proxies: `AudioCapabilityProxy`, `EmbeddingCapabilityProxy`, `VisionCapabilityProxy`
- Static string methods (`user_static`, `system_static`) for zero-copy literals
- LRU response cache with configurable capacity
- `as_any()` method for type-safe client casting

### Fixed

- Streaming output JSON parsing errors caused by network packet truncation
- UTF-8 character handling in streaming responses across all providers
- Inconsistent streaming architecture between providers

### Changed

- **BREAKING**: Capability access returns proxies directly (no `Result<Proxy, Error>`)
- **BREAKING**: Capability checks are advisory only, never block operations
- Split `ChatCapability` into core functionality and extensions
- Improved error handling with better retry logic and HTTP status handling
- Optimized parameter validation and string processing performance
- Refactored streaming implementations with dedicated modules for better maintainability
- Added line/JSON buffering mechanisms to handle incomplete data chunks
- Unified streaming architecture across OpenAI, Anthropic, Ollama, and Gemini providers

### Removed

- `register_capability()` and `get_capability()` methods
- `with_capability()`, `with_audio()`, `with_embedding()` deprecated methods
- `FinishReason::FunctionCall` (use `ToolCalls` instead)
- Automatic capability warnings

## [0.2.0] - 2025-06-21

### Added

- Ollama provider support (chat, streaming, embeddings, model management)
- Multimodal support for vision-capable models
- `PartialEq` support for `MessageContent` and `ContentPart`

## [0.1.0] - 2025-06-20

### Added

- Initial release with unified LLM interface
- Providers: OpenAI, Anthropic Claude, Google Gemini, xAI, OpenRouter, DeepSeek
- Capabilities: Chat, Audio, Vision, Tools, Embeddings
- Streaming support and multimodal content
- Retry mechanisms and parameter validation
- Macros: `user!()`, `system!()`, `assistant!()`, `tool!()`
