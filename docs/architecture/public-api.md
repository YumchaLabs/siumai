# Public API and Ergonomics

Status is current for Siumai `0.13.0`. Application code can start with dual-namespace lazy
selectors, use `Siumai::builder()` for explicit typed configuration, or call concrete provider
models and `Registry` handles through the eight portable family traits plus streaming audio and
remote catalog contracts.

## Dual-namespace selectors and family calls

Language selectors live in the value namespace (`openai("gpt-6.2-sol")`), while non-language family
selectors live in the same vendor's module namespace (`openai::embedding(...)`,
`openai::image(...)`, `openai::image_edit(...)`, `google::video(...)`). Selectors cache the
initialized provider per process and defer environment loading until execution (chaining
`.with_provider_option(...)` does not trigger eager env lookup).

| Family | Ergonomic entry | Canonical family module |
|---|---|---|
| Language | `generate_text`, `stream_text`, `generate_object`, `stream_object` | `language` |
| Embedding | `embed_text`, `embed_many`, `cosine_similarity` | `embedding` |
| Image | `generate_image` | `image` |
| Image Edit | `edit_image` | `image_edit` |
| Speech | `generate_speech` | `speech` |
| Transcription | `transcribe` | `transcription` |
| Rerank | `rerank` | `rerank` |
| Video | `start_video`, `video_status`, `generate_video`, `wait_for_video` | `video` |

All eight families expose owned `IntoFuture` builders that support direct `.await` and `.send()`
(including `embed_text`, `embed_many`, `edit_image`, `start_video`, `video_status`,
`generate_video`, and `wait_for_video`). `embed_many` automatically chunks batches exceeding
`EmbeddingLimits::max_inputs` (or an explicit `.chunk_size(...)`) and runs up to
`.max_parallel_calls(...)` chunks concurrently while preserving input order and reconciling usage.

### Streaming audio contracts

For real-time WebSocket audio synthesis and transcription, `siumai-core` defines
`StreamingSpeechModel` (returning `SpeechStream` over `SpeechStreamEvent` with bounded
`SpeechStream::collect_audio()`) and `StreamingTranscriptionModel` (accepting
`StreamingTranscriptionRequest` + bounded `AudioChunkStream` and returning `TranscriptionStream`
over `TranscriptionStreamEvent`). Both streams guarantee one canonical terminal event and cancel
their child token on drop. Enable `deepgram-streaming` (Live `/v1/listen`, Flux `/v2/listen`, Aura
`/v1/speak`) or `elevenlabs-streaming` (WebSocket `stream-input`, HTTP `/stream`, Scribe Realtime)
to bind concrete streaming handles through `Siumai<P>` or `Registry`.

## Typed provider hubs (`Siumai::builder()`) and Registry

`Siumai::builder()` retains the ergonomic typed hub journey (`.openai(key)`, `.openai_from_env()?`,
`.ollama().build()?`, `.configure(...)`, `.custom_provider(...)`), with zero wrapper overhead:

- `Siumai<P>` implements `Deref<Target = P>`, so native resources (`hub.files()`, `hub.batches()`,
  `hub.models()`, `hub.registration()`) are directly callable alongside `.provider()`.
- Family methods (`hub.language(...)`, `hub.embedding(...)`, `hub.image(...)`, `hub.image_edit(...)`,
  `hub.speech(...)`, `hub.streaming_speech(...)`, `hub.transcription(...)`,
  `hub.streaming_transcription(...)`, `hub.rerank(...)`, `hub.video(...)`) return the concrete
  `P::Model` directly.

### Explicit remote model catalog & non-billable connection probing

Provider construction and `Registry` lookup stay strictly local and network-free. When an
application explicitly wants to test connectivity or populate a remote model picker across
heterogeneous providers without dropping down to raw HTTP clients, use `RemoteModelCatalog`:

- **`Siumai<P>::catalog()` / `Siumai<P>::into_catalog()`** erases any catalog-capable hub to
  `Arc<dyn RemoteModelCatalog>`.
- **`siumai::probe_connection(&catalog)`** executes a non-billable `limit = 1` catalog page check
  through the provider's configured transport, auth headers, version headers, proxy/TLS settings,
  timeouts, and retry controls (`ConnectionProbe` with `provider_id`, `sample_model_id`, `has_more`,
  and `latency`). Single-page providers (such as OpenAI and OpenAI-compatible gateways) fetch the
  catalog endpoint and truncate locally, and unauthenticated or public catalog endpoints prove
  endpoint reachability rather than inference credential validity.
- **`siumai::list_models(&catalog)`** collects pages with fail-closed page/item/cycle bounds
  (`ModelListLimits`), while **`siumai::list_models_page(&catalog)`** exposes explicit cursor pages.
  Leave `.page_size(...)` unset when collecting from single-page providers so local truncation does
  not trigger `ResponseLimit`.
- Native `provider.models()` resources on OpenAI (`OpenAiModels`), Anthropic (`AnthropicModels`),
  Google Gemini (`GeminiModels`), and Cohere (`CohereModels`) expose documented typed metadata
  (with `extra` retention on OpenAI and Anthropic) and single-model retrieval where the upstream
  API supports it.

`Registry` resolves `impl TryIntoModelReference` (accepting `ModelReference`, `&ModelReference`,
`&str`, and `String`) across all 8 families plus `streaming_speech_model` and
`streaming_transcription_model` synchronously while stamping canonical route identity.
`RegistryBuilder` supports default middleware layering across resolved handles via
`with_language_middleware`, `with_embedding_middleware`, and `with_image_middleware`, as well as
streaming audio route bindings (`register_streaming_speech`, `register_streaming_transcription`).

## Custom headers, transport safety, and retries

- Attach validated non-credential default headers per provider via
  `ProviderHttpTransportSettings::with_default_header` and per-call headers via
  `CallOptions::with_header` (transport-controlled headers and credential collisions are rejected
  before network dispatch).
- Under `ReplaySafety::Never`, explicit pre-execution rejections (`401` with `supports_refresh()`,
  `425`, `429`, `503`, `529`) consume the configured `RetryPolicy` attempt budget (still capped by
  `CallOptions::without_retry()` / `with_max_attempts()`), while ambiguous post-submission failures
  (`408`, `500`, `502`, `504`, transport drops) remain strictly non-replayed.
- `siumai::transport::TrustedHttpClient` wraps caller-managed `reqwest::Client` instances explicitly
  when custom TLS or transport integration is required.

## Single-engine runtime, `Agent<T>`, and `#[siumai::tool]`

- **One engine, one outcome, one stream**: `Agent<T>::generate`, `Agent<T>::stream`,
  `generate_text`, `stream_text`, `generate_object`, and `stream_object` all execute on one
  `RunEngine` and settle to `RunOutcome<T>` (`Completed(RunResult<T>)`,
  `Suspended(ApprovalSuspension<T>)`, or `Stopped(RunStopReport)`). Streaming calls return
  `RunStream<T>` with `.text_stream()`, `.full_stream()`, `.partial_output_stream()`,
  incremental `.element_stream()` (for `Output::array::<T>()`), `.smooth_text_stream(...)`, and
  `.finish().await -> Result<RunOutcome<T>, Error>`.
- **`StopWhen` vs `RunBudget`**: `StopWhen` carries only semantic stop predicates
  (`has_tool_call`, `custom`, `any`, `all`, `none`), while `RunBudget` (and `.max_steps(n)` sugar)
  enforces hard step, tool-call, token, and timeout caps.
- **Dynamic step control, repair, and callbacks**: async fallible
  `.prepare_step(|ctx| async move { ... })` can switch models, narrow active tools, update options,
  or compact history using `siumai::runtime::history::{group_exchanges, split_messages, prune_messages, map_tool_results, validate_messages}`.
  Invalid local tool arguments default to `InvalidArgumentsPolicy::Recoverable` (returning a
  sanitized `ToolOutcome::ExecutionFailed` so the model can self-correct; opt into strict abort via
  `InvalidArgumentsPolicy::Fatal`), and `.repair_tool_call(...)` (`ToolCallRepairContext`,
  `ToolCallRepairFailureKind`) intercepts unknown tool names or malformed arguments before fallback.
  Lifecycle callbacks cover `on_start`, `on_step_start`, `on_tool_start`, `on_tool_end`,
  `on_step_finish`, and `on_finish`, alongside structured `tracing` spans (`siumai.agent.run`,
  `siumai.agent.step`, `siumai.agent.tool`).
- **Callable `#[siumai::tool]` & multimodal tool outputs**: the macro keeps the original Rust
  function directly callable for unit testing (stripping `#[state]` attributes) and generates
  `<fn_name>_tool(state...) -> Tool` (or `factory = "..."`). Tools can return structured JSON,
  plain text, or multimodal `ToolOutput::parts(...)` (`ToolOutcome::Parts` / `ToolResultPart`),
  distinguish `ToolError::recoverable(...)` from host `ToolError::fatal(...)`, emit live progress
  with `ToolContext::report_progress(...)`, and configure `needs_approval`, `to_model_output`,
  `strict`, `input_examples`, and `allowed_callers`. Use `AddToolInputExamplesMiddleware` to embed
  bounded `input_examples` into tool descriptions for dialects without native wire fields.
- **Structured output, cross-provider history, & fallback**: models declare wire constraints via
  `LanguageModel::structured_output_schema_rules()`. During streaming, candidate JSON is buffered
  within bounds, `Output::with_repair_text` (such as `strip_markdown_code_fences`) runs local
  deterministic text repair before JSON failure, LLM repair executes as an observable
  budget-consuming step with tool suppression before terminal settlement, and opt-in provisional
  previews are tagged by attempt. Cross-provider history projection strips bare
  `ContentPart::Reasoning` in `ProjectionPolicy::BestEffort` (recording
  `ProjectionLossReason::ForeignReasoning`) and rejects it in `Strict`, with
  `ProjectionPolicy::BestEffortPreserveReasoning` available when the target accepts plain reasoning.
  On `FallbackLanguageModel`, each candidate receives freshly projected history and
  candidate-specific wire schema lowering, stamping `executed_descriptor` and `executed_route`.

## Server and MCP integrations

- Enable `server-ui` for Vercel AI SDK v7.1.4 UI Message Stream v1 (`into_ui_message_sse_response`,
  `project_run_stream_to_ui_chunks`, `UiStreamProjectionOptions::with_send_tool_errors`,
  `providerExecuted` Turn-2 interop, `x-accel-buffering: no`, `BoundedJson<T>`) with zero
  downstream provider protocol codec dependencies, or enable `server-openai`,
  `server-openai-responses`, `server-anthropic`, `server-gemini`, or `server` for bidirectional
  model wire protocols (including real-time cross-protocol Anthropic SSE TTFT and protocol SSE error
  frames across all four Axum adapters). All JSON and SSE encoders enforce pre-allocation size
  limits.
- Enable `mcp` for `McpSession` (stdio via `McpStdioConfig` and composable `McpHttpConfig`
  Streamable HTTP with dynamic `McpHttpAuthProvider` 401 refresh), exposing capabilities, resources,
  resource templates, prompts, Roots, Elicitation, non-destructive per-request
  `notifications/cancelled`, preserved `isError` messages, multimodal `ToolOutcome::Parts`, and
  `.discover_tools().await?.into_tool_set()` with pre-approval local JSON Schema validation, 3-way
  execution outcomes (`NotDispatched`, `RemoteError`, `Indeterminate`), and live
  `RunEvent::ToolProgress` forwarding.
