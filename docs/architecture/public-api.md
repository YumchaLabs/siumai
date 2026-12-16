# Public API and Ergonomics

Status is current for Siumai `0.12.0`. Application code can start with dual-namespace lazy
selectors, use `Siumai::builder()` for explicit typed configuration, or call concrete provider
models and `Registry` handles through the eight portable family traits.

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
| Video | `start_video`, `video_status` | `video` |

All eight families expose owned `IntoFuture` builders that support direct `.await` and `.send()`
(including `embed_text`, `embed_many`, `edit_image`, `start_video`, and `video_status`).

## Typed provider hubs (`Siumai::builder()`) and Registry

`Siumai::builder()` retains the ergonomic typed hub journey (`.openai(key)`, `.openai_from_env()?`,
`.ollama().build()?`, `.configure(...)`), now upgraded with zero wrapper overhead:

- `Siumai<P>` implements `Deref<Target = P>`, so native resources (`hub.files()`, `hub.batches()`,
  `hub.models()`, `hub.registration()`) are directly callable alongside `.provider()`.
- Family methods (`hub.language(...)`, `hub.embedding(...)`, `hub.image(...)`, `hub.image_edit(...)`,
  `hub.speech(...)`, `hub.transcription(...)`, `hub.rerank(...)`, `hub.video(...)`) return the
  concrete `P::Model` directly (the 6 `*Client<P, M>` forwarding wrappers were removed in `0.12.0`).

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
`&str`, and `String`) across all 8 families synchronously while stamping canonical route identity.

## Single-engine runtime, `Agent<T>`, and `#[siumai::tool]`

- **One engine, one outcome, one stream**: `Agent<T>::generate`, `Agent<T>::stream`,
  `generate_text`, `stream_text`, `generate_object`, and `stream_object` all execute on one
  `RunEngine` and settle to `RunOutcome<T>` (`Completed(RunResult<T>)`,
  `Suspended(ApprovalSuspension<T>)`, or `Stopped(RunStopReport)`). Streaming calls return
  `RunStream<T>` with `.text_stream()`, `.full_stream()`, `.partial_output_stream()`,
  `.element_stream()`, `.smooth_text_stream(...)`, and `.finish().await -> Result<RunOutcome<T>, Error>`.
- **`StopWhen` vs `RunBudget`**: `StopWhen` carries only semantic stop predicates
  (`has_tool_call`, `custom`, `any`, `all`, `none`), while `RunBudget` (and `.max_steps(n)` sugar)
  enforces hard step, tool-call, token, and timeout caps.
- **Dynamic step control and callbacks**: async fallible `.prepare_step(|ctx| async move { ... })`
  can switch models, narrow active tools, update options, or compact history using
  `siumai::runtime::history::{group_exchanges, split_messages, prune_messages, map_tool_results, validate_messages}`.
  Lifecycle callbacks cover `on_start`, `on_step_start`, `on_tool_start`, `on_tool_end`,
  `on_step_finish`, and `on_finish`.
- **Callable `#[siumai::tool]`**: the macro keeps the original Rust function directly callable for
  unit testing (stripping `#[state]` attributes) and generates `<fn_name>_tool(state...) -> Tool`
  (or `factory = "..."`). Tools distinguish `ToolError::recoverable(...)` from host
  `ToolError::fatal(...)`, emit live progress with `ToolContext::report_progress(...)`, and support
  `needs_approval`, `to_model_output`, `strict`, `input_examples`, and `allowed_callers`.
- **Structured output & fallback**: models declare wire constraints via
  `LanguageModel::structured_output_schema_rules()`. During streaming, candidate JSON is buffered
  within bounds, repair executes as an observable budget-consuming step with tool suppression
  before terminal settlement, and opt-in provisional previews are tagged by attempt. On
  `FallbackLanguageModel`, each candidate receives freshly projected history and candidate-specific
  wire schema lowering, stamping `executed_descriptor` and `executed_route`.

## Server and MCP integrations

- Enable `server-ui` for Vercel AI SDK v7.1.4 UI Message Stream v1 (`into_ui_message_sse_response`,
  `project_run_stream_to_ui_chunks`, `BoundedJson<T>`) with zero downstream provider protocol
  codec dependencies, or enable `server-openai`, `server-openai-responses`, `server-anthropic`,
  `server-gemini`, or `server` for bidirectional model wire protocols. All JSON and SSE encoders
  enforce pre-allocation size limits.
- Enable `mcp` for `McpSession` (stdio and composable `McpHttpConfig` Streamable HTTP), exposing
  capabilities, resources, resource templates, prompts, Roots, Elicitation, and
  `.discover_tools().await?.into_tool_set()` with pre-approval local JSON Schema validation,
  3-way execution outcomes (`NotDispatched`, `RemoteError`, `Indeterminate`), and live
  `RunEvent::ToolProgress` forwarding.
