# Siumai

Siumai is a provider-faithful AI SDK and agent runtime for Rust. Generate and stream text, build
typed tools and agents, or work directly with a provider's native APIs. Eight portable model-family
contracts (`Language`, `Embedding`, `Image`, `ImageEdit`, `Speech`, `Transcription`, `Rerank`, and
`Video`) power hosted providers, local inference servers, and offline tests.

## Quickstart

Siumai `0.14.0` requires Rust 1.95 or later. Run a two-turn agent with a scripted model and no
provider credentials from the workspace root.

```sh
cargo run -p siumai --example agent_delegation_and_state --no-default-features --features runtime,macros
```

For a live OpenAI quickstart, set `OPENAI_API_KEY` and run the text and streaming example.

```sh
cargo run -p siumai --example quickstart --no-default-features --features openai,runtime
```

Add `siumai` to your application with the provider and runtime features you need.

```toml
[dependencies]
siumai = { version = "0.14.0", default-features = false, features = ["openai", "runtime"] }
futures = "0.3"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

```rust,no_run
use futures::StreamExt;
use siumai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Error> {
    let outcome = generate_text(openai("gpt-6.2-sol"))
        .system("You are a concise Rust tutor.")
        .prompt("Explain ownership in one sentence.")
        .await?;
    if let RunOutcome::Completed(reply) = outcome {
        println!("{}", reply.text);
    }

    let mut stream = stream_text(openai("gpt-6.2-sol"))
        .prompt("Write a haiku about Rust.")
        .await?;
    {
        let mut text = std::pin::pin!(stream.text_stream());
        while let Some(delta) = text.next().await {
            print!("{}", delta?);
        }
    }
    if let RunOutcome::Completed(reply) = stream.finish().await? {
        println!("\nUsage: {:?}", reply.total_usage());
    }
    Ok(())
}
```

## Choose a model family

Import `siumai::prelude::*` and pick a selector for the family you need. Language selectors live in
the value namespace (`openai("gpt-6.2-sol")`) while non-language family selectors live under the
same vendor module (`openai::embedding(...)`, `openai::image(...)`, `openai::image_edit(...)`,
`google::video(...)`). On first execution, selectors lazily load environment configuration into a
process-shared provider pool; chaining `.with_provider_option(...)` does not trigger eager env
resolution. Model identifiers remain open caller-supplied strings.

| Family | Facade calls | Lazy selectors |
|---|---|---|
| Language | `generate_text`, `stream_text`, `generate_object`, `stream_object` | `openai`, `anthropic`, `google` / `gemini`, `vertex_gemini`, `bedrock`, `ollama`, `lmstudio`, `vllm`, `openrouter`, `azure_openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia`, `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere` |
| Embedding | `embed_text`, `embed_many`, `cosine_similarity` | `openai::embedding`, `google::embedding` / `gemini::embedding`, `vertex_gemini::embedding`, `bedrock::embedding`, `azure_openai::embedding`, `mistral::embedding`, `perplexity::embedding`, `alibaba::embedding`, `cohere::embedding` |
| Image | `generate_image` | `openai::image`, `google::image` / `gemini::image`, `vertex_gemini::image`, `azure_openai::image`, `volcengine::image`, `xai::image`, `minimax::image` |
| Image Edit | `edit_image` | `openai::image_edit` |
| Speech | `generate_speech` | `openai::speech`, `google::speech` / `gemini::speech`, `azure_openai::speech`, `groq::speech`, `deepgram::speech`, `elevenlabs::speech`, `xai::speech`, `minimax::speech` |
| Transcription | `transcribe` | `openai::transcription`, `azure_openai::transcription`, `mistral::transcription`, `groq::transcription`, `cohere::transcription`, `deepgram::transcription`, `elevenlabs::transcription`, `xai::transcription` |
| Rerank | `rerank` | `bedrock::rerank`, `cohere::rerank` |
| Video | `start_video`, `video_status`, `generate_video`, `wait_for_video` | `google::video` / `gemini::video`, `vertex_gemini::video`, `alibaba::video`, `volcengine::video`, `xai::video`, `minimax::video` |

All eight families return owned `IntoFuture` builders that support direct `.await` and `.send()`.
`embed_many` automatically chunks batches exceeding `EmbeddingLimits::max_inputs` with optional
`.max_parallel_calls(...)` and `.chunk_size(...)`. For low-latency bidirectional/WebSocket audio,
enable `deepgram-streaming` or `elevenlabs-streaming` to use `StreamingSpeechModel` and
`StreamingTranscriptionModel`. See the
[multimodal and embedding example](siumai/examples/multimodal_and_embeddings.rs), the
[all modalities example](siumai/examples/all_modalities.rs), and the
[streaming audio and catalog example](siumai/examples/streaming_audio_and_catalog.rs).

## Build an agent

One unified execution engine powers `Agent<T>`, `generate_text`, `stream_text`, `generate_object`,
and `stream_object`, returning a single canonical `RunOutcome<T>` (`Completed`, `Suspended`, or
`Stopped`) and `RunStream<T>`:

- `Agent::builder(model)` composes `instructions`, `Tool`s, `DeferredTool` discovery,
  `with_provider_option`, `RunBudget` (hard step/tool/token/timeout caps), `StopWhen` (business
  stop predicates strictly separated from hard budgets), async fallible `prepare_step` (for dynamic
  model switching, tool narrowing, and `siumai::runtime::history` compaction), and full lifecycle
  callbacks (`on_start`, `on_step_start`, `on_tool_start`, `on_tool_end`, `on_step_finish`,
  `on_finish`).
- `#[siumai::tool]` keeps your original Rust function directly callable and unit-testable (with
  `#[state]` attributes stripped) and generates an explicit `<fn_name>_tool(state...) -> Tool`
  factory (configurable via `factory = "..."`). Return structured JSON, text, or multimodal
  `ToolOutput::parts(...)` (`ToolResultPart`), distinguish recoverable model feedback from fatal
  host failures with `ToolError::recoverable(...)` vs `ToolError::fatal(...)`, emit live progress
  via `ToolContext::report_progress(...)`, and configure `needs_approval`, `to_model_output`,
  `strict`, `input_examples`, and `allowed_callers`. Invalid arguments on known local tools default
  to `InvalidArgumentsPolicy::Recoverable`, and `.repair_tool_call(...)` lets callers repair
  unknown tool names or malformed arguments before fallback.
- Structured output (`Output::object::<T>().repair_once()`, `Output::array::<T>()`) uses
  model-declared `StructuredOutputSchemaRules` for reversible wire schema lowering, buffers
  candidate JSON within strict byte bounds during streaming, supports true incremental
  `RunStream::element_stream()` and local deterministic `Output::with_repair_text(...)`, runs LLM
  repair as an observable budget-consuming step with tool suppression before terminal settlement,
  and supports opt-in attempt-scoped provisional previews.
- `Conversation::commit(&outcome)` commits canonical grouped tool-result history after settlement;
  `siumai::runtime::history` provides composable compaction primitives (`group_exchanges`,
  `split_messages`, `prune_messages`, `map_tool_results`, `validate_messages`).

See [structured output](siumai/examples/structured_and_tools.rs),
[offline delegation and state](siumai/examples/agent_delegation_and_state.rs),
[tool repair and multimodal output](siumai/examples/tool_repair_and_multimodal_output.rs), and
[migrating from 0.13 to 0.14](docs/migration/v0.14.md).

## Compose middleware, failover, and test offline

Wrap a language model with `siumai::middleware::wrap_language_model(model).layer(...)` (including
`AddToolInputExamplesMiddleware` for dialects without native `input_examples` wire fields), attach
a layer to a selector with `.with_middleware(...)`, or register default middleware layers on
`RegistryBuilder`. Use
`siumai::fallback::FallbackLanguageModel::builder(primary).fallback(secondary).build()?` for
ordered cross-provider failover; the runtime inspects `FallbackPlan` to re-project history and
re-lower structured wire schemas per candidate while stamping `executed_descriptor` and
`executed_route`.

`siumai::testing` provides offline mocks (`MockLanguageModel`, `MockEmbeddingModel`,
`MockModelCatalog`, and more) for testing without network calls or credentials. See the
[offline middleware example](siumai/examples/middleware_and_testing.rs).

## Serve streams and connect MCP tools

Enable only the server protocol slices you need: `server-ui` (Vercel AI SDK UI Message Stream v1
with **zero** downstream provider protocol codec crates), `server-openai`,
`server-openai-responses`, `server-anthropic`, `server-gemini`, or `server` for all of them.

| Downstream client | `siumai::server` projection |
|---|---|
| Vercel AI SDK `useChat` | Single unified `into_ui_message_sse_response` / `project_run_stream_to_ui_chunks` over `RunStream<T>` with `x-vercel-ai-ui-message-stream: v1`, buffered structured validation + observable repair, live preliminary tool progress, `file`, `source-document`, `data-*`, `message-metadata`, `tool-input-error`, `tool-approval-request`, `tool-output-denied`, and `abort`. |
| OpenAI Chat Completions | Inbound decoding, pre-allocation bounded JSON, and SSE for `/v1/chat/completions`. |
| OpenAI Responses | Inbound decoding, pre-allocation bounded JSON, and SSE for `/v1/responses`. |
| Anthropic Messages | Inbound decoding, strict and `CrossProtocol` bounded JSON and named SSE for `/v1/messages`. |
| Gemini GenerateContent | Inbound decoding, bounded JSON, and SSE for `:generateContent` / `:streamGenerateContent?alt=sse`. |

Use `siumai::server::axum::BoundedJson<T>` for bounded, content-type-validated Axum JSON ingress.
See [Axum UI stream](siumai/examples/axum_ui_stream.rs) and the
[Axum approval gateway example](siumai/examples/anthropic_and_ui_approval_gateway.rs).

Enable `mcp` for `McpSession` (stdio via `McpStdioConfig` and composable `McpHttpConfig`
Streamable HTTP with Bearer, dynamic `McpHttpAuthProvider` 401 refresh, custom headers,
`HttpTransportRoute`, endpoint policy, limits, and connect/discovery/call timeouts).
`McpSession` exposes server capabilities, resources, resource templates, prompts, Roots,
Elicitation, non-destructive per-request cancellation, multimodal `ToolOutcome::Parts`, and
`.discover_tools().await?.into_tool_set()` with pre-approval local JSON Schema validation, 3-way
execution outcomes (`NotDispatched`, `RemoteError`, `Indeterminate`), and live progress forwarding
to `ToolContext::report_progress`.

## Configure providers and routes

Use `Siumai::builder().openai_from_env()?`, `Siumai::builder().ollama().build()?`, or any provider
builder with `.configure(|builder| ...)` when explicit credentials, endpoints, or transport settings
are needed. `Siumai<P>` implements `Deref<Target = P>` (calling `hub.files()` or `hub.batches()`
directly) and returns concrete `P::Model` handles directly from `hub.language(...)`,
`hub.embedding(...)`, `hub.image(...)`, `hub.image_edit(...)`, `hub.speech(...)`,
`hub.streaming_speech(...)`, `hub.transcription(...)`, `hub.streaming_transcription(...)`,
`hub.rerank(...)`, and `hub.video(...)`. For explicit, opt-in non-billable connectivity checks and
bounded remote model discovery, pass any `RemoteModelCatalog` (or `hub.catalog()`) to
`probe_connection(&catalog)` and `list_models(&catalog)`. Use immutable `Registry` (accepting
`impl TryIntoModelReference` across all 8 families plus streaming audio routes and default
middleware layering) when the host needs deterministic local `route:model` lookup. See the
[typed hub and Registry example](siumai/examples/registry_and_builder.rs) and the
[streaming audio and catalog example](siumai/examples/streaming_audio_and_catalog.rs).

## Cargo features

| Feature | What it enables |
|---|---|
| Default set | `runtime`, `json-schema`, `macros`, `registry`. Enable a provider separately. |
| `runtime`, `json-schema`, `macros` | Unified `RunEngine`, `Agent<T>`, `Conversation`, local JSON Schema validation, and `#[siumai::tool]`. |
| `registry`, `transport` | Local 8-family route lookup and shared bounded HTTP configuration. Every provider feature enables `transport`. |
| Native provider features | `openai`, `anthropic`, `google`, `google-vertex-anthropic`, `google-vertex-gemini`, `aws-bedrock`, `cohere`, `deepgram`, `elevenlabs` |
| OpenAI & Audio streaming features | `openai-realtime`, `openai-responses-websocket`, `deepgram-streaming`, `elevenlabs-streaming` |
| Compatible engines & presets | `openai-compatible`, `anthropic-compatible`, `ollama`, `lmstudio`, `vllm`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia` |
| Multi-mode compatible vendors | `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax` |
| `all-providers` | All native providers, compatible engines, presets, and compatible vendors. |
| `server-ui`, `server-openai`, `server-openai-responses`, `server-anthropic`, `server-gemini`, `server`, `mcp` | Granular Axum server protocol projections (or `server` for all) and `McpSession` stdio/Streamable HTTP integration. |

## Documentation

- [Facade guide and code samples](siumai/README.md)
- [Migrating from 0.13.0 to 0.14.0](docs/migration/v0.14.md)
- [Migrating from 0.12.x to 0.13.0](docs/migration/v0.13.md)
- [Migrating from 0.11.0 to 0.12.0](docs/migration/v0.12.md)
- [Architecture and ownership map](docs/architecture/overview.md)
- [Public API and ergonomics](docs/architecture/public-api.md)
- [Provider support policy and exact API claims](docs/providers/support-policy.md)
- [All 14 examples and their required features](docs/README.md#examples)
- [Documentation index](docs/README.md)

## License

Dual-licensed under MIT OR Apache-2.0.
