# Siumai facade

Use a lazy selector for environment-based configuration, build a typed `Siumai` hub for explicit
provider settings, or resolve a configured model through an immutable `Registry`. Every path uses
the same model-family contracts. Enabled vendor namespaces such as `siumai::openai` expose
native resources, typed options, and family selectors.

## Generate and stream text

Enable `openai` and `runtime` and set `OPENAI_API_KEY`. Lazy selectors resolve a process-shared
provider from its environment on first use, and a failed initialization can be retried. Models from
that provider share its configured transports (providers with separate service hosts, such as
official SigV4 Amazon Bedrock Runtime for Converse and Agent Runtime for Rerank, maintain one
transport per endpoint under the shared provider).

```rust,no_run
# #[cfg(all(feature = "openai", feature = "runtime"))]
# async fn demo() -> Result<(), siumai::Error> {
use futures::StreamExt;
use siumai::prelude::*;
use siumai::runtime::SmoothStreamOptions;

let reply = generate_text(openai("gpt-6.2-sol"))
    .prompt("Explain ownership in one sentence.")
    .await?
    .into_completed()?;
println!("{}", reply.text());

let mut stream = stream_text(openai("gpt-6.2-sol"))
    .prompt("Give me a short example of borrowing.")
    .await?;
{
    let mut words = std::pin::pin!(stream.smooth_text_stream(SmoothStreamOptions::word()));
    while let Some(chunk) = words.next().await {
        print!("{}", chunk?);
    }
}
println!("\nUsage: {:?}", stream.finish().await?.report().total_usage());
# Ok(())
# }
```

The stream views borrow one cursor, and `finish()` drains the remaining events and returns the
`RunOutcome`. SmoothStream (`smooth_text_stream`) rechunks display text by word, line, or
character, with optional pacing.

## Call a model family

| Family | Calls | Lazy selectors |
|---|---|---|
| Language | `generate_text`, `stream_text`, `generate_object`, `stream_object` | `openai`, `anthropic`, `google` / `gemini`, `vertex_gemini`, `bedrock`, `ollama`, `lmstudio`, `vllm`, `openrouter`, `azure_openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia`, `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere` |
| Embedding | `embed_text`, `embed_many`, `cosine_similarity` | `openai::embedding`, `google::embedding` / `gemini::embedding`, `vertex_gemini::embedding`, `bedrock::embedding`, `azure_openai::embedding`, `mistral::embedding`, `perplexity::embedding`, `alibaba::embedding`, `cohere::embedding` |
| Image | `generate_image` | `openai::image`, `google::image` / `gemini::image`, `vertex_gemini::image`, `bedrock::image`, `azure_openai::image`, `volcengine::image`, `xai::image`, `minimax::image` |
| Image Edit | `edit_image` | `openai::image_edit`, `bedrock::image_edit` |
| Speech | `generate_speech` | `openai::speech`, `google::speech` / `gemini::speech`, `azure_openai::speech`, `groq::speech`, `deepgram::speech`, `elevenlabs::speech`, `xai::speech`, `minimax::speech` |
| Transcription | `transcribe` | `openai::transcription`, `azure_openai::transcription`, `mistral::transcription`, `groq::transcription`, `cohere::transcription`, `deepgram::transcription`, `elevenlabs::transcription`, `xai::transcription` |
| Rerank | `rerank` | `bedrock::rerank`, `cohere::rerank` |
| Video | `start_video`, `video_status`, `generate_video`, `wait_for_video` | `google::video` / `gemini::video`, `vertex_gemini::video`, `alibaba::video`, `volcengine::video`, `xai::video`, `minimax::video` |

All eight families return owned builders that implement `IntoFuture` and expose `.send()`, and
accept lazy selectors, configured model handles, or Registry handles. Set vector size with
`.dimensions(...)` on `embed_text` or `embed_many` (`embed_many` automatically chunks batches
exceeding `EmbeddingLimits::max_inputs` with optional `.max_parallel_calls(...)` and
`.chunk_size(...)`). Typed options passed to `.with_provider_option(...)` bind to the selected
model when the call executes. The high-level language builders require `runtime`.

For low-latency WebSocket audio streaming, enable `deepgram-streaming` (Live `/v1/listen`, Flux
`/v2/listen`, Aura `/v1/speak`) or `elevenlabs-streaming` (`stream-input` WS + HTTP `/stream`,
Scribe Realtime) and bind `StreamingSpeechModel` (`SpeechStream`) or `StreamingTranscriptionModel`
(`AudioChunkStream` -> `TranscriptionStream`) via `hub.streaming_speech(...)` /
`hub.streaming_transcription(...)` or `Registry`. See the
[streaming audio and catalog example](https://github.com/YumchaLabs/siumai/blob/main/siumai/examples/streaming_audio_and_catalog.rs).

`transcribe` accepts audio bytes or a `MediaPart`. With `transport`, `audio_url` can load public
HTTPS or `data:` URLs under bounded download rules. A concrete source MIME type for a `data:` URL
must match the supplied audio MIME type. Sources without a type or with `application/octet-stream`
use the supplied type. The fluent image, speech, transcription, and rerank timeout starts when the
call executes and covers selector resolution, request preparation, and any audio download. See the
[all modalities example](https://github.com/YumchaLabs/siumai/blob/main/siumai/examples/all_modalities.rs).

## Build an agent with tools and typed output

Enable `runtime`, `macros`, and `json-schema`. The `#[siumai::tool]` macro keeps the function
callable and adds a `<function>_tool` factory. The host supplies `#[state]` arguments to the
factory, and the model supplies the other input arguments. Use ordinary sync functions for quick work, `async fn` for async
work, and `blocking` for synchronous work that needs the blocking pool. Set `revision` when the
semantics of a registered tool change.

```rust
# #[cfg(all(feature = "runtime", feature = "macros", feature = "json-schema"))]
# {
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use siumai::prelude::*;
use siumai::testing::MockLanguageModel;

/// Correct a sensor reading using the host's calibration offset.
#[siumai::tool(read_only, revision = "calibration-v1")]
fn calibrate(measured_c: i32, #[state] offset_c: i32) -> i32 {
    measured_c + offset_c
}

#[derive(Deserialize, JsonSchema)]
struct Reading {
    calibrated_c: i32,
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    let model = MockLanguageModel::new()
        .with_tool_call("calibrate", json!({"measured_c": 20}))
        .with_json(json!({"calibrated_c": 22}));
    let agent = Agent::builder(model)
        .instructions("Report the calibrated temperature.")
        .tool(calibrate_tool(2))
        .max_steps(3)
        .build()?;
    let outcome = agent
        .generate("Calibrate a reading of 20 degrees Celsius.")
        .output(Output::object::<Reading>().repair_once())
        .await?;
    let result = outcome.into_completed()?;
    assert_eq!(result.output.calibrated_c, 22);
    Ok(())
}
# main()?;
# }
# Ok::<(), siumai::Error>(())
```

`Output::object::<T>()` validates the final JSON and decodes it as `T`, while `Output::array::<T>()`
supports incremental typed streaming via `RunStream::element_stream()`. `repair_once()` allows one
extra model call without executable tools, and `Output::with_repair_text(strip_markdown_code_fences)`
runs deterministic local text repair before failing or invoking an LLM repair step. Tools can return
multimodal `ToolOutput::parts(...)` (`ToolResultPart::text`, `::media`, `::json`). Invalid arguments
on known local tools default to `InvalidArgumentsPolicy::Recoverable`, and `.repair_tool_call(...)`
intercepts unknown tools or malformed arguments before fallback. Expose a specialist with
`Agent::as_tool(name, description)` and send follow-up turns with `Conversation::send_with_agent`.
Delegation shares cancellation and a model-step budget, and successful turns retain canonical tool
history. See the
[offline agent example](https://github.com/YumchaLabs/siumai/blob/main/siumai/examples/agent_delegation_and_state.rs)
and the
[tool repair and multimodal output example](https://github.com/YumchaLabs/siumai/blob/main/siumai/examples/tool_repair_and_multimodal_output.rs).

## Compose middleware and test offline

Decorate language models with `wrap_language_model(model).layer(...)`, attach a layer to a selector
with `selector.with_middleware(...)`, or register default middleware layers on `RegistryBuilder`.
Register layers from outermost to innermost. Place request transforms and guardrails outside
`CacheMiddleware` so they run on cached calls too.

| Middleware | Purpose |
|---|---|
| `TracingMiddleware`, `TelemetryMiddleware` | Emit sanitized `tracing` spans with OpenTelemetry GenAI semantic attributes, or collect call outcomes with a host callback. |
| `GuardrailMiddleware` | Run host policy before requests and at output settlement. Stream deltas are provisional until settlement. |
| `CacheMiddleware`, `InMemoryResponseCache` | Cache eligible model responses with bounded entries and bytes. |
| `DefaultSettingsMiddleware` | Supply default generation settings or system instructions. |
| `AddToolInputExamplesMiddleware` | Embed bounded `ToolSpec::input_examples` into tool descriptions for dialects without native wire fields (`runtime`). |
| `ExtractReasoningMiddleware`, `ExtractJsonMiddleware` | Separate tagged reasoning from text or extract JSON from fenced output. |
| `SimulateStreamingMiddleware` | Project a buffered result into language stream events. |

`siumai::testing` is available without a feature flag. `MockLanguageModel`, `MockEmbeddingModel`,
`MockImageModel`, `MockSpeechModel`, `MockTranscriptionModel`, `MockRerankModel`, and
`MockModelCatalog` provide scripted responses and bounded call recordings. Cloned mocks share their
scripts and recordings.

```rust
use siumai::testing::MockEmbeddingModel;
use siumai::{cosine_similarity, embed_many, embed_text};

# futures::executor::block_on(async {
let model = MockEmbeddingModel::new()
    .with_embedding(vec![1.0, 0.0])
    .with_embeddings(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
let query = embed_text(model.clone(), "Rust async SDK").dimensions(2).await?;
let batch = embed_many(model.clone(), ["HTTP client", "Bread recipe"])
    .dimensions(2)
    .await?;
assert_eq!(cosine_similarity(&query.embedding, &batch.embeddings[0]), Some(1.0));
assert_eq!(model.call_count(), 2);
# Ok::<(), siumai::Error>(())
# })?;
# Ok::<(), siumai::Error>(())
```

See the [middleware and SmoothStream example](https://github.com/YumchaLabs/siumai/blob/main/siumai/examples/middleware_and_testing.rs).

## Serve streams and connect MCP tools

| Downstream protocol | `siumai::server` API |
|---|---|
| Vercel AI SDK UI Message Stream Protocol v1 (`x-vercel-ai-ui-message-stream: v1`) | Convert `useChat` history with `convert_ui_messages_to_model_messages`. Project text or agent runs from `RunStream<T>` with `into_ui_message_sse_response` (`server-ui`). |
| OpenAI `/v1/chat/completions` | `decode_openai_chat_request`, `into_openai_chat_json_response`, `into_openai_chat_sse_response` (`server-openai`) |
| OpenAI `/v1/responses` | `decode_openai_responses_request`, `into_openai_responses_json_response`, `into_openai_responses_sse_response` (`server-openai-responses`) |
| Anthropic `/v1/messages` | `decode_anthropic_messages_request`, `into_anthropic_messages_json_response` / `into_anthropic_messages_sse_response`, and `_with_mode(..., MessagesProjectionMode::CrossProtocol)` (`server-anthropic`) |
| Gemini GenerateContent | `decode_gemini_generate_content_request`, `into_gemini_json_response`, `into_gemini_sse_response` (`server-gemini`) |

The UI stream carries `tool-approval-request`, `tool-approval-response`, and `abort`, and masks
internal local tool error strings by default (opt into sanitized exposure via
`UiStreamProjectionOptions::with_send_tool_errors(true)`). When the client submits
`approval-responded` parts, `extract_ui_approval_decisions` decodes the decisions. The host
authenticates the actor and matches each approval ID to the pending run, step, and frozen call
before honoring it. See the
[offline Axum gateway](https://github.com/YumchaLabs/siumai/blob/main/siumai/examples/anthropic_and_ui_approval_gateway.rs).

With `mcp`, use `McpSession::connect_stdio` / `McpSession::connect_stdio_config(McpStdioConfig::new(...))`
for a local stdio server or `McpSession::connect_http(McpHttpConfig::new(...))` for Streamable HTTP
with composable Bearer / dynamic `McpHttpAuthProvider` (with 401 refresh) / custom auth headers,
routes, endpoint policy, limits, and three-stage deadlines. Tools require host approval by default,
validate arguments against bounded local JSON Schemas before approval, preserve `isError` messages
and multimodal `ToolOutcome::Parts`, and retain their session via
`session.discover_tools().await?.into_tool_set()`.

```rust,no_run
# #[cfg(feature = "mcp")]
# async fn demo() -> Result<(), Box<dyn std::error::Error>> {
use siumai::mcp::{McpHttpConfig, McpSession};

let config = McpHttpConfig::new("https://mcp.example/mcp")
    .with_bearer_token(std::env::var("MCP_ACCESS_TOKEN")?)?;
let session = McpSession::connect_http(config).await?;
let tools = session.discover_tools().await?.into_tool_set();
# let _ = tools;
# Ok(())
# }
```

## Configure a typed hub, remote catalog, and Registry

`Siumai::builder()` builds configured providers synchronously and network-free. Use
`openai_from_env()` for an environment-backed hub or `openai(api_key).configure(|builder| ...).build()`
to set provider options explicitly. The hub returns concrete models from its family methods
(including `streaming_speech` and `streaming_transcription`) and exposes native provider methods
directly. When an application explicitly wants non-billable connectivity testing or paginated
remote model discovery, pass any `RemoteModelCatalog` (or `hub.catalog()` / `hub.into_catalog()`)
to `probe_connection(&catalog)`, `list_models(&catalog)`, or `list_models_page(&catalog)`. Registry
resolves a host-configured `route:model` locally into the requested family trait object, supports
default middleware layering (`with_language_middleware`, `with_embedding_middleware`,
`with_image_middleware`), and registers streaming audio routes (`register_streaming_speech`,
`register_streaming_transcription`).

```rust
# #[cfg(all(feature = "ollama", feature = "registry"))]
# {
use siumai::registry::RegistryBuilder;
use siumai::{Model, Siumai};

let hub = Siumai::builder().ollama().build()?;
let model = hub.language("llama3.3")?;
let mut routes = RegistryBuilder::new();
routes.register_named("local", hub.registration())?;
let registry = routes.build()?;
let routed = registry.language_model("local:llama3.3")?;
assert_eq!(routed.model_id(), model.model_id());
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`google-vertex-gemini` adds `Siumai::builder().google_vertex_gemini()` and lazy language,
embedding, and image selectors. See the [Vertex Gemini guide](https://github.com/YumchaLabs/siumai/blob/main/docs/providers/google-vertex-gemini.md).

`aws-bedrock` adds `Siumai::builder().aws_bedrock()` for explicit provider settings. Configure a
dynamic `BedrockCredentialSource` there when a service rotates temporary STS credentials. See the
[Amazon Bedrock guide](https://github.com/YumchaLabs/siumai/blob/main/docs/providers/amazon-bedrock.md).

## Cargo features

| Feature | What it enables |
|---|---|
| Default set | `runtime`, `json-schema`, `macros`, `registry`. Enable a provider separately. |
| `runtime`, `json-schema`, `macros` | High-level language builders and agents, local JSON Schema validation, and `#[siumai::tool]`, respectively. The latter two enable `runtime`. |
| `registry`, `transport` | Local route lookup and shared HTTP configuration, respectively. Provider features enable `transport`. |
| Native provider features | `openai`, `anthropic`, `google`, `google-vertex-anthropic`, `google-vertex-gemini`, `aws-bedrock` |
| OpenAI & Audio streaming features | `openai-realtime`, `openai-responses-websocket`, `deepgram-streaming`, `elevenlabs-streaming`. Each enables its parent provider. |
| Compatible engines | `openai-compatible`, `anthropic-compatible` |
| Compatible presets | `ollama`, `lmstudio`, `vllm`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia` |
| Focused vendor features | `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs` |
| `all-providers` | Native providers, compatible engines, compatible presets, and focused vendors. Enable the optional OpenAI sessions and application integrations separately. |
| `server`, `mcp` | Axum with four bidirectional model wire protocols (OpenAI Chat, OpenAI Responses, Anthropic Messages, Gemini GenerateContent) plus Vercel UI Message Stream v1 (history/approval decoding and UI SSE), or MCP stdio and Streamable HTTP. Both enable `runtime`. |
