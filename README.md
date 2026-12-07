# Siumai

Siumai is a provider-faithful AI SDK and agent runtime for Rust. Generate and stream text, build
typed tools and agents, or work directly with a provider's native APIs. The same six model-family
contracts power hosted providers, local inference servers, and offline tests.

## Quickstart

The examples below target the V2 source tree and require Rust 1.95 or later. Run a two-turn agent
with a scripted model and no provider credentials from the workspace root.

```sh
cargo run -p siumai --example agent_delegation_and_state --no-default-features --features runtime,macros
```

For a live OpenAI quickstart, set `OPENAI_API_KEY` and run the text and streaming example.

```sh
cargo run -p siumai --example quickstart --no-default-features --features openai,runtime
```

To use this version in your application, point the path dependency to the `siumai` crate in your
V2 checkout.

```toml
[dependencies]
siumai = { path = "../siumai/siumai", default-features = false, features = ["openai", "runtime"] }
futures = "0.3"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

```rust,no_run
use futures::StreamExt;
use siumai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Error> {
    let reply = generate_text(openai("gpt-6.2-sol"))
        .system("You are a concise Rust tutor.")
        .prompt("Explain ownership in one sentence.")
        .await?;
    println!("{}", reply.text());

    let mut stream = stream_text(openai("gpt-6.2-sol"))
        .prompt("Write a haiku about Rust.")
        .await?;
    {
        let mut text = std::pin::pin!(stream.text_stream());
        while let Some(delta) = text.next().await {
            print!("{}", delta?);
        }
    }
    println!("\nUsage: {:?}", stream.finish().await?.total_usage());
    Ok(())
}
```

## Choose a model family

Import the facade prelude and pick a selector for the family you need. On first resolution, the
selector loads the provider's environment configuration into a process-shared pool. An initial
configuration error can be retried. Model identifiers are caller-supplied strings.

| Family | Facade calls | Lazy selectors |
|---|---|---|
| Language | `generate_text`, `stream_text` | `openai`, `anthropic`, `google` / `gemini`, `vertex_gemini`, `bedrock`, `ollama`, `lmstudio`, `vllm`, `openrouter`, `azure_openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia`, `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere` |
| Embedding | `embed_text`, `embed_many`, `cosine_similarity` | `openai_embedding`, `google_embedding` / `gemini_embedding`, `vertex_gemini_embedding`, `bedrock_embedding`, `azure_openai_embedding`, `mistral_embedding`, `alibaba_embedding`, `cohere_embedding` |
| Image | `generate_image` | `openai_image`, `google_image` / `gemini_image`, `vertex_gemini_image`, `bedrock_image`, `azure_openai_image`, `volcengine_image`, `xai_image`, `minimax_image` |
| Speech | `generate_speech` | `openai_speech`, `google_speech` / `gemini_speech`, `azure_openai_speech`, `groq_speech`, `deepgram_speech`, `elevenlabs_speech`, `xai_speech`, `minimax_speech` |
| Transcription | `transcribe` | `openai_transcription`, `azure_openai_transcription`, `mistral_transcription`, `groq_transcription`, `deepgram_transcription`, `elevenlabs_transcription`, `xai_transcription` |
| Rerank | `rerank` | `bedrock_rerank`, `cohere_rerank` |

Language, image, speech, transcription, and rerank return owned `IntoFuture` builders. Await a
builder directly or call `.send()` for a sendable future. `embed_text` and `embed_many` are async
helpers. For a request with explicit dimensions or call options, use `embedding::call` with a
resolved model. See the [multimodal and embedding example](siumai/examples/multimodal_and_embeddings.rs)
and the [image, speech, transcription, and reranking example](siumai/examples/all_modalities.rs).

## Build an agent

`Agent::builder(model)` composes instructions, `Tool`s, and `StopWhen` conditions. The
`#[siumai::tool]` macro derives the input schema from a Rust function. `#[state]` arguments inject
host dependencies and stay outside the model's schema. Async and synchronous functions are
supported, with `#[siumai::tool(blocking)]` for blocking synchronous work and `revision = "..."`
for versioning the tool binding.

Use `.output(Output::object::<T>().repair_once())` for a typed final result with one tool-free
repair attempt. Use `decide` / `decide_bool` (plus `decide_typed` when `json-schema` is enabled)
for classification and routing, `batch_map_bounded` for bounded order-preserving concurrency, and
`.deferred_tool(DeferredTool::new(...))` to keep large tool catalogs off the wire until discovered
through the built-in `search_tools` tool.
`Agent::as_tool` delegates a prompt to a specialist, and `Conversation` commits
canonical tool and message history after each successful turn. Stream several kinds of events
through one `StreamText` cursor, or use SmoothStream (`smooth_text_stream`) for word, line, or
character display chunks. See [structured output](siumai/examples/structured_and_tools.rs),
[offline delegation and state](siumai/examples/agent_delegation_and_state.rs), and
[migrating from Vercel AI SDK, rig, and async-openai](docs/migration/from-other-sdks.md).

## Compose middleware, failover, and test offline

Wrap a language model with `wrap_language_model(model).layer(...)` or attach a layer to a language
selector with `.with_middleware(...)`. Layers compose in registration order, outermost first. Use
`FallbackLanguageModel::builder(primary).fallback(secondary).build()?` for ordered cross-provider
failover on transient errors without mid-stream switching.

| Use | Middleware |
|---|---|
| Trace calls with OpenTelemetry GenAI semantic attributes or collect host metrics | `TracingMiddleware`, `TelemetryMiddleware` |
| Apply request and output policy and cache eligible responses | `GuardrailMiddleware`, `CacheMiddleware`, `InMemoryResponseCache` |
| Supply defaults, extract tagged reasoning or JSON, or simulate a stream from a buffered call | `DefaultSettingsMiddleware`, `ExtractReasoningMiddleware`, `ExtractJsonMiddleware`, `SimulateStreamingMiddleware` |

`siumai::testing` provides `MockLanguageModel`, `MockEmbeddingModel`, `MockImageModel`,
`MockSpeechModel`, `MockTranscriptionModel`, and `MockRerankModel` for scripted, zero-network
calls. Inspect recorded requests and call counts with the same facade APIs your application uses.
See the [offline middleware example](siumai/examples/middleware_and_testing.rs).

## Serve streams and connect MCP tools

| Downstream client | `siumai::server` projection |
|---|---|
| Vercel AI SDK `useChat` | UI Message Stream Protocol v1 with `x-vercel-ai-ui-message-stream: v1`. It carries `tool-approval-request`, `tool-approval-response`, and `abort` chunks. Decode submitted approval decisions from UI history with `extract_ui_approval_decisions` and authorize them in the host. |
| OpenAI Chat Completions | Inbound decoding, JSON, and SSE for `/v1/chat/completions` (`decode_openai_chat_request`, `into_openai_chat_json_response`, `into_openai_chat_sse_response`). |
| OpenAI Responses | Inbound decoding, JSON, and SSE for `/v1/responses` (`decode_openai_responses_request`, `into_openai_responses_json_response`, `into_openai_responses_sse_response`). |
| Anthropic Messages | Inbound decoding, JSON, and SSE for `/v1/messages` (`decode_anthropic_messages_request`, strict and `MessagesProjectionMode::CrossProtocol` JSON/SSE helpers). |
| Gemini GenerateContent | Inbound decoding, JSON, and SSE for `:generateContent` / `:streamGenerateContent?alt=sse` (`decode_gemini_generate_content_request`, `into_gemini_json_response`, `into_gemini_sse_response`). |

The [Axum gateway example](siumai/examples/anthropic_and_ui_approval_gateway.rs) runs both the
Anthropic and UI routes with an offline model. See the [public API guide](docs/architecture/public-api.md#server-and-mcp-integrations).

Enable `mcp` for `McpClient::stdio_trusted`, `McpClient::http`, or `McpClient::http_with_bearer`.
Each constructor can hand off discovered tools with `.into_tools().await?`. Use trusted stdio for
host-controlled commands and configure a host approval policy for HTTP tools. The tools retain the
session, and discovery invalidation prevents dispatch through a stale catalog. See the
[MCP transport contract](docs/architecture/transport-contract.md#mcp-transport).

## Configure providers and routes

Use `Siumai::builder().openai_from_env()?`, `Siumai::builder().ollama().build()?`, or a provider
builder with `.configure(|builder| ...)` when the application needs explicit credentials,
endpoints, or transport settings. Bind a family client with `hub.language(model)?` and access its
concrete handles through `client.provider()` and `client.model()`. Use immutable `Registry`
when the host needs local `route:model` lookup across configured providers. See the
[typed hub and Registry example](siumai/examples/registry_and_builder.rs).

For self-hosted models, start with an Ollama, LM Studio, or vLLM preset, or provide a compatible
endpoint explicitly. Google Vertex AI Gemini has its own feature, builders, and selectors for the
project-scoped and Express modes. See [compatible endpoints](docs/providers/openai-compatible.md)
and the [Vertex Gemini guide](docs/providers/google-vertex-gemini.md).

Enable `aws-bedrock` for Amazon Bedrock Converse, InvokeModel, and Rerank. Use
`Siumai::builder().aws_bedrock()` to configure an explicit credential source. See the
[Amazon Bedrock guide](docs/providers/amazon-bedrock.md).

## Cargo features

| Feature | What it enables |
|---|---|
| Default set | `runtime`, `json-schema`, `macros`, `registry`. Enable a provider separately. |
| `runtime`, `json-schema`, `macros` | High-level language builders and agents, local JSON Schema validation, and `#[siumai::tool]`, respectively. The latter two enable `runtime`. |
| `registry`, `transport` | Local route lookup and shared HTTP configuration, respectively. Provider features enable `transport`. |
| Native provider features | `openai`, `anthropic`, `google`, `google-vertex-anthropic`, `google-vertex-gemini`, `aws-bedrock` |
| OpenAI session features | `openai-realtime`, `openai-responses-websocket`. Each enables `openai`. |
| Compatible engines | `openai-compatible`, `anthropic-compatible` |
| Compatible presets | `ollama`, `lmstudio`, `vllm`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia` |
| Focused vendor features | `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs` |
| `all-providers` | Native providers, compatible engines, compatible presets, and focused vendors. Enable the optional OpenAI sessions and application integrations separately. |
| `server`, `mcp` | Axum with four bidirectional model wire protocols (OpenAI Chat, OpenAI Responses, Anthropic Messages, Gemini GenerateContent) plus Vercel UI Message Stream v1 (history/approval decoding and UI SSE), or MCP stdio and Streamable HTTP. Both enable `runtime`. |

## Documentation

- [Facade guide and code samples](siumai/README.md)
- [Architecture and ownership map](docs/architecture/overview.md)
- [Provider support policy and exact API claims](docs/providers/support-policy.md)
- [Migration from the 0.11.x public API](docs/migration/siumai-next.md)
- [All 12 examples and their required features](docs/README.md#examples)
- [Documentation index](docs/README.md)

## License

Dual-licensed under MIT OR Apache-2.0.
