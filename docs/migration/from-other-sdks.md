# Migrating to Siumai 0.13 from Other AI SDKs

This guide maps common patterns from **Vercel AI SDK**, **`rig-core`**, and **`async-openai`** to
Siumai 0.13. Siumai combines a Vercel-style ergonomic runtime, Rust-native typed tools and failover,
streaming audio and remote catalog abstractions, and a standalone bidirectional protocol kernel for
multi-protocol gateways.

## At a glance

| Capability | Vercel AI SDK (TS) | `rig-core` (Rust) | `async-openai` (Rust) | Siumai 0.13 (Rust) |
|---|---|---|---|---|
| Generate / stream text | `generateText` / `streamText` | `agent.prompt` / `stream_prompt` | `client.responses().create(...)` | `generate_text` returns `RunOutcome<T>`. `stream_text` returns `RunStream<T>`, which settles to the same outcome. |
| Structured output & array streams | `Output.object({ schema })`, `elementStream` | `extractor::<T>` | Manual JSON schema + `serde` | `.output(Output::object::<T>().repair_once())`, `Output::with_repair_text(...)`, and incremental `stream.element_stream()` for `Output::array::<T>()` |
| Typed tools, repair, & multimodal results | `tool({ inputSchema, execute, toModelOutput })`, `repairToolCall`, `addToolInputExamplesMiddleware` | `impl Tool for MyTool` | Manual JSON tool loop | `#[siumai::tool]` generates `<function>_tool(...)` with `#[state]`, `ToolOutput::parts(...)`, `.repair_tool_call(...)`, default `InvalidArgumentsPolicy::Recoverable`, and `AddToolInputExamplesMiddleware`. |
| Batch embeddings | `embedMany` (auto-chunked + `maxParallelCalls`) | Batch embed | Manual chunking | `embed_many(...).max_parallel_calls(n).chunk_size(k)` auto-chunks by `EmbeddingLimits::max_inputs` while preserving order and reconciling usage. |
| Dynamic tool discovery | Custom `prepareStep` | Manual tool list | Manual | `DeferredTool` + built-in `search_tools` |
| Streaming audio (TTS / STT) | Experimental / provider-specific | None | OpenAI Realtime | Portable `StreamingSpeechModel` (`SpeechStream`) & `StreamingTranscriptionModel` (`AudioChunkStream` -> `TranscriptionStream`) via `deepgram-streaming` / `elevenlabs-streaming` |
| Connection checks & model catalog | Provider-specific HTTP calls | Manual | OpenAI `models().list()` | Provider-neutral non-billable `probe_connection(&catalog)` & paginated `list_models(&catalog)` (`RemoteModelCatalog`) |
| Multi-provider failover | Application wrapper | Application wrapper | Single protocol | `FallbackLanguageModel::builder(...)` |
| Classification & batching | Custom schema + `Promise.all` | Custom extractor | Manual | `decide` / `decide_bool` / `decide_typed` & `batch_map` |
| Native provider resources | Partial | Limited | OpenAI-only | Native OpenAI, Anthropic, Gemini, Vertex, Bedrock |
| Multi-protocol gateway | UI Stream only | None | None | 4 bidirectional model wire protocols + Vercel UI Stream v1 (`siumai::server`) |
| Offline deterministic tests | Mock helpers | Custom mocks | HTTP mocks | Scripted language, embedding, image, speech, transcription, rerank, and `MockModelCatalog` models in `siumai::testing` |

## From Vercel AI SDK (TypeScript)

Siumai's runtime mirrors the high-level ergonomics of Vercel AI SDK while keeping Rust type safety
and native provider resources first-class. Enable the default features (`runtime`, `json-schema`,
`macros`, `registry`) plus `openai`, and include `serde` and `schemars` for typed outputs:

```toml
[dependencies]
siumai = { version = "0.13.0", features = ["openai"] }
serde = { version = "1", features = ["derive"] }
schemars = "1"
```

```rust,no_run
use schemars::JsonSchema;
use serde::Deserialize;
use siumai::prelude::*;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Summary {
    headline: String,
    sentiment: String,
}

#[siumai::tool(read_only)]
async fn fetch_ticket(id: String, #[state] tenant: String) -> String {
    format!("{tenant}:{id}:open")
}

async fn example() -> Result<(), Error> {
    let result = generate_text(openai("gpt-6.2-sol"))
        .system("Summarize the support ticket.")
        .prompt("Check ticket T-42.")
        .tool(fetch_ticket_tool("acme".to_owned()))
        .output(Output::object::<Summary>().repair_once())
        .max_steps(4)
        .await?
        .into_completed()?;

    println!("{} ({})", result.output.headline, result.output.sentiment);
    Ok(())
}
```

Key mappings:

- `openai("gpt-6.2-sol")` / `anthropic("claude-sonnet-5-5")` / `google("gemini-4-hydrogen")` /
  `bedrock("amazon.nova-lite-v1:0")` / `vertex_gemini("gemini-4-hydrogen")` map directly to
  process-shared lazy selectors (no manual client plumbing required).
- Step or token limits go in `.max_steps(...)` or `.budget(...)`. Use `.stop_when(...)` for
  business predicates such as `StopWhen::has_tool_call(...)` and `StopWhen::custom(...)`.
- `prepareStep` -> `.prepare_step(...)` with an async hook returning
  `Result<PrepareStepResult, Error>`. Use `.deferred_tool(...)` for dynamic tool discovery.
- `repairToolCall` -> `.repair_tool_call(...)` receiving `ToolCallRepairContext` (unknown tools or
  invalid arguments), backed by `InvalidArgumentsPolicy::Recoverable` by default.
- `toModelOutput` returning multimodal content -> return `ToolOutput::parts(vec![ToolResultPart::text(...), ToolResultPart::media(...), ToolResultPart::json(...)])` directly from your tool or `to_model_output` mapper.
- `addToolInputExamplesMiddleware` -> `AddToolInputExamplesMiddleware::new()` layered on a model
  or `RegistryBuilder::with_language_middleware(...)`.
- `elementStream` -> `stream.element_stream()` on `stream_text(...).output(Output::array::<T>())`
  yields each completed array element incrementally as it arrives.
- `embedMany({ values, maxParallelCalls })` -> `embed_many(model, values).max_parallel_calls(n)`
  automatically splits batches exceeding `EmbeddingLimits::max_inputs`.
- Use `.into_completed()?` when only completed runs are useful. Match `RunOutcome::Completed`,
  `RunOutcome::Suspended`, and `RunOutcome::Stopped` to handle approvals or stopped runs explicitly.
- `smoothStream` -> `stream.smooth_text_stream(SmoothStreamOptions::word())`.
- For a `useChat` backend, enable `server-ui`. Use
  `siumai::server::convert_ui_messages_to_model_messages` for history and
  `siumai::server::into_ui_message_sse_response` to project a `RunStream<T>` (with optional
  `UiStreamProjectionOptions::with_send_tool_errors(true)` for sanitized tool error strings).
  Use `extract_ui_approval_decisions` to read client approval decisions.

## From `rig-core` (Rust)

Replace trait boilerplate (`impl Tool`, separate `Extractor` vs `Agent` builders, per-provider
client wrappers) with unified builders and `#[siumai::tool]`:

- **Tools**: Replace `Tool::NAME` / `Tool::definition` / `Tool::call` with a plain function
  annotated with `#[siumai::tool]`. Register the generated `<function>_tool(...)` factory with
  `.tool(...)`. Host dependencies marked with `#[state]` go into the factory and stay out of
  the JSON Schema sent to the model. The original Rust function remains callable.
- **Agents & delegation**: Use `Agent::builder(model).instructions(...).tool(...).build()?`,
  expose specialist agents via `agent.as_tool(name, description)`, and track multi-turn history
  atomically with `Conversation`.
- **Resilience & routing**: Wrap primary and backup models across providers with
  `FallbackLanguageModel::builder(primary).fallback(backup).build()?`, classify inputs with
  `decide` / `decide_bool` / `decide_typed`, and process collections with bounded concurrency via
  `batch_map_bounded`.
- **Testing**: Swap any live selector for `siumai::testing::MockLanguageModel` (or any of the
  other five family mocks) without mocking HTTP servers.

## From `async-openai` (Rust)

If you use `async-openai` for OpenAI endpoints, Siumai offers both:

1. **Higher-level portable calls**: Language calls (`generate_text`, `stream_text`) switch cleanly
   across OpenAI, Anthropic, Gemini, Vertex AI Gemini, Amazon Bedrock, compatible presets
   (`ollama`, `vllm`, `openrouter`, `azure_openai`, etc.), and focused vendor integrations such as
   `cohere`, `deepseek`, `groq`, and `xai`. Non-language selectors live in the vendor module,
   such as `openai::embedding("text-embedding-3-small")`.
   [Model-family selectors](../../README.md#choose-a-model-family)
2. **Faithful native OpenAI access** via `Siumai::builder().openai_from_env()?` or
   `siumai-provider-openai` directly: OpenAI Responses API, Files, Vector Stores, Conversations,
   Batches, typed Responses options, and optional Realtime / Responses WebSocket sessions.
3. **Standalone protocol kernel & gateway**: Unlike single-vendor clients, `siumai-protocol-openai`,
   `siumai-protocol-anthropic`, `siumai-protocol-gemini`, and `siumai::server` decode inbound wire
   requests and project canonical responses/streams across OpenAI Chat Completions, OpenAI Responses,
   Anthropic Messages (strict or `MessagesProjectionMode::CrossProtocol`), and Gemini
   GenerateContent, alongside Vercel UI Message Stream v1 (UI history/approval decoding and UI SSE).

## Provider-specific calls

| To migrate | Siumai API |
|---|---|
| Bedrock Agent Runtime Rerank | Use `bedrock::rerank` with SigV4 credentials for portable `rerank(...)` calls (auto-paginating within call limits). For an explicit next-page token, obtain a concrete handle and call `provider.rerank(id)?.rerank_page(request, options).await?`. [Amazon Bedrock guide](../providers/amazon-bedrock.md#rerank-text-candidates) |
| Cohere v2 Chat | Use `cohere` for buffered or streaming language calls with tools. `CohereChatOptions` exposes typed thinking, JSON output, and strict tool controls. [Cohere guide](../providers/cohere.md#v2-chat) |
| Azure OpenAI | Use the deployment name with the Language, Embedding, Image, Speech, or Transcription selector. Resource v1 accepts an explicit Responses handle. [Azure OpenAI guide](../providers/openai-compatible.md#azure-openai-deployments) |
| Mistral | Use `mistral` for Chat Completions, `mistral::embedding` for text vectors, and `mistral::transcription` for final-result transcription. [Mistral guide](../providers/openai-compatible.md#mistral-chat-embeddings-and-transcription) |
| OpenRouter or Perplexity | Bind `OpenRouterOptions` for provider routing, reasoning, or usage reporting. Perplexity defaults to `/v1/agent` (`PerplexityApiMode::Agent`) and supports `perplexity::embedding` (`/v1/embeddings`); select `PerplexityApiMode::Sonar` / `provider.sonar(model)` with `PerplexityOptions` when targeting the legacy Sonar search endpoint. [Preset options](../providers/openai-compatible.md#openrouter-and-perplexity-call-options) |

## Opt-in live verification

Default workspace tests are deterministic and offline. The opt-in `live_smoke` suite exercises
live credentials for every provider whose API key is set in the environment (`OPENAI_API_KEY`,
`GEMINI_API_KEY` / `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `XAI_API_KEY`,
`GROQ_API_KEY`, `MOONSHOT_API_KEY`, `ELEVENLABS_API_KEY`). To run only one provider's billable
smoke test, pass a nextest filter (or omit the filter to run every configured provider):

```sh
cargo nextest run -p siumai --test live_smoke --all-features --run-ignored only -E 'test(openai)' --no-capture
```
