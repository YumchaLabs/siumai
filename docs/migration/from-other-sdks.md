# Migrating to Siumai V2 from Other AI SDKs

This guide maps common patterns from **Vercel AI SDK**, **`rig-core`**, and **`async-openai`** to
Siumai V2. Siumai combines a Vercel-style ergonomic runtime, Rust-native typed tools and failover,
and a standalone bidirectional protocol kernel for multi-protocol gateways.

## At a glance

| Capability | Vercel AI SDK (TS) | `rig-core` (Rust) | `async-openai` (Rust) | Siumai V2 (Rust) |
|---|---|---|---|---|
| Generate / stream text | `generateText` / `streamText` | `agent.prompt` / `stream_prompt` | `client.responses().create(...)` | `generate_text` / `stream_text` (`IntoFuture`) |
| Structured output | `Output.object({ schema })` | `extractor::<T>` | Manual JSON schema + `serde` | `.output(Output::object::<T>().repair_once())` |
| Typed tools + host state | `tool({ inputSchema, execute })` | `impl Tool for MyTool` | Manual JSON tool loop | `#[siumai::tool]` + `#[state]` injection |
| Dynamic tool discovery | Custom `prepareStep` | Manual tool list | Manual | `DeferredTool` + built-in `search_tools` |
| Multi-provider failover | Application wrapper | Application wrapper | Single protocol | `FallbackLanguageModel::builder(...)` |
| Classification & batching | Custom schema + `Promise.all` | Custom extractor | Manual | `decide` / `decide_bool` / `decide_typed` & `batch_map` |
| Native provider resources | Partial | Limited | OpenAI-only | Native OpenAI, Anthropic, Gemini, Vertex, Bedrock |
| Multi-protocol gateway | UI Stream only | None | None | 4 bidirectional model wire protocols + Vercel UI Stream v1 (`siumai::server`) |
| Offline deterministic tests | Mock helpers | Custom mocks | HTTP mocks | `siumai::testing` (all 6 model families) |

## From Vercel AI SDK (TypeScript)

Siumai's runtime mirrors the high-level ergonomics of Vercel AI SDK while keeping Rust type safety
and native provider resources first-class. Enable the default features (`runtime`, `json-schema`,
`macros`, `registry`) plus `openai`, and include `serde` and `schemars` for typed outputs:

```toml
[dependencies]
siumai = { path = "../siumai/siumai", features = ["openai"] }
serde = { version = "1", features = ["derive"] }
schemars = "1"
```

```rust,no_run
use schemars::JsonSchema;
use serde::Deserialize;
use siumai::prelude::*;

#[derive(Deserialize, JsonSchema)]
struct Summary {
    headline: String,
    sentiment: String,
}

#[siumai::tool]
async fn fetch_ticket(id: String, #[state] tenant: String) -> String {
    format!("{tenant}:{id}:open")
}

async fn example() -> Result<(), Error> {
    let result = generate_text(openai("gpt-5"))
        .system("Summarize the support ticket.")
        .prompt("Check ticket T-42.")
        .tool(fetch_ticket("acme".to_owned()))
        .output(Output::object::<Summary>().repair_once())
        .stop_when(StopWhen::step_count(4))
        .await?;

    println!("{} ({})", result.output.headline, result.output.sentiment);
    Ok(())
}
```

Key mappings:

- `openai("gpt-5")` / `anthropic("claude-sonnet-4-6")` / `google("gemini-2.5-flash")` /
  `bedrock("amazon.nova-lite-v1:0")` / `vertex_gemini("gemini-2.5-flash")` map directly to
  process-shared lazy selectors (no manual client plumbing required).
- `stopWhen` -> `StopWhen::{step_count, has_tool_call, all, any, token_budget, no_tool_calls, custom}`.
- `prepareStep` -> `.prepare_step(...)` (and built-in `.deferred_tool(...)` for dynamic tool discovery).
- `smoothStream` -> `stream.smooth_text_stream(SmoothStreamOptions::word())`.
- `useChat` backend -> `siumai::server::{convert_ui_messages_to_model_messages, into_ui_message_sse_response, into_run_ui_message_sse_response}` with full bidirectional tool approval support.

## From `rig-core` (Rust)

Replace trait boilerplate (`impl Tool`, separate `Extractor` vs `Agent` builders, per-provider
client wrappers) with unified builders and `#[siumai::tool]`:

- **Tools**: Replace `Tool::NAME` / `Tool::definition` / `Tool::call` with a plain function
  annotated with `#[siumai::tool]`. Host dependencies (database pools, HTTP clients, tenant IDs)
  marked with `#[state]` are injected when registering the tool and omitted from the JSON Schema
  sent to the model.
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
   across OpenAI, Anthropic, Gemini, Vertex AI Gemini, Amazon Bedrock, 13 compatible presets
   (`ollama`, `vllm`, `openrouter`, `azure_openai`, etc.), and focused vendor integrations such as
   `deepseek`, `groq`, and `xai`. For embeddings, images, speech, transcription, and reranking, see
   the [six-family selector table](../../README.md#choose-a-model-family) for each provider's
   supported families.
2. **Faithful native OpenAI access** via `Siumai::builder().openai_from_env()?` or
   `siumai-provider-openai` directly: OpenAI Responses API, Files, Vector Stores, Conversations,
   Batches, typed Responses options, and optional Realtime / Responses WebSocket sessions.
3. **Standalone protocol kernel & gateway**: Unlike single-vendor clients, `siumai-protocol-openai`,
   `siumai-protocol-anthropic`, `siumai-protocol-gemini`, and `siumai::server` decode inbound wire
   requests and project canonical responses/streams across OpenAI Chat Completions, OpenAI Responses,
   Anthropic Messages (strict or `MessagesProjectionMode::CrossProtocol`), and Gemini
   GenerateContent, alongside Vercel UI Message Stream v1 (UI history/approval decoding and UI SSE).

## Opt-in live verification

Default workspace tests are deterministic and offline. To smoke-test live credentials and
cross-protocol streaming against your configured environment variables (`OPENAI_API_KEY`,
`GEMINI_API_KEY` / `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`):

```sh
cargo test -p siumai --test live_smoke --all-features -- --ignored --nocapture
```
