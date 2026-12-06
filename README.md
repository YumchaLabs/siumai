# Siumai

**Ergonomic, provider-faithful AI SDK and agent runtime for Rust.**

Siumai gives Rust developers Vercel AI SDK-grade ergonomics (`generate_text`, `stream_text`,
`Output::object::<T>()`, `#[tool]`, `Agent`, composable middleware, and Vercel UI Message Stream v1
for `useChat`) backed by Rust's type system, zero-`unsafe` safety, secret-redacted diagnostics, and
exact provider-native fidelity.

## Quickstart

```toml
[dependencies]
siumai = { version = "0.11.0-beta.12", features = ["openai"] }
tokio = { version = "1", features = ["full"] }
```

### 1. Text & Streaming in 3 Lines

```rust,no_run
use futures::StreamExt;
use siumai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Process-shared provider pool initialized lazily from OPENAI_API_KEY
    let res = generate_text(openai("gpt-5"))
        .system("You are a concise Rust tutor.")
        .prompt("Explain ownership in one sentence.")
        .reasoning(ReasoningEffort::Low)
        .await?;
    println!("{}", res.text());

    // Single-reader streaming with automatic drop-cancellation
    let mut stream = stream_text(openai("gpt-5"))
        .prompt("Write a haiku about Rust.")
        .await?;
    {
        let mut text = Box::pin(stream.text_stream());
        while let Some(delta) = text.next().await {
            print!("{}", delta?);
        }
    }
    let finished = stream.finish().await?;
    println!("\nUsage: {:?}", finished.total_usage());
    Ok(())
}
```

### 2. Typed Tools (`#[tool]`), Multi-Step `Agent`, and Structured Outputs

```rust,no_run
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use siumai::prelude::*;

/// Look up current weather for a city.
#[siumai::tool(read_only)]
async fn get_weather(city: String) -> Result<serde_json::Value, String> {
    Ok(serde_json::json!({ "city": city, "temp_c": 22 }))
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
struct PackingPlan {
    city: String,
    items: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::builder(openai("gpt-5"))
        .instructions("Check the weather before suggesting items.")
        .tool(get_weather)
        .max_steps(5)
        .build()?;

    // Tools run in steps 1..N; final step validates & decodes PackingPlan strictly.
    let res = agent
        .generate("What should I pack for Tokyo?")
        .output(Output::object::<PackingPlan>().repair_once())
        .await?;

    println!("{:#?}", res.output);
    Ok(())
}
```

### 3. Local Models (Ollama / vLLM / LM Studio) & `Siumai::builder()`

```rust,no_run
use siumai::prelude::*;

# async fn demo() -> Result<(), Box<dyn std::error::Error>> {
// One-line local Ollama (http://127.0.0.1:11434/v1, no API key required)
let res = generate_text(ollama("llama3.3")).prompt("Hello!").await?;

// Explicit typed provider hubs via Siumai::builder()
let hub = Siumai::builder().openai_from_env()?;
let local = Siumai::builder().ollama().build()?;
let vllm = Siumai::builder()
    .openai_compatible("vllm", "http://127.0.0.1:8000/v1")?
    .build()?;
# let _ = (res, hub, local, vllm);
# Ok(())
# }
```

### 4. Full-Stack Axum Streaming (`@ai-sdk/react` `useChat` + OpenAI SSE)

Enable `features = ["openai", "server"]` to serve Vercel AI SDK UI Message Stream Protocol v1
(`x-vercel-ai-ui-message-stream: v1`) or OpenAI `/v1/chat/completions` SSE directly from Axum.

### 5. Lifecycle-Safe MCP Tools

Enable `features = ["mcp"]` to connect local stdio or Streamable HTTP MCP servers with catalog
fingerprinting and stale-catalog invalidation:

```rust,no_run
# #[cfg(all(feature = "openai", feature = "mcp"))]
# async fn mcp_demo() -> Result<(), Box<dyn std::error::Error>> {
use siumai::mcp::McpClient;
use siumai::prelude::*;

let tools = McpClient::stdio_trusted("npx", ["-y", "@modelcontextprotocol/server-filesystem", "."])
    .await?
    .into_tools()
    .await?;

let res = generate_text(openai("gpt-5"))
    .prompt("Summarize Cargo.toml")
    .tools(tools)
    .await?;
# let _ = res;
# Ok(())
# }
```

## Workspace Architecture (15 Crates)

| Layer | Crates | Responsibility |
|---|---|---|
| **Facade** | `siumai` | Curated entry points, lazy selectors, `Siumai::builder()`, feature assembly |
| **Core Contracts** | `siumai-core` | Zero-Tokio-runtime model traits, messages, streams, middleware, `Usage`, `Error` |
| **Transport** | `siumai-transport` | HTTP & optional `websocket` transport, `SystemProxy` default + `strict_direct()` SSRF guard, retries, redaction |
| **Wire Protocols** | `siumai-protocol-openai`, `siumai-protocol-anthropic`, `siumai-protocol-gemini` | HTTP-free wire codecs and protocol stream state machines |
| **Flagship Providers** | `siumai-provider-openai`, `siumai-provider-anthropic` (incl. `vertex`), `siumai-provider-gemini` | Native provider construction, auth, typed options, native resources |
| **Compatible & Focused Providers** | `siumai-providers-compat` | Feature-gated OpenAI/Anthropic compatible engines, 8 zero-ceremony presets (`ollama`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`), and 10 focused vendors (`deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs`) |
| **Runtime & Macros** | `siumai-runtime`, `siumai-macros` | `generate_text`, `stream_text`, `Output<T>`, two-stage `SchemaDialect`, `partial_json`, `Agent`, `Tool`, `#[tool]` |
| **Routing & Integrations** | `siumai-registry`, `siumai-mcp`, `siumai-server` | Immutable local routing, `rmcp` MCP integration, Vercel UI Stream v1 & OpenAI SSE Axum server adapters |

## Feature Flags (`siumai`)

- Default features: `["runtime", "json-schema", "macros", "registry"]` (no provider enabled by default).
- Flagship providers: `openai`, `openai-realtime`, `openai-responses-websocket`, `anthropic`, `google-vertex-anthropic`, `google`.
- Presets & compatible engines: `ollama`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `openai-compatible`, `anthropic-compatible`.
- Focused vendors: `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs`.
- Integrations: `mcp`, `server`, `all-providers`.

## Documentation

- [Architecture Overview](docs/architecture/overview.md)
- [Public API & Ergonomics](docs/architecture/public-api.md)
- [Migration Guide](docs/migration/siumai-next.md)
- [Repository Scripts](scripts/README.md)

## License

Dual-licensed under MIT OR Apache-2.0.
