# `siumai`

The curated application facade for the Siumai AI SDK workspace.

## Three Complementary Entry Paths

### 1. Zero-Ceremony Lazy Selectors

```rust,no_run
# #[cfg(all(feature = "openai", feature = "runtime"))]
# async fn demo() -> Result<(), Box<dyn std::error::Error>> {
use siumai::prelude::*;

let res = generate_text(openai("gpt-5"))
    .system("Answer in one sentence.")
    .prompt("Why do systems programmers like Rust?")
    .reasoning(ReasoningEffort::Low)
    .await?;

println!("{}", res.text());
# Ok(())
# }
# fn main() {}
```

### 2. Typed Provider Hubs (`Siumai::builder()`)

```rust,no_run
# #[cfg(all(feature = "openai", feature = "ollama"))]
# fn demo() -> Result<(), Box<dyn std::error::Error>> {
use siumai::Siumai;

let cloud = Siumai::builder().openai("example-openai-key").build()?;
let local = Siumai::builder().ollama().build()?;

let _gpt = cloud.language("gpt-5")?;
let _llama = local.language("llama3.3")?;
# Ok(())
# }
# fn main() {}
```

### 3. Middleware, Structured Output, and `#[tool]`

```rust,no_run
# #[cfg(all(feature = "ollama", feature = "runtime", feature = "macros"))]
# async fn demo() -> Result<(), Box<dyn std::error::Error>> {
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use siumai::prelude::*;

/// Return a mocked temperature for a city.
#[siumai::tool(read_only)]
async fn get_weather(city: String) -> Result<serde_json::Value, String> {
    Ok(serde_json::json!({ "city": city, "temp_c": 22 }))
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
struct Forecast {
    city: String,
    temp_c: i32,
}

let model = ollama("llama3.3")
    .with_middleware(ExtractReasoningMiddleware::think());

let res = generate_text(model)
    .prompt("Check weather in Tokyo.")
    .tool(get_weather)
    .output(Output::object::<Forecast>().repair_once())
    .await?;

println!("{:?}", res.output);
# Ok(())
# }
# fn main() {}
```

## Features

- Default: `runtime`, `json-schema`, `macros`, `registry`
- Native providers: `openai`, `openai-realtime`, `openai-responses-websocket`, `anthropic`, `google-vertex-anthropic`, `google`
- Presets & compatible engines: `ollama`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `openai-compatible`, `anthropic-compatible`
- Focused vendors: `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs`
- Integrations: `mcp`, `server`, `all-providers`
