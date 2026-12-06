# Architecture Overview

Siumai is organized as a strictly layered 15-crate Rust workspace where dependencies flow from
provider-neutral contracts toward concrete providers and ergonomic application assembly.

## Layer Map

1. **Shared Contracts (`siumai-core`)**
   - Small, object-safe model-family traits (`LanguageModel`, `EmbeddingModel`, `RerankModel`,
     `ImageModel`, `SpeechModel`, `TranscriptionModel`).
   - Canonical messages, content parts, `GenerationConfig` (including portable `ReasoningEffort`),
     `Usage` (preserving `Unknown` vs `Known(0)`), typed `Error` with redacted `PartialLanguageOutput`,
     and composable `LanguageModelMiddleware` (`DefaultSettingsMiddleware`,
     `ExtractReasoningMiddleware`, `ExtractJsonMiddleware`, `SimulateStreamingMiddleware`,
     `TracingMiddleware`).
   - Zero production `tokio` runtime dependency.

2. **Transport (`siumai-transport`)**
   - HTTP transport, endpoint policies, retries, replay safety, bounded bodies, and redacted
     diagnostics.
   - Default route is `HttpTransportRoute::SystemProxy` (respects `HTTP_PROXY`/`HTTPS_PROXY`/
     `NO_PROXY`), with opt-in `ProviderHttpTransportSettings::strict_direct()` (`Direct` + DNS/peer
     SSRF guards), `TrustedConnect`, and custom `reqwest::Client`.
   - WebSocket support is strictly opt-in behind the `websocket` feature flag.

3. **Protocol Codecs (`siumai-protocol-openai`, `siumai-protocol-anthropic`, `siumai-protocol-gemini`)**
   - Pure HTTP-free wire request/response mapping, SSE decoders, stream state machines, and
     outbound OpenAI Chat Completions SSE encoding (`ChatCompletionsSseEncoder`).

4. **Providers (`siumai-provider-openai`, `siumai-provider-anthropic`, `siumai-provider-gemini`, `siumai-providers-compat`)**
   - Flagship native providers own official credentials, `from_env()`, typed options, model
     advisories, and native resources (`siumai-provider-anthropic` includes Vertex AI Claude behind
     the `vertex` feature).
   - `siumai-providers-compat` consolidates the OpenAI-compatible and Anthropic-compatible engines,
     8 zero-ceremony presets (`ollama`, `openrouter`, `azure-openai`, `mistral`, `together`,
     `fireworks`, `perplexity`, `cerebras`), and 10 focused vendor modules (`deepseek`, `groq`,
     `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs`)
     behind additive Cargo features (`default = []`).

5. **Runtime, Macros, Routing, and Integrations**
   - `siumai-runtime`: in-memory high-level SDK (`generate_text`, `stream_text`, `generate_object`,
     `stream_object`, unified `Output<T>`, two-stage `SchemaDialect`, bounded O(N) `partial_json` +
     `ArrayElementExtractor`, `StopWhen`, `PrepareStep`, single-reader `StreamText`, `Agent`,
     `Tool::typed`, `ToolLoop`, `OutputDescriptor`).
   - `siumai-macros`: thin `#[tool]` attribute macro desugaring onto `Tool::typed` + `schemars`.
   - `siumai-registry`: immutable, network-free local route lookup (`route:model`).
   - `siumai-mcp`: lifecycle-safe `rmcp` integration with catalog fingerprinting, stale-catalog
     invalidation, and quickstart `McpClient::stdio_trusted(...).await?.into_tools().await?`.
   - `siumai-server`: bounded Axum gateway projections including Vercel AI SDK UI Message Stream
     Protocol v1 (`x-vercel-ai-ui-message-stream: v1`) and OpenAI `/v1/chat/completions` SSE
     (reusing `ChatCompletionsSseEncoder`, zero branded provider dependencies).

6. **Application Facade (`siumai`)**
   - Process-shared lazy selectors (`openai("gpt-5")`, `anthropic(...)`, `google(...)`,
     `ollama(...)`, etc.) with retryable environment initialization and middleware attachment.
   - Unified `Siumai::builder()` hub construction without duplicated per-provider typestate stages.
   - Curated `prelude::*`, provider namespaces, and optional `registry`, `runtime`, `macros`,
     `mcp`, and `server` re-exports.
