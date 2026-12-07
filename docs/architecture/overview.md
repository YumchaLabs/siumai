# Architecture Overview

Status is current for the V2 source tree. The workspace manifest defines crate membership and the
minimum supported Rust version. The 16 crates compose provider-neutral contracts, provider-owned
execution, and application assembly. [Workspace manifest](../../Cargo.toml)

## Layer map

| Layer | Crates | Ownership |
|---|---|---|
| Shared contracts | `siumai-core` | The object-safe `LanguageModel`, `EmbeddingModel`, `ImageModel`, `SpeechModel`, `TranscriptionModel`, and `RerankModel` traits. Canonical messages, stream events and terminal outcomes, model identity, typed options, redacted errors and partial output, `GenerationConfig` with portable `ReasoningEffort`, and `Usage` with explicit unknown counts. Includes `FallbackLanguageModel` ordered failover, language middleware, and all six offline model mocks. Core has no production Tokio dependency. |
| Transport | `siumai-transport` | Endpoints and credential audiences, HTTP framing and bounds, cancellation, admission, authenticated submission, and replay-aware retries. `SystemProxy` is the default HTTP route. `strict_direct()` and explicit trusted CONNECT provide other routing policies. WebSocket support is opt-in through `websocket`. |
| Wire protocols | `siumai-protocol-openai`, `siumai-protocol-anthropic`, `siumai-protocol-gemini` | HTTP-independent wire codecs and stream state machines: bidirectional inbound request decoding and outbound JSON/SSE encoding for OpenAI Chat Completions, OpenAI Responses, Anthropic Messages (`Strict` and `CrossProtocol` projection modes), and Gemini GenerateContent, plus provider-side client/stream codecs for Gemini Interactions. |
| Native providers | `siumai-provider-openai`, `siumai-provider-anthropic`, `siumai-provider-gemini`, `siumai-provider-bedrock` | Configured credentials and endpoints, typed options and annotations, dated model advice, model handles, and native resources (OpenAI Responses/Files/Vector Stores/Conversations/Batches, Anthropic Messages/Files/Batches/Vertex Claude, Gemini Interactions/GenerateContent/Files/CachedContents/Veo/Vertex Gemini, and Amazon Bedrock Converse/ConverseStream, InvokeModel embeddings and images, and SigV4 Agent Runtime Rerank). |
| Compatibility engines and vendor integrations | `siumai-providers-compat` | OpenAI-compatible and Anthropic-compatible execution engines, 13 compatible presets, and 10 focused vendor modules, all behind additive features with an empty default set. |
| Runtime and macros | `siumai-runtime`, `siumai-macros` | In-memory text and tool loops, typed output with local validation and wire schema lowering, bounded partial JSON and array element streaming, `decide` / `decide_bool` / `decide_typed`, `batch_map` bounded concurrency, `DeferredTool` dynamic tool discovery, `Agent`, delegation, `Conversation`, SmoothStream, and `#[siumai::tool]` with host-injected `#[state]`. |
| Registry | `siumai-registry` | Immutable `route:model` lookup over configured registrations, with one binding per family in each registration and canonical route identity on the resolved handle. |
| Integrations | `siumai-mcp`, `siumai-server` | Lifecycle-safe MCP discovery and catalog fingerprinting, bounded server trust and ingress, four bidirectional model protocol adapters (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Gemini GenerateContent: inbound request decode + JSON/SSE/Axum), and Vercel UI Message Stream Protocol v1 (UI history/approval decoding + UI SSE). |
| Facade | `siumai` | Curated exports, typed `Siumai::builder()` hubs, process-shared lazy selectors, and the six family entry points. The facade exposes optional runtime, Registry, MCP, and server namespaces. |

The 13 compatible presets are `ollama`, `lmstudio`, `vllm`, `openrouter`, `azure-openai`, `mistral`,
`together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, and `nvidia`. The 10
focused vendor features are `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`,
`minimax`, `cohere`, `deepgram`, and `elevenlabs`. Cohere implements native v2 Chat, embedding,
reranking, and model-less transcription. [Provider support policy](../providers/support-policy.md)

Azure OpenAI's resource v1 preset binds Language, Embedding, Image, Speech, and Transcription to
Azure deployments and offers an explicit Responses mode. Mistral adds text embeddings and
final-result transcription alongside Chat Completions. OpenRouter owns typed routing, reasoning,
and usage options, while the Perplexity preset owns Sonar search controls and citation projection.
[Compatible endpoints](../providers/openai-compatible.md)

## Call and dependency flow

1. The application selects a configured provider model through a lazy selector, typed hub,
   provider crate, or Registry. Provider construction and model acquisition are synchronous and
   network-free. `siumai::testing` supplies fixture models at this same boundary.
2. Direct calls use the corresponding family traits. High-level language calls add runtime-owned
   execution policy such as `StopWhen`, `PrepareStep`, approvals, tool dispatch, and schema
   validation. Composable language middleware wraps the model call. The host owns persistence,
   approval authorization, and business routing.
3. The provider binds its exact API mode and credentials. Protocol codecs map canonical contracts
   to wire data. Transport enforces delivery, authentication, and resource bounds. Protocol
   decoders settle provider streams before the runtime consumes their terminal outcome.
4. The server can project canonical responses or runtime streams into downstream JSON and SSE.
   MCP enters through runtime tool bindings. Its session and catalog lifecycles belong to the
   integration, independently of model calls.

The protocol and transport crates both depend on core. Providers compose these lower layers,
while Registry and runtime depend on provider-neutral contracts. The server depends on the
protocol codecs for downstream wire fidelity and on runtime for run events. The facade assembles
feature combinations over those owners. See the [public API guide](public-api.md),
[Registry contract](registry.md), and [transport contract](transport-contract.md).
