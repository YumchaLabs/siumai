# Architecture Overview

Status is current for Siumai `0.12.0`. The workspace manifest defines crate membership and the
minimum supported Rust version. The 19 crates compose provider-neutral contracts, lower-layer
reusable execution kernels, provider-owned implementations, and application assembly with strictly
acyclic downward dependencies. [Workspace manifest](../../Cargo.toml)

## Layer map

| Layer | Crates | Ownership |
|---|---|---|
| Shared contracts | `siumai-core` | Zero-workspace-dependency contracts: the 8 object-safe family traits (`LanguageModel`, `EmbeddingModel`, `ImageModel`, `ImageEditModel`, `SpeechModel`, `TranscriptionModel`, `RerankModel`, `VideoModel`), canonical messages, stream events and terminal outcomes, execution identity (`executed_descriptor`, `executed_route`), `FallbackPlan`, `StructuredOutputSchemaRules`, `MaskSemantics`, unified `Error` owning optional `PartialLanguageOutput` and diagnostic helpers, `Usage` preserving unknown counts, `FallbackLanguageModel`, middleware (`LanguageModelMiddleware`, `EmbeddingModelMiddleware`, `ImageModelMiddleware`), and offline mocks. Core has no production Tokio dependency. |
| Transport | `siumai-transport` | Endpoints and credential audiences, HTTP framing and bounds (including aggregate in-flight `max_total_buffered_response_bytes` and `max_idle_connections_per_host`), cancellation, admission, authenticated submission, replay-aware retries, `TrustedHttpClient`, `parse_retry_after`, and opt-in `websocket`. `SystemProxy` is the default HTTP route; `strict_direct()` and explicit `TrustedConnect` provide hardened policies. |
| Wire protocols | `siumai-protocol-openai`, `siumai-protocol-anthropic`, `siumai-protocol-gemini` | HTTP-independent wire codecs and stream state machines: bidirectional inbound request decoding and outbound JSON/SSE encoding for OpenAI Chat Completions, OpenAI Responses, Anthropic Messages (including `usage.iterations` attribution and `Strict`/`CrossProtocol` modes), and Gemini GenerateContent, plus Gemini Interactions client/stream codecs (`previous_interaction_id`, `background`). |
| Reusable compat kernel | `siumai-compat-core` | Zero-brand lower-layer execution engines (`openai-compatible` and `anthropic-compatible`) plus shared bounded SSE lifecycle framing (`SseFrames`), HTTP error/diagnostic decoding (`param`, `code`, `type`, delta-seconds and HTTP-date `Retry-After`), and bounded async job polling (`poll_until_ready`). Depends on no branded provider crate or preset crate. |
| Native providers | `siumai-provider-openai`, `siumai-provider-anthropic`, `siumai-provider-gemini`, `siumai-provider-bedrock`, `siumai-provider-cohere`, `siumai-provider-audio` | Configured credentials and endpoints, typed options and annotations, dated model advisories, concrete model handles, and native resources. Includes OpenAI Responses/Chat/Images/`/v1/images/edits`/Audio/Files/Batches, Anthropic & Vertex Claude Messages/Batches/Files, Gemini Interactions/GenerateContent/Nano Banana 3/Files/CachedContents/Veo `VideoModel`/Vertex Gemini, Bedrock Converse/InvokeModel/Rerank/`ImageEditModel` (with palette-based PNG mask inversion), native Cohere v2 Chat (`logprobs`)/Multimodal Embeddings/Rerank/Modeled Transcription, and Deepgram + ElevenLabs audio (`siumai-provider-audio`). No native provider crate depends on `siumai-providers-compat`. |
| Presets and compat vendors | `siumai-providers-compat` | 13 OpenAI-compatible presets and 7 multi-mode OpenAI/Anthropic-compatible vendors (`deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, including portable `VideoModel` adapters for Alibaba Wan, Volcengine ARK, xAI Grok Video, and MiniMax), built over `siumai-compat-core` behind additive features with an empty default set. |
| Runtime and macros | `siumai-runtime`, `siumai-macros` | Single canonical `RunEngine`, `Agent<T>`, `RunOutcome<T>`, and `RunStream<T>`; strict separation of `StopWhen` (business predicates) and `RunBudget` (hard caps); reversible wire schema lowering driven by `StructuredOutputSchemaRules` with bounded-buffered streaming and observable repair steps; per-candidate fallback history projection; async fallible `prepare_step` and full lifecycle callbacks; `history` compaction primitives and `Conversation::commit(&outcome)`; `decide`/`batch_map`/`DeferredTool`/SmoothStream; and `#[siumai::tool]` keeping the original Rust function directly callable while generating `<fn>_tool(state...) -> Tool`. |
| Registry | `siumai-registry` | Immutable `route:model` lookup over configured registrations across all 8 model families, accepting `impl TryIntoModelReference` and stamping canonical route identity onto resolved handles. |
| Integrations | `siumai-mcp`, `siumai-server` | `McpSession` (stdio and composable `McpHttpConfig` Streamable HTTP, resources, prompts, roots, elicitation, pre-approval local JSON Schema validation, 3-way execution outcomes, live progress forwarding); `siumai-server` single `RunStream<T>` UI Message Stream v1 projection (AI SDK v7.1.4 chunks), pre-allocation bounded JSON/SSE framing, composable Axum `BoundedJson<T>`, and four bidirectional model wire protocols. |
| Facade | `siumai` | Curated exports, upgraded `Siumai::builder()`/`Siumai<P>` (`Deref<Target = P>`, returning concrete `P::Model` directly without wrapper structs), dual-namespace vendor selectors (`openai("...")` + `openai::embedding(...)`), consistent `IntoFuture` family builders with deferred env resolution, granular `server-ui`/`server-*` features, and a slim curated `prelude`. |

## Call and dependency flow

1. The application selects a configured provider model through a dual-namespace lazy selector,
   `Siumai::builder()`, direct provider crate, or `Registry`. Provider construction and model
   acquisition are synchronous and network-free.
2. Direct calls use the 8 family traits. High-level language calls enter the single `RunEngine`
   through `Agent<T>`, `generate_text`, `stream_text`, `generate_object`, or `stream_object`,
   settling to `RunOutcome<T>`.
3. Native providers compose `siumai-core`, `siumai-transport`, protocol codecs, and (where needed)
   `siumai-compat-core` — never `siumai-providers-compat`, `siumai-registry`, or `siumai`.
4. `siumai-server` projects canonical responses or `RunStream<T>` into pre-allocation bounded JSON
   and SSE; `server-ui` requires zero downstream model-protocol codec crates. `siumai-mcp` enters
   through `McpSession` and runtime tool bindings.

See the [public API guide](public-api.md), [Registry contract](registry.md),
[transport contract](transport-contract.md), and [v0.12 migration guide](../migration/v0.12.md).
