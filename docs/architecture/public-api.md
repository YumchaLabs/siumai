# Public API and Ergonomics

Status is current for the V2 source tree. Application code can start with lazy selectors, use a
long-lived typed hub for explicit configuration, or call provider-owned models through the six
family traits. Each entry point preserves the selected provider, model, API mode, and route.

## Selectors and family calls

Selectors such as `openai`, `anthropic`, `google` / `gemini`, `vertex_gemini`, and `ollama` bind a
model ID when first resolved. They cache the successfully configured provider per process so calls
share its HTTP pool and in-flight limits. Initialization can be retried after a configuration
error. Standard Vertex Gemini reads the current access token at request authentication even with a
cached provider. See the [selector inventory](../../README.md#choose-a-model-family) and
[Vertex environment configuration](../providers/google-vertex-gemini.md#environment-and-lazy-selectors).

| Family | Ergonomic entry | Canonical family module |
|---|---|---|
| Language | `generate_text`, `stream_text`, `generate_object`, `stream_object` | `language` |
| Embedding | `embed_text`, `embed_many`, `cosine_similarity` | `embedding` |
| Image | `generate_image` | `image` |
| Speech | `generate_speech` | `speech` |
| Transcription | `transcribe` | `transcription` |
| Rerank | `rerank` | `rerank` |

Language, image, speech, transcription, and rerank entry points return owned `IntoFuture` builders
that implement direct `.await` and expose `.send()` for use with `tokio::spawn`. The embedding
helpers are async functions. All six family modules offer `call(...)` for binding a request and
options to a borrowed live model. The family client obtained from a typed hub also serves as a
model source for its ergonomic entry points.

`LanguageInput` accepts text, canonical messages, or a complete `LanguageRequest`. `MediaPart`,
`ContentPart`, and `Message::user_parts` assemble text, image, audio, and file input. The selected
provider and mode own media validation. Transcription accepts audio bytes or a media part, with
bounded URL ingestion under `transport`. See the
[multimodal example](../../siumai/examples/multimodal_and_embeddings.rs) and
[all modalities example](../../siumai/examples/all_modalities.rs).

## Typed provider hubs and Registry

`Siumai::builder()` uses constructors such as `.openai(key)`, `.openai_from_env()?`, and
`.ollama().build()?`. `SiumaiProviderBuilder::configure` and `try_configure` delegate to the actual
provider builder. `Siumai::from_provider` wraps an already configured provider. Each typed family
client retains both `provider()` and `model()` for use with native methods. Provider-native APIs
such as OpenAI Responses and Files, Anthropic Message Batches, and Gemini Files and Veo stay
available through their provider namespaces and crates.

`RegistryBuilder` accepts host-chosen route IDs and configured providers. Registry resolves a
`route:model` reference synchronously into the requested family trait object. The result can be
used directly in a family call or decorated with language middleware while retaining its route.
See the [Registry contract](registry.md) and [typed hub example](../../siumai/examples/registry_and_builder.rs).

## Agents, tools, and conversation history

- `Agent::builder(model)` combines instructions, tools, and `StopWhen`. High-level calls accept
  step counts, named tool conditions, known token budgets, predicates, and combinations. Use
  `prepare_step` for per-step settings and `on_step_finish` / `on_finish` for lifecycle observation.
  `Agent::stream` returns a `RunStream` for server projections and uses a step-count stop condition.
- `#[siumai::tool]` builds a typed tool with a schema derived from the function's model-visible
  arguments. The generated constructor takes the `#[state]` parameters from the host. Synchronous
  tools can opt into the bounded blocking pool with `blocking`. Set `revision` when the binding's
  behavior changes, including changes to state that alter its semantics.
- `Agent::as_tool(name, description)` exposes a specialist that accepts a `prompt` and returns
  text on clean completion. Delegation inherits cancellation and shares model-step limits with
  its ancestors. Delegated agents also have a depth limit. Use `.with_revision(...)` when replacing
  the delegate behind a tool name.
- `Conversation` commits canonical user, assistant, and tool messages after successful turns.
  Its truncation preserves leading instructions where possible and keeps tool groups intact.
  JSON import is bounded, and the default export rejects URL-backed media. Imported histories
  require known provenance to replay opaque provider items.

See the [offline delegation example](../../siumai/examples/agent_delegation_and_state.rs).

## Structured output and the single-reader stream

`Output::object::<T>()` uses a type that implements `schemars::JsonSchema` and `serde::Deserialize`.
Enable `json-schema` for local schema validation. Output modes also cover text, JSON, arrays, and
choices. The runtime validates against the original caller schema with local references and
lowers a separate wire schema per API dialect.

| `SchemaDialect` | Wire lowering |
|---|---|
| `OpenAiStrict` | Closes objects, makes optional fields required and nullable, wraps non-object roots, hoists `$defs`, and rejects open maps. |
| `Anthropic` | Closes structs, rejects open maps, and wraps non-object roots. |
| `Gemini` | Lowers `const` to a single-element `enum`. |
| `Generic` | Uses the generic schema shape. |

Tools can run before the final typed result is decoded. `.repair_once()` allows a single repair
attempt with executable tools cleared and provider-enforced tool suppression. See the
[structured output example](../../siumai/examples/structured_and_tools.rs).

`StreamText` provides `text_stream`, `full_stream`, `partial_output_stream`,
`typed_partial_stream`, and `element_stream` over one cursor. `finish().await` drains it and runs
final validation. Dropping the stream cancels its active child. SmoothStream uses
`StreamText::smooth_text_stream` or the standalone `smooth_text_stream` adapter to rechunk text
by word, line, or character, with optional pacing. Partial output is provisional until settlement.

## Middleware and deterministic tests

Core language model layers wrap generation and streaming with `wrap_language_model`,
`wrap_shared_language_model`, or a selector's `.with_middleware(...)`. The first layer registered
is outermost. `DefaultSettingsMiddleware` sets defaults. `ExtractReasoningMiddleware` and
`ExtractJsonMiddleware` normalize model text. `SimulateStreamingMiddleware` adapts buffered
responses into a stream.

`TracingMiddleware` emits sanitized spans and events using OpenTelemetry GenAI semantic
attributes. `TelemetryMiddleware` reports call timing, usage, and outcomes to a host callback.
Place telemetry outside a cache to observe logical calls and inside a cache to observe calls that
reach the model. `GuardrailMiddleware` applies host request and output policy. Stream output hooks
check settlement, so callers that require approval before display must buffer text. Put
request transforms and guardrails outside `CacheMiddleware`, which can use a bounded
`InMemoryResponseCache`. A cache with a guardrail below it bypasses caching.

`siumai::testing` re-exports deterministic mocks for all six families. The mocks use shared
scripts and bounded request recordings. `MockLanguageModel` supports canonical stream fixtures,
tool calls, and text chunks. Use the same model entry points when testing a tool loop, middleware,
or a family call. See the [middleware and testing example](../../siumai/examples/middleware_and_testing.rs).

## Server and MCP integrations

The `server` feature enables Axum response helpers and the three downstream projections.

- Vercel AI SDK UI Message Stream Protocol v1 uses `x-vercel-ai-ui-message-stream: v1`.
  `convert_ui_messages_to_model_messages` handles bounded `useChat` history.
  `into_ui_message_sse_response` projects `StreamText`, and `into_run_ui_message_sse_response`
  projects a `RunStream` with tool lifecycle events. See the [Vercel stream protocol](https://ai-sdk.dev/docs/ai-sdk-ui/stream-protocol).
- A run suspended for approval emits `tool-approval-request` with an opaque approval ID. Denied
  run outcomes can emit `tool-approval-response` and `tool-output-denied`. Cancelled runs emit
  `abort`. On ingress, `extract_ui_approval_decisions` decodes `approval-responded` parts. The host
  authenticates the actor, associates the ID with the pending run, step, and frozen tool call,
  and uses the frozen tool input for any authorized execution. Pending state and continuation
  belong to the host. The example streams an acknowledgement of parsed decisions. See the
  [Vercel tool approval flow](https://ai-sdk.dev/docs/ai-sdk-ui/chatbot-tool-usage)
  and [Axum gateway example](../../siumai/examples/anthropic_and_ui_approval_gateway.rs).
- OpenAI Chat Completions SSE projects a canonical `LanguageStream` for `/v1/chat/completions`
  through `into_openai_chat_sse_response`. Anthropic Messages projects JSON and named SSE events
  for `/v1/messages` through `into_anthropic_messages_json_response` and
  `into_anthropic_messages_sse_response`, enabled by `siumai-server/anthropic-sse`. Anthropic JSON
  requires known input and output token counts. The host chooses a public model ID and mounts
  routes and request decoders. `ServerGateway::generate` and `stream` are single-call entry
  points. Local tool execution through `run` / `run_stream` requires an enabled tool route and
  trusted host policy.

The `mcp` feature exposes `McpClient::stdio_trusted` for a trusted host-owned process,
`McpClient::http` for Streamable HTTP, and `McpClient::http_with_bearer` for authenticated HTTP.
`.into_tools().await?` discovers runtime tools that retain the session. Catalog invalidation
rejects subsequent dispatch from stale bindings. The HTTP quickstarts require host approval by
default, and trusted stdio opts into auto-approval. See the [MCP transport contract](transport-contract.md#mcp-transport).
