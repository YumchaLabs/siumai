# Migrate from Siumai 0.11.x to V2

This guide targets the V2 source tree. It covers upgrading applications built against
`0.11.0-beta.12`, the earlier 0.11.x typed builders, and the older universal client. Use Rust 1.95
or later and enable the features for the providers and entry points your application uses. The
manifest version in the checkout is `0.11.0-beta.12`. Use the V2 checkout as the Cargo source for
these APIs. See the [workspace quickstart](../../README.md#quickstart).

## 1. Update direct dependencies and feature flags

The workspace now has 15 crates. Applications using only `siumai` can continue to enable a focused
vendor by its facade feature. Update direct crate dependencies as follows.

| Previous dependency | V2 dependency and Rust module |
|---|---|
| `siumai-openai-compatible` | `siumai-providers-compat` with `openai-compatible`, then `siumai_providers_compat::openai_compatible` |
| `siumai-anthropic-compatible` | `siumai-providers-compat` with `anthropic-compatible`, then `siumai_providers_compat::anthropic_compatible` |
| `siumai-provider-google-vertex` (Claude) | `siumai-provider-anthropic` with `vertex`, then `siumai_provider_anthropic::vertex`. The facade feature is `google-vertex-anthropic`. |
| `siumai-provider-{alibaba,cohere,deepgram,deepseek,elevenlabs,groq,minimax,moonshotai,volcengine,xai}` | `siumai-providers-compat` with the same vendor feature and its module under `siumai_providers_compat` |

The default facade set is `runtime`, `json-schema`, `macros`, and `registry`. Add provider
features explicitly, or select `all-providers` for the provider, preset, and compatible engine
features. Enable `server`, `mcp`, `openai-realtime`, and `openai-responses-websocket`
individually as needed. The 13 compatible presets are `ollama`, `lmstudio`, `vllm`, `openrouter`,
`azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`,
`siliconflow`, and `nvidia`. See the [facade feature table](../../siumai/README.md#cargo-features).

## 2. Choose a selector or replace the typed construction stages

For environment-based application code, start with `generate_text(openai(model)).prompt(text)`
and await the builder. Selectors keep one configured provider per process and resolve the model
locally. Use the equivalent family selector and entry point for embedding, image, speech,
transcription, or rerank. See the [six family entry points](../../README.md#choose-a-model-family).

For explicit construction, move credential and endpoint inputs onto the constructor and use
`SiumaiProviderBuilder::configure` to customize the provider builder. For example, an old
`.openai().api_key(key)` stage chain becomes `.openai(key)`. Replace `.configure_provider(...)`
with `.configure(...)`, or use `.try_configure(...)` when the configuration closure is fallible.
`Siumai::from_provider(provider)` wraps an already configured provider.

```rust,no_run
use siumai::{Siumai, transport::ProviderHttpTransportSettings};

let hub = Siumai::builder()
    .openai_env_builder()?
    .configure(|builder| {
        builder.with_http_transport_settings(ProviderHttpTransportSettings::strict_direct())
    })
    .build()?;
let client = hub.language("gpt-5")?;
# let _ = client;
# Ok::<(), Box<dyn std::error::Error>>(())
```

For environment settings with default transport, use `Siumai::builder().openai_from_env()?`.
For loopback Ollama, use `Siumai::builder().ollama().build()?`. An OpenAI-compatible gateway
can use `Siumai::builder().openai_compatible(name, base_url)?.build()?`. Choose the explicit
provider profile when you need Responses mode, a caller-supplied replay domain, or trust for a
developer-configured private origin. See the [compatible endpoint guide](../providers/openai-compatible.md).

`google` selects the Gemini API. Enable `google-vertex-gemini` for Vertex AI publisher endpoints
(`vertex` on `siumai-provider-gemini`). Standard mode uses project and location with OAuth 2.0.
Express mode uses `GOOGLE_VERTEX_API_KEY` with its own endpoint. See the
[Vertex Gemini migration and setup](../providers/google-vertex-gemini.md).

## 3. Move calls to model families and typed options

| Previous pattern | V2 pattern |
|---|---|
| Universal client, capability flags, or downcasts | Acquire a family client from a typed hub or provider. Pass it to the corresponding model-family API. Keep the concrete provider for native operations. |
| `siumai::families`, free-standing `*_with_options`, or flat `*Call` imports | Use `siumai::{language, embedding, image, speech, transcription, rerank}`. Each module exposes `call(&model, input_or_request)`. The client has an equivalent `.call(...)`. |
| Bare facade or runtime `generate` and `stream` | For one call, use `siumai::language::{generate, stream}` or the typed language client. For prompts with tools and structured output, use `generate_text` or `stream_text`. For explicit orchestration, use `Runtime::{generate, stream}` or a `ToolLoop`. |
| `AgentInput` | Use `LanguageInput`, or pass a string, `Message`, message list, or `LanguageRequest` to an entry point that accepts it. |
| Raw provider settings carried in portable fields | Use the provider's typed options with `.with_provider_options(&options)?` on a bound family call, and attach typed provider annotations to the message, part, or tool they modify. |
| `FinishReason` and `LanguageResponseStatus` | Match `LanguageTermination` on the response or final stream result. Handle setup errors separately from the one terminal outcome of an established stream. |

Await the high-level text, image, speech, transcription, and rerank builders directly. Use
`.send()` when a caller such as `tokio::spawn` expects a future. `embed_text` and `embed_many`
are async helpers. For explicit embedding dimensions or options, construct an `EmbeddingRequest`
and use `embedding::call(&model, request).embed().await`.

OpenAI's `language` defaults to Responses, with `chat_completions` available on the provider.
Gemini's `language` defaults to Interactions, with `generate_content` available explicitly. A
provider's default Registry binding follows its documented mode. Preserve `UsageValue::Unknown`
when metrics are absent. Direct language failures expose bounded partial output on
`LanguageCallError::partial()` or via `into_parts()`. `into_error()` discards that observation.
See the [family call and stream contracts](../architecture/public-api.md).

## 4. Register already configured providers and attach middleware at the model

Use `RegistryBuilderExt::register_provider` with a typed hub's `provider()`, or register a
provider's explicit mode-specific registration. Build the immutable registry and resolve
`route:model` through the requested family accessor. To change routes, rebuild the Registry and
replace the snapshot in the host. Replace `Registry::evaluate` with host policy that inspects the
provider's dated support evidence. Model IDs stay open after local resolution.

Replace `RegistryMiddleware` or old execution decorators with model wrappers. For language, pass
the routed handle to `wrap_shared_language_model` and add defaults, tracing, telemetry,
guardrails, or caching with `.layer(...)`. Put request transforms and guardrails outside the
cache. Use `siumai::testing` mocks to verify the same call paths offline. See the
[Registry example](../../siumai/examples/registry_and_builder.rs) and
[middleware example](../../siumai/examples/middleware_and_testing.rs).

## 5. Move tool-loop state and approvals to the host

The `RunStore`, durable snapshot v8, tool journal, and HMAC approval machinery were removed from
the runtime. Keep active runs in memory through `Agent` or `ToolLoop`. Before upgrading a process
with pending durable runs, drain or reconcile them with the old runtime and retain any audit
records in host storage. For conversation continuity, transfer canonical messages whose replay
provenance the host can verify. `Conversation` stores message history and can import bounded JSON
snapshots of that history. Its snapshots carry neither tool execution authority nor a serialized
runtime continuation.

Use `#[siumai::tool]` for native Rust functions, `#[state]` for injected dependencies, and
`revision` to version a binding's behavior. Bound runs with `StopWhen` and request typed answers
with `Output::object::<T>().repair_once()`. See the
[agent and state example](../../siumai/examples/agent_delegation_and_state.rs).

For browser approvals, a `RunStream` can emit `tool-approval-request`. Parse the browser's
`approval-responded` history with `extract_ui_approval_decisions`. Keep pending-run state and
approval IDs in the host, authenticate the actor, and bind decisions to the correct step and
frozen tool input before authorizing effects. Rust callers constructing `UiMessagePart::Tool`
can supply `approval: None` for ordinary tools. Update exhaustive `UiToolState` matches for
`ApprovalRequested` and `ApprovalResponded`, and `UiMessageChunk` matches for the approval chunks
and `Abort`. See the [server and MCP integration guide](../architecture/public-api.md#server-and-mcp-integrations).

## 6. Review HTTP routes, deadlines, and session features

- `SystemProxy` now defaults for provider HTTP and Streamable HTTP MCP. It permits the process
  proxy configuration. With the provider route, connections made directly after proxy matching
  still apply the configured endpoint's DNS and peer checks.
- Use `ProviderHttpTransportSettings::strict_direct()` on provider builders to require direct
  networking, or a `TrustedConnect` route to select one explicitly validated forward proxy.
  For MCP, select `HttpTransportRoute::Direct` through
  `McpClientConfig::with_http_transport_route(...)`.
- Consolidate provider HTTP limits, timeouts, retry policy, and attempt observation into
  `with_http_transport_settings(...)`. Use `CallOptions::with_timeout` for the enclosing call and
  `with_max_attempts` to cap a replay-safe provider operation. Use `with_tls_config` for custom TLS
  roots, identity, and pool settings within the managed transport.
- Direct users of `siumai-transport` enable `websocket` explicitly. The facade's OpenAI session
  features enable their required WebSocket support. Keep HTTP, resource download, and session
  settings at their owning boundaries.

See the [transport contract](../architecture/transport-contract.md) and
[compile-checked examples with minimal features](../README.md#examples).
