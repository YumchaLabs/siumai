# Migration Guide (V2 Architecture Refactor)

This guide summarizes the breaking changes introduced in the V2 architecture refactor.

## 1. Consolidated Workspace Crates (26 -> 15)

The following 13 crates were consolidated into `siumai-providers-compat` (feature-gated) and
`siumai-provider-anthropic` (feature `vertex`):

- `siumai-openai-compatible` -> `siumai-providers-compat` (feature `openai-compatible`)
- `siumai-anthropic-compatible` -> `siumai-providers-compat` (feature `anthropic-compatible`)
- `siumai-provider-google-vertex` -> `siumai-provider-anthropic` (feature `vertex`, module `vertex`)
- `siumai-provider-{alibaba,cohere,deepgram,deepseek,elevenlabs,groq,minimax,moonshotai,volcengine,xai}`
  -> `siumai-providers-compat` (same feature names and submodules)

If you depend on the `siumai` facade crate, existing provider feature names (`deepseek`, `groq`,
`xai`, `alibaba`, `google-vertex-anthropic`, `openai-compatible`, etc.) continue to work, plus 8
new presets: `ollama`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`,
`perplexity`, and `cerebras`.

## 2. `Siumai::builder()` Streamlined (36 `*Stage` Root Exports Removed)

Per-provider typestate stage structs (`OpenAiCredentialStage`, `OpenAiProviderStage`, etc.) were
removed in favor of direct constructors and one generic `SiumaiProviderBuilder`:

```rust,ignore
// Before
let hub = Siumai::builder().openai().api_key("sk-...").build()?;

// After
let hub = Siumai::builder().openai("sk-...").build()?;
// Or from environment:
let hub = Siumai::builder().openai_from_env()?;
// Or zero-ceremony selector:
let res = siumai::generate_text(siumai::openai("gpt-5")).prompt("Hi").await?;
```

## 3. Durable Snapshot / CAS Engine Removed from `siumai-runtime`

The v8 durable `RunStore`, snapshot serialization, tool journal, and HMAC approval crypto modules
were removed from `siumai-runtime`. The runtime now focuses exclusively on ergonomic in-memory
execution (`generate_text`, `stream_text`, `generate_object`, `stream_object`, `Agent`, `Tool`,
`#[tool]`, `ToolLoop`, and `OutputDescriptor`).

## 4. Transport Proxy Default Changed to `SystemProxy`

`HttpTransportRoute::default()` is now `HttpTransportRoute::SystemProxy` (respects `HTTP_PROXY` /
`HTTPS_PROXY` / `NO_PROXY`). Multi-tenant servers that require strict direct connections with DNS
and peer SSRF enforcement should opt in explicitly via:

```rust,ignore
ProviderHttpTransportSettings::strict_direct()
```

WebSocket dependencies in `siumai-transport` are now gated behind the `websocket` feature.
