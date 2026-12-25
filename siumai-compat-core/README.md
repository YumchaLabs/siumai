# `siumai-compat-core`

Reusable provider execution engines and shared HTTP, SSE, authentication, media, polling, and
support-profile infrastructure for the Siumai workspace.

Application code should generally use the [`siumai`](https://crates.io/crates/siumai) facade or
[`siumai-providers-compat`](https://crates.io/crates/siumai-providers-compat) (which re-exports
both engines alongside 13 presets and 7 focused vendor integrations). Depend on `siumai-compat-core`
directly when authoring a custom provider crate or embedding a minimal compatible runtime without
preset modules.

## Cargo features

The default feature set is empty and provides the shared foundation modules (`auth`, `configured`,
`env`, `http`, `media`, `polling`, and `sse`).

| Feature | Capabilities |
| --- | --- |
| `openai-compatible` | `OpenAiCompatibleProvider`, `OpenAiCompatibleProfile`, `OpenAiCompatibleApiMode` (Chat Completions & Responses), embedding and image handles, `ChatCompletionsDialect` customization, `RemoteModelCatalog` (`GET /models`), and provider-author composition seams (`extension::v1`, `extension::v2`). |
| `anthropic-compatible` | `AnthropicCompatibleProvider`, `AnthropicCompatibleProfile`, `MessagesCallOptions`, `MessagesDecodeMode`, request projection/policy hooks, and `RemoteModelCatalog` (`GET /models`). |
| `support` | Dated evidence helpers (`support::{scope, protocol_evidence, verified_profile, model_profile, active_models, verification_date}`) for building verified `ProviderProfile` manifests. |

## Quickstart (OpenAI-compatible engine)

```toml
[dependencies]
siumai-compat-core = { version = "0.13.0", features = ["openai-compatible"] }
siumai-core = "0.13.0"
siumai-transport = "0.13.0"
```

```rust,no_run
use siumai_compat_core::openai_compatible::{
    ChatCompletionsDialect, OpenAiCompatibleProvider,
};
use siumai_core::{CallOptions, LanguageModel, LanguageRequest, Message};
use siumai_transport::EndpointConfig;

async fn ask() -> Result<Option<String>, Box<dyn std::error::Error>> {
    let endpoint = EndpointConfig::local_explicit("http://127.0.0.1:8000/v1")?;
    let provider = OpenAiCompatibleProvider::custom_endpoint("local-gateway", endpoint)?
        .with_chat_dialect(ChatCompletionsDialect::openai_compatible())
        .build()?;

    let model = provider.language("your-served-model")?;
    let request = LanguageRequest::new(vec![Message::user("Summarize Siumai's layering.")]);
    let response = model.generate(request, CallOptions::default()).await?;
    Ok(response.output_text())
}
```

`OpenAiCompatibleProvider::custom` applies `EndpointConfig::public_or_loopback` and creates a
distinct instance replay domain. Use `OpenAiCompatibleProvider::custom_endpoint` for explicit
private/LAN/Tailscale `EndpointConfig` grants, or construct an `OpenAiCompatibleProfile` directly
for cross-instance replay domains and Responses mode. The same configured provider also exposes
`provider.embedding(model)` and `provider.image(model)`.

## Provider-author primitives

- `auth`: `HeaderAuth` and `valid_compatible_secret` for static credential headers without leaking
  secrets in diagnostics.
- `env`: `read`, `read_nonblank`, and `nonblank` for secret-safe environment lookups.
- `http` & `sse`: `CapturedResponse`, bounded JSON decoding, status diagnostics, and `SseFrames`
  streaming lifecycles.
- `media` & `polling`: `MediaRuntime`, multipart helpers, and bounded `poll_until_ready` loops for
  asynchronous generation jobs.
- `openai_compatible::extension::{v1, v2}`: semver-governed codec and stateless HTTP/SSE execution
  seams used by branded provider crates without exposing transport or credential overrides.
