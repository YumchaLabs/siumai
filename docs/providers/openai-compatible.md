# OpenAI-compatible endpoints

Use a named preset for its endpoint defaults, authentication, and provider-specific behavior. Use
the `openai-compatible` feature to configure a caller-owned endpoint such as a LiteLLM or
llama.cpp server. The engine and all 13 presets live in `siumai-providers-compat` behind additive
features. [Provider support policy](support-policy.md)

## Presets and environment settings

Enable the facade feature and pass the selector to `generate_text` or `stream_text` with
`runtime`. For an explicit typed hub, use the corresponding `Siumai::builder()` preset method.
For example, `ollama("llama3.3")` reads the optional Ollama environment settings, and
`Siumai::builder().ollama().build()?` uses the unauthenticated local defaults.

| Facade feature | Language selector | Environment configuration |
|---|---|---|
| `ollama` | `ollama` | Optional `OLLAMA_BASE_URL` or `OLLAMA_HOST`, and `OLLAMA_API_KEY`. Default loopback port `11434`. |
| `lmstudio` | `lmstudio` | Optional `LMSTUDIO_BASE_URL` and `LMSTUDIO_API_KEY`. Default loopback port `1234`. |
| `vllm` | `vllm` | Optional `VLLM_BASE_URL` and `VLLM_API_KEY`. Default loopback port `8000`. |
| `openrouter` | `openrouter` | `OPENROUTER_API_KEY` |
| `azure-openai` | `azure_openai` | `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` (or explicit Entra ID token provider) |
| `mistral` | `mistral` | `MISTRAL_API_KEY` |
| `together` | `together` | `TOGETHER_API_KEY`. Default base `https://api.together.ai/v1`. |
| `fireworks` | `fireworks` | `FIREWORKS_API_KEY` |
| `perplexity` | `perplexity` | `PERPLEXITY_API_KEY` |
| `cerebras` | `cerebras` | `CEREBRAS_API_KEY` |
| `deepinfra` | `deepinfra` | `DEEPINFRA_API_KEY` |
| `siliconflow` | `siliconflow` | `SILICONFLOW_API_KEY` |
| `nvidia` | `nvidia` | `NVIDIA_API_KEY` |

The local presets default to their OpenAI-compatible `/v1` base. Use the model ID configured on
your server. [Ollama example](../../siumai/examples/ollama_local.rs)

## Azure OpenAI deployments

Pass the Azure deployment name as the model ID. A resource origin or `/openai` normalizes to
`/openai/v1`, which exposes five model families.

| Family | Facade selector | Resource v1 operation |
|---|---|---|
| Language | `azure_openai` | Chat Completions at `/openai/v1/chat/completions` by default. Select Responses at `/openai/v1/responses` with `AzureOpenAiProvider::language_model_with_mode(OpenAiCompatibleApiMode::Responses, deployment)`. |
| Embedding | `azure_openai::embedding` | Text embeddings at `/openai/v1/embeddings`. |
| Image | `azure_openai::image` | Buffered generation at `/openai/v1/images/generations`. |
| Speech | `azure_openai::speech` | Buffered synthesis at `/openai/v1/audio/speech` with an explicit voice and optional `SpeechRequest::instructions`. |
| Transcription | `azure_openai::transcription` | Final-result multipart transcription at `/openai/v1/audio/transcriptions`. |

`AzureOpenAiProviderBuilder` accepts API keys (`with_api_key`), static Microsoft Entra ID bearer
tokens (`with_bearer_token` or `AzureCredential::bearer_credential`), or a refreshable
`Arc<dyn AzureTokenProvider>` via `with_token_provider` (or `with_credential(AzureCredential::token_provider(...))`)
with automatic single-flight refresh on `401 Unauthorized`. `with_endpoint` accepts `AzureEndpoint`,
so callers can pass either a URL string or a pre-validated `EndpointConfig` for private/LAN/Tailscale
gateways.

A legacy `/openai/deployments/{deployment}` base binds every handle to the path's deployment and
uses Chat Completions for Language. When the URL omits `api-version`, Siumai supplies `2024-10-21`.
That version supports Chat Completions, Embedding, Image, and Transcription in this preset. Legacy
Speech is enabled whenever the deployment URL declares an `api-version` dated `2025-04-01` or later
(such as `2025-04-01-preview`).
[Azure v1 lifecycle](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle) ·
[Responses](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/responses) ·
[v1 media](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference-preview-latest) ·
[Legacy media](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference) ·
[Legacy speech](https://learn.microsoft.com/azure/ai-services/openai/text-to-speech-quickstart?tabs=command-line%2Capi-key)

## Mistral Chat, embeddings, and transcription

| Family | Facade selector | Wire operation and typed options |
|---|---|---|
| Language | `mistral` | `/v1/chat/completions` with `ContentThinkingMode::MistralContentBlocks` enabled by default for decoding and replaying Mistral `thinking` content blocks. `MistralOptions` exposes `safe_prompt`, parallel tool calls, structured output strictness, reasoning effort, and `prompt_mode`. Model hints (`siumai::providers::mistral::models`) include `mistral-5-flash`, `mistral-5-nano`, and `mistral-large-4` (checked 2026-12-21). [Chat API](https://docs.mistral.ai/api/endpoint/chat) · [Models](https://docs.mistral.ai/models/) |
| Embedding | `mistral::embedding` | `/v1/embeddings`. Set dimensions through `EmbeddingRequest::with_dimensions` and precision through `MistralEmbeddingOptions::output_dtype`. Binary and unsigned binary vectors require explicit dimensions and decode to one component per dimension. [Embeddings API](https://docs.mistral.ai/api/endpoint/embeddings) |
| Transcription | `mistral::transcription` | `/v1/audio/transcriptions`. The final-result adapter uses multipart audio and accepts `MistralTranscriptionOptions::segment_timestamps`. [Transcription API](https://docs.mistral.ai/api/endpoint/audio/transcriptions) |

## OpenRouter and Perplexity

Bind `OpenRouterOptions` to the OpenRouter Chat Completions handle with
`CallOptions::with_provider_options_for`. It carries typed provider preferences for order,
fallback, filters, and price ceilings, plus transforms, up to 16 fallback models, route, reasoning,
and usage reporting. By default, OpenRouter enables replayable `reasoning_details` on its Chat
Completions dialect. The provider builder supports attribution through `with_site_url` and
`with_app_name`, and rejects `CallOptions::with_tools_disabled(true)` on `:online` and `@preset/`
models that cannot suppress server-side tools. [Chat API](https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion) ·
[Provider routing](https://openrouter.ai/docs/features/provider-routing) ·
[Transforms](https://openrouter.ai/docs/guides/features/message-transforms) ·
[Usage accounting](https://openrouter.ai/blog/announcements/smarter-charts-inline-svgs-and-live-usage-accounting/)

Starting in Siumai `0.13.0`, `PerplexityProvider` defaults to `PerplexityApiMode::Agent`
(`POST /v1/agent`) and implements `EmbeddingModelProvider` (`POST /v1/embeddings`):

| Surface | Selector / handle | Wire operation and typed options |
|---|---|---|
| Agent API (default) | `perplexity(model_or_preset)` / `provider.agent(...)` | `POST /v1/agent`. Accepts an Agent preset (`fast`, `low`, `medium`, `high`, `xhigh`) or explicit model ID. `PerplexityAgentOptions` exposes `instructions`, native `tools`, fallback `models`, `max_steps`, `max_tool_calls`, `previous_response_id`, `store`, `language_preference`, `reasoning` (`PerplexityAgentReasoning`), and `skills`. Supports `CallOptions::with_tools_disabled(true)` (sets `max_tool_calls: 0` and omits tools/skills) and projects citation URLs into canonical citation parts in both buffered and streaming responses. [Agent API](https://docs.perplexity.ai/docs/agent-api/overview) |
| Legacy Sonar | `PerplexityProvider::builder().with_api_mode(PerplexityApiMode::Sonar)` / `provider.sonar(model)` | `POST /v1/sonar` compatibility mode. `PerplexityOptions` exposes search mode, domain, recency and date filters, search context, location, and `disable_search`. General tool suppression is unavailable on legacy Sonar. [Sonar migration](https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview) · [Search filters](https://docs.perplexity.ai/docs/legacy/sonar/filters) |
| Quantized Embeddings | `perplexity::embedding(model)` / `provider.embedding(model)` | `POST /v1/embeddings`. Accepts up to 512 inputs per call with optional `EmbeddingRequest::with_dimensions` and `PerplexityEmbeddingOptions::encoding_format` (`PerplexityEmbeddingEncodingFormat::Base64Int8` default or `Base64Binary`). |

[Together compatibility guide](https://docs.together.ai/docs/inference/openai-compatibility) ·
[Compatible preset profiles](support-policy.md#compatible-preset-profiles)

## Configure a compatible endpoint and dialect

The concise constructor accepts public HTTPS and loopback HTTP(S). It defaults to ordinary Chat
Completions mode, unauthenticated requests, and a replay audience scoped to the configured
instance (`EndpointConfig::public_or_loopback`). For LAN, Docker, Tailscale, or internal HTTPS
gateways, use `Siumai::builder().openai_compatible_endpoint(name, endpoint)` or
`OpenAiCompatibleProvider::custom_endpoint(name, endpoint)` with an explicit `EndpointConfig`.

```rust,no_run
use siumai::{Siumai, language};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let hub = Siumai::builder()
        .openai_compatible("local-inference", "http://localhost:8000/v1")?
        .build()?;
    let model = hub.language("your-served-model")?;
    let response = language::generate(&model, "Hello").await?;
    if let Some(text) = response.output_text() {
        println!("{text}");
    }
    Ok(())
}
```

Use `.configure(|builder| builder.with_api_key(key))` before `.build()` for a gateway that
expects bearer authentication. The same provider also supports `language::stream(&model, "Hello").await?`,
`OpenAiCompatibleProvider::embedding(model)` (`embedding_registration()`), and
`OpenAiCompatibleProvider::image(model)` (`image_registration()`). Replace `your-served-model`
with a model the endpoint serves. Construction and model binding are synchronous and network-free.

Generic OpenAI-compatible endpoints and presets start from `ChatCompletionsDialect::openai_compatible()`
by default (decoding the first nonempty string in `reasoning_content` or `reasoning` and replaying
assistant reasoning as `reasoning_content`), with provider-specific defaults where documented:

- **OpenRouter**: enables replayable `reasoning_details`.
- **Mistral**: enables `ContentThinkingMode::MistralContentBlocks`.
- **Cerebras**: sends `MaxOutputTokensField::MaxCompletionTokens` and replays reasoning in `reasoning`.
- **DeepInfra**: configures `ReasoningTokenAccounting::ExcludedFromCompletion`.

For streaming resilience across third-party gateways and relays,
`ChatCompletionsDialect::openai_compatible()` enables
`ChatCompletionsStreamIdentityPolicy::PreserveFirst` (preserving the first established `id` and
`model` while recording a deduplicated sanitized `Warning` instead of aborting the stream),
tolerates `service_tier` / `system_fingerprint` drift, empty keepalive frames, missing
single-choice `index`, empty tool-call continuation `type`, clean EOF after a `finish_reason`
(`ChatCompletionsStreamEndPolicy::DoneOrCleanEofAfterFinishReason`), and `[DONE]` fallback when
`finish_reason` was omitted (`with_allow_done_without_finish_reason(true)`). In contrast,
`ChatCompletionsDialect::generic()` keeps official OpenAI baseline strictness
(`ChatCompletionsStreamIdentityPolicy::Strict`, `DoneSentinel`, and mandatory `finish_reason`).

Both the generic `OpenAiCompatibleProviderBuilder` / `OpenAiCompatibleProfile` and **all 13 preset
builders** expose `.with_endpoint(...)` (accepting `EndpointConfig`, or `AzureEndpoint` on Azure)
and `.with_chat_dialect(ChatCompletionsDialect)` so callers can tune wire quirks without dropping
down to a raw generic profile. For example, use
`ChatCompletionsDialect::openai_compatible().without_reasoning_input_field()` to decode reasoning
without replaying it, or `ChatCompletionsDialect::generic()` for strict OpenAI baseline handling.

## Choose an explicit profile

Use `OpenAiCompatibleProfile::custom` for a trusted developer-configured HTTP(S) address, including
LAN origins, or to choose a specific API mode and replay domain. The following example selects
Responses for a host-managed gateway that implements it.

```rust,no_run
use siumai::providers::openai_compatible::{
    OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProfile,
    OpenAiCompatibleProvider,
};
use siumai::{ProviderId, ReplayDomainId, Siumai};

let profile = OpenAiCompatibleProfile::custom(
    ProviderId::new("inference-gateway")?,
    "https://gateway.example/v1",
    ReplayDomainId::new("inference-gateway")?,
    OpenAiCompatibleApiMode::Responses,
)?;
let key = std::env::var("GATEWAY_API_KEY")?;
let provider = OpenAiCompatibleProvider::builder(profile, OpenAiCompatibleCredential::api_key(key))
    .build()?;
let client = Siumai::from_provider(provider).language("your-served-model")?;
# let _ = client;
# Ok::<(), Box<dyn std::error::Error>>(())
```

The explicit `custom` constructor assigns a generic profile on `custom-endpoint`. Use a non-secret
replay domain unique to the account, deployment, and history boundary. Responses uses the OpenAI
wire baseline unless a caller selects another dialect. The selected model ID is independent of
API mode.

## Trust and transport

- Use developer-controlled or independently validated URLs with `custom`, which permits any
  address class at the configured origin. Credentials are bound to that origin and API paths
  remain relative. HTTP carries credentials and content in cleartext. Use HTTPS for remote
  gateways where possible.
- For a narrower explicit policy, use `OpenAiCompatibleProfile::public_custom`,
  `local_explicit`, or `custom_endpoint` with a specific `EndpointConfig` grant. Connect-time
  checks enforce that grant. Choose the policy before supplying credentials.
- `SystemProxy` is the default route. It uses a matching environment proxy or guarded direct
  connections. Use `ProviderHttpTransportSettings::strict_direct()` on the provider builder to
  bypass the proxy environment. Resource downloads have their own unauthenticated Direct policy.
  Explicit CONNECT accepts a restrictive HTTPS destination policy.
- For `SchemeNotAllowed` or `AddressNotAllowed`, check the scheme, hostname, DNS answers, and the
  selected policy. For model and route errors, check the served ID and whether the configured base
  already includes the service's compatible path. Azure legacy URLs also require a matching
  deployment.

See the [transport contract](../architecture/transport-contract.md) and the
[v0.13 migration guide](../migration/v0.13.md). The facade contract suite exercises buffered
generation and SSE against an in-process endpoint, including unauthenticated calls.
