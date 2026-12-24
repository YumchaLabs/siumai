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
| `azure-openai` | `azure_openai` | `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` |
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
| Speech | `azure_openai::speech` | Buffered synthesis at `/openai/v1/audio/speech` with an explicit voice. |
| Transcription | `azure_openai::transcription` | Final-result multipart transcription at `/openai/v1/audio/transcriptions`. |

A legacy `/openai/deployments/{deployment}` base binds every handle to the path's deployment and
uses Chat Completions for Language. When the URL omits `api-version`, Siumai supplies `2024-10-21`.
That version supports Chat Completions, Embedding, Image, and Transcription in this preset. For
legacy Speech, specify a version that serves the operation, such as `2025-04-01-preview`.
[Azure v1 lifecycle](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle) ·
[Responses](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/responses) ·
[v1 media](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference-preview-latest) ·
[Legacy media](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference) ·
[Legacy speech](https://learn.microsoft.com/azure/ai-services/openai/text-to-speech-quickstart?tabs=command-line%2Capi-key)

## Mistral Chat, embeddings, and transcription

| Family | Facade selector | Wire operation and typed options |
|---|---|---|
| Language | `mistral` | `/v1/chat/completions`. `MistralOptions` exposes `safe_prompt`, parallel tool calls, structured output strictness, reasoning effort, and `prompt_mode`. Model hints (`siumai::providers::mistral::models`) include `mistral-5-flash`, `mistral-5-nano`, and `mistral-large-4` (checked 2026-12-21). [Chat API](https://docs.mistral.ai/api/endpoint/chat) · [Models](https://docs.mistral.ai/models/) |
| Embedding | `mistral::embedding` | `/v1/embeddings`. Set dimensions through `EmbeddingRequest::with_dimensions` and precision through `MistralEmbeddingOptions::output_dtype`. Binary and unsigned binary vectors require explicit dimensions and decode to one component per dimension. [Embeddings API](https://docs.mistral.ai/api/endpoint/embeddings) |
| Transcription | `mistral::transcription` | `/v1/audio/transcriptions`. The final-result adapter uses multipart audio and accepts `MistralTranscriptionOptions::segment_timestamps`. [Transcription API](https://docs.mistral.ai/api/endpoint/audio/transcriptions) |

## OpenRouter and Perplexity call options

Bind `OpenRouterOptions` to the OpenRouter Chat Completions handle with
`CallOptions::with_provider_options_for`. It carries typed provider preferences for order,
fallback, filters, and price ceilings, plus transforms, alternative models, route, reasoning, and
usage reporting. The provider builder supports attribution through `with_site_url` and
`with_app_name`. [Chat API](https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion) ·
[Provider routing](https://openrouter.ai/docs/features/provider-routing) ·
[Transforms](https://openrouter.ai/docs/guides/features/message-transforms) ·
[Usage accounting](https://openrouter.ai/blog/announcements/smarter-charts-inline-svgs-and-live-usage-accounting/)

The Perplexity preset calls `POST /v1/sonar` for buffered and streaming generation.
`PerplexityOptions` exposes search mode, domain, recency and date filters, search context,
location, and `disable_search`. The codec keeps `citations` and `search_results` in Perplexity
provider metadata and projects citation URLs into canonical citation parts in buffered and
completed streaming responses. [Sonar migration](https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview) ·
[Search filters](https://docs.perplexity.ai/docs/legacy/sonar/filters)

The preset implementations record this endpoint and option evidence on 2026-12-07.
[Together compatibility guide](https://docs.together.ai/docs/inference/openai-compatibility) ·
[Compatible preset profiles](support-policy.md#compatible-preset-profiles)

## Configure a compatible Chat Completions endpoint

The concise constructor accepts public HTTPS and loopback HTTP(S). It defaults to the ordinary
Chat Completions mode, unauthenticated requests, and a replay audience scoped to the configured
instance. It applies `EndpointConfig::public_or_loopback`.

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
expects bearer authentication. The same model supports `language::stream(&model, "Hello").await?`. Replace
`your-served-model` with a model the endpoint serves. Construction and model binding are
synchronous and network-free.

Generic OpenAI-compatible endpoints and all 13 presets use `ChatCompletionsDialect::openai_compatible()`
by default. Responses and SSE deltas use the first nonempty string in `reasoning_content` or
`reasoning`, in that order. Assistant history replays reasoning as `reasoning_content`.

To customize this behavior, use `with_chat_dialect` on the generic `OpenAiCompatibleProvider`
builder or on `OpenAiCompatibleProfile`. Individual preset builders do not expose this method.
Use `ChatCompletionsDialect::openai_compatible().without_reasoning_input_field()` to read
reasoning but omit it on replay, or `ChatCompletionsDialect::generic()` for strict handling.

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
- `SystemProxy` is the V2 route default. It uses a matching environment proxy or guarded direct
  connections. Use `ProviderHttpTransportSettings::strict_direct()` on the provider builder to
  bypass the proxy environment. Resource downloads have their own unauthenticated Direct policy.
  Explicit CONNECT accepts a restrictive HTTPS destination policy.
- For `SchemeNotAllowed` or `AddressNotAllowed`, check the scheme, hostname, DNS answers, and the
  selected policy. For model and route errors, check the served ID and whether the configured base
  already includes the service's compatible path. Azure legacy URLs also require a matching
  deployment.

See the [transport contract](../architecture/transport-contract.md) and
[migration guide](../migration/siumai-next.md#2-choose-a-selector-or-replace-the-typed-construction-stages).
The facade contract suite exercises buffered generation and SSE against an in-process endpoint,
including unauthenticated calls.
