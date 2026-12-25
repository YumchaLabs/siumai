# Siumai Compatible Providers

Enable the provider features you use. The crate has no default features. `all-compat` enables
both engines, all 13 presets, and all 7 bundled vendor integrations.

```toml
[dependencies]
siumai-providers-compat = { version = "0.13.0", features = ["ollama", "openrouter"] }
```

## Remote model catalogs

With the matching `siumai-core` dependency, use `RemoteModelCatalog::list_models_page`,
`probe_catalog_connection`, or `list_all_models` to explicitly request `GET models` relative
to the configured base URL. Construction and model lookup remain local. A probe tests the
catalog route only. A gateway may serve inference while rejecting catalog requests.

```rust,no_run
use siumai_core::{CallOptions, ModelListLimits, list_all_models, probe_catalog_connection};
use siumai_providers_compat::OllamaProvider;

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let provider = OllamaProvider::local()?;
let probe = probe_catalog_connection(&provider, CallOptions::default()).await?;
let models = list_all_models(&provider, CallOptions::default(), ModelListLimits::default()).await?;
# Ok(())
# }
```

Presets and vendor providers use their OpenAI-compatible endpoint. Leave `page_size` unset
for full collection. These endpoints apply limits locally and report truncation without a
cursor. Azure requires a resource v1 endpoint, and Alibaba requires a configured OpenAI-compatible
language endpoint. Other configurations of these two providers return `Unsupported` locally.
The standalone Anthropic-compatible engine forwards `limit` and `after_id` to the server.
Both engines limit a decoded page to 4,096 models and 8 MiB, subject to tighter transport limits.

The listing contracts were checked on 2026-12-16 against the
[OpenAI](https://developers.openai.com/api/reference/resources/models/methods/list),
[Anthropic](https://platform.claude.com/docs/en/api/models/list),
[Azure OpenAI v1](https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/models),
and [DeepSeek](https://api-docs.deepseek.com/api/list-models/) references. Bare arrays and omitted
Anthropic pagination flags are compatibility extensions covered by offline fixtures.

## Presets

`OllamaProvider::local()` uses the local Ollama endpoint without authentication. Set
`OLLAMA_BASE_URL` to the full compatible base URL or `OLLAMA_HOST` to a server address for
`OllamaProvider::from_env()`. `OLLAMA_BASE_URL` takes precedence. The provider appends `/v1`
to `OLLAMA_HOST` when needed. An address such as `localhost` defaults to port 11434, and
`localhost:80` uses port 80. `OLLAMA_API_KEY` is optional.

`LmStudioProvider::local()` and `VllmProvider::local()` also use unauthenticated loopback
defaults. Their `from_env()` constructors read optional full compatible base URLs from
`LMSTUDIO_BASE_URL` and `VLLM_BASE_URL` respectively, and optional bearer keys as shown below.

```rust
use siumai_providers_compat::OllamaProvider;

let provider = OllamaProvider::local()?;
let model = provider.language_model("your-served-model")?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Cloud presets use `from_env()` or `with_api_key(...)`. All 13 preset builders expose:

- `with_endpoint(...)` (accepting `EndpointConfig`, or `AzureEndpoint` on Azure) for LAN, Docker,
  Tailscale, or internal HTTPS gateways;
- `with_chat_dialect(ChatCompletionsDialect)` to customize wire compatibility (such as reasoning
  fields, token accounting, or strict OpenAI baseline handling);
- `with_http_transport_settings(ProviderHttpTransportSettings)` before `build()`, including on
  builders created with `from_env()`.

### Notable preset behaviors

- **Azure OpenAI**: requires `AZURE_OPENAI_ENDPOINT` (or `with_endpoint(AzureEndpoint)` accepting
  a URL string or an `EndpointConfig`) and either `with_api_key(...)`, a static Microsoft Entra ID
  bearer token (`with_bearer_token(...)` / `AzureCredential::bearer_credential`), or a refreshable
  `Arc<dyn AzureTokenProvider>` (`with_token_provider(...)`) with automatic single-flight `401`
  refresh. Resource v1 (`/openai/v1`) exposes Chat Completions, Responses
  (`language_model_with_mode`), Embedding (`embedding_model`, up to 2,048 inputs), Image
  (`image_model`), Speech (`speech_model`, with `SpeechRequest::instructions`), Transcription
  (`transcription_model`), and `RemoteModelCatalog` (`GET /openai/v1/models`, which lists base
  resource models rather than deployment names). A legacy `/openai/deployments/{deployment}` base
  fixes that deployment, defaults to `api-version=2024-10-21`, and enables Speech when `api-version`
  is `2025-04-01` or later.
- **Perplexity**: defaults to `PerplexityApiMode::Agent` (`POST /v1/agent`, supporting
  `PerplexityAgentOptions`, built-in Agent presets `fast`/`low`/`medium`/`high`/`xhigh`, buffered
  and streaming citations, and `CallOptions::with_tools_disabled(true)`). Callers needing legacy
  Sonar compatibility can select `PerplexityProvider::builder().with_api_mode(PerplexityApiMode::Sonar)`
  or `provider.sonar(model)` (`POST /v1/sonar`, where general tool suppression is unavailable; use
  `PerplexityOptions::disable_search`). `PerplexityProvider::embedding` (`POST /v1/embeddings`)
  supports quantized embeddings (`Base64Int8` default or `Base64Binary`, up to 512 inputs).
- **OpenRouter**: configures replayable `reasoning_details` by default, attribution headers via
  `with_site_url` / `with_app_name`, typed provider routing, transforms, and up to 16 fallback
  models (`OpenRouterOptions`). `CallOptions::with_tools_disabled(true)` drops request-level
  plugins and web search options, and rejects `:online` and `@preset/` models locally.
- **Mistral**: enables `ContentThinkingMode::MistralContentBlocks` by default for `thinking`
  blocks, alongside typed chat (`MistralOptions`), embeddings (`MistralEmbeddingModel`), and
  final-result transcription (`MistralTranscriptionModel`).
- **Cerebras & DeepInfra**: Cerebras defaults to `MaxOutputTokensField::MaxCompletionTokens` and
  `reasoning` replay input; DeepInfra defaults to `ReasoningTokenAccounting::ExcludedFromCompletion`.

| Feature | Environment key | Default base URL | Official source |
| --- | --- | --- | --- |
| `ollama` | `OLLAMA_API_KEY` (optional) | `http://127.0.0.1:11434/v1` | [Ollama OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility) |
| `openrouter` | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` | [OpenRouter API and attribution headers](https://openrouter.ai/docs/api_reference/overview) |
| `azure-openai` | `AZURE_OPENAI_API_KEY` (or Entra ID) | `<endpoint>/openai/v1` or `/openai/deployments/<deployment>` | [Azure OpenAI v1](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle), [deployment routes](https://learn.microsoft.com/en-us/azure/ai-foundry/agents/how-to/ai-gateway) |
| `mistral` | `MISTRAL_API_KEY` | `https://api.mistral.ai/v1` | [Mistral Chat API](https://docs.mistral.ai/api/endpoint/chat) |
| `together` | `TOGETHER_API_KEY` | `https://api.together.ai/v1` | [Together serverless inference](https://www.together.ai/serverless-inference), [Chat API](https://docs.together.ai/reference/chat-completions) |
| `fireworks` | `FIREWORKS_API_KEY` | `https://api.fireworks.ai/inference/v1` | [Fireworks Chat API](https://docs.fireworks.ai/api-reference/post-chatcompletions) |
| `perplexity` | `PERPLEXITY_API_KEY` | `https://api.perplexity.ai` (`/v1/agent` default, `/v1/sonar`, `/v1/embeddings`) | [Perplexity Agent API](https://docs.perplexity.ai/docs/agent-api/overview), [Sonar migration](https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview) |
| `cerebras` | `CEREBRAS_API_KEY` | `https://api.cerebras.ai/v1` | [Cerebras Chat API](https://inference-docs.cerebras.ai/api-reference/chat-completions) |
| `deepinfra` | `DEEPINFRA_API_KEY` | `https://api.deepinfra.com/v1/openai` | [DeepInfra Chat Completions](https://docs.deepinfra.com/chat/overview) |
| `siliconflow` | `SILICONFLOW_API_KEY` | `https://api.siliconflow.cn/v1` | [SiliconFlow Chat Completions](https://docs.siliconflow.cn/docs/api/chat-completions-post) |
| `nvidia` | `NVIDIA_API_KEY` | `https://integrate.api.nvidia.com/v1` | [NVIDIA NIM LLM APIs](https://docs.api.nvidia.com/nim/reference/llm-apis) |
| `lmstudio` | `LMSTUDIO_API_KEY` (optional) | `http://127.0.0.1:1234/v1` | [LM Studio compatibility](https://lmstudio.ai/docs/developer/openai-compat), [authentication](https://lmstudio.ai/docs/developer/core/authentication) |
| `vllm` | `VLLM_API_KEY` (optional) | `http://127.0.0.1:8000/v1` | [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) |

## Custom endpoints

```rust
use siumai_providers_compat::OpenAiCompatibleProvider;

let provider = OpenAiCompatibleProvider::custom("local-server", "http://localhost:8000/v1")?
    .without_auth()
    .build()?;
let model = provider.language("your-served-model")?;
let embedding = provider.embedding("your-embedding-model")?;
let image = provider.image("your-image-model")?;
# let _ = (model, embedding, image);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`OpenAiCompatibleProvider::custom` grants loopback access to `127.0.0.1`, `localhost`, and `[::1]`,
and requires public HTTPS for other hosts. Use `OpenAiCompatibleProvider::custom_endpoint` to supply
an explicit `EndpointConfig` (such as LAN, Docker, or Tailscale endpoints). Use `.with_api_key(...)`
for bearer authentication and `.with_chat_dialect(...)` to tune Chat Completions dialect behavior.
Each construction creates a distinct non-secret replay domain. For replay across independently
configured instances or to choose Responses mode explicitly, configure an
[`OpenAiCompatibleProfile`](https://docs.rs/siumai-providers-compat/latest/siumai_providers_compat/struct.OpenAiCompatibleProfile.html).

This crate re-exports both engines from `siumai-compat-core`: `openai_compatible` (with
`extension::v1` and `extension::v2`) and `anthropic_compatible` (defaulting to lenient
`MessagesDecodeMode` on generic profiles).

## Bundled vendor APIs

Enable `alibaba`, `deepseek`, `groq`, `minimax`, `moonshotai`, `volcengine`, or `xai` for its
provider module. Each module carries its typed options, safe raw body overlays, model advisories,
and native resources:

- **Alibaba**: `from_env()` loads `DASHSCOPE_API_KEY` (with `ALIBABA_API_KEY` fallback defaulting
  to the international Singapore base) and optional `DASHSCOPE_BASE_URL` / `DASHSCOPE_NATIVE_BASE_URL`.
  Chat options include `preserve_thinking`, alongside Responses, Messages, native embeddings, and
  Wan/HappyWan video jobs. [DashScope base URLs](https://www.alibabacloud.com/help/en/model-studio/base-url)
- **Volcengine**: supports `VolcengineRegion::BytePlusSoutheast` alongside China Beijing ARK for
  Chat Completions, Responses, Image, and Seedance video tasks.
- **MiniMax**: supports Messages, Chat Completions (with incremental `reasoning_details` streaming),
  bounded Responses, H3 image/video, music, speech, files, and voice lifecycle.
- **Moonshot AI**: supports Kimi Chat Completions with reasoning effort mapping, MFJS schema
  normalization, Partial Mode, and Files lifecycle.
- **DeepSeek, Groq, and xAI**: cover their verified Chat Completions, Responses, Messages
  (DeepSeek), audio (Groq/xAI), image/video (xAI), and Files slices.

Use `siumai-provider-cohere` for native Cohere v2 APIs. Enable `deepgram`, `deepgram-streaming`,
`elevenlabs`, `elevenlabs-streaming`, or `all-audio` on `siumai-provider-audio` for native buffered
and WebSocket streaming audio providers.
