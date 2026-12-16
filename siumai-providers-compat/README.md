# Siumai Compatible Providers

Enable the provider features you use. The crate has no default features. `all-compat` enables
both engines, all presets, and all bundled vendor integrations.

```toml
[dependencies]
siumai-providers-compat = { version = "0.12.0", features = ["ollama", "openrouter"] }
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

Cloud presets use `from_env()` or `with_api_key(...)`. Use the OpenRouter builder to attach
an application URL and name before building. Azure OpenAI also needs `AZURE_OPENAI_ENDPOINT`
or an endpoint supplied to its builder. Its v1 endpoint uses the deployment name as the model ID for inference calls; its
`RemoteModelCatalog` (`GET /openai/v1/models`) returns the resource's model inventory and does not
map base model IDs to caller-configured deployment names. A legacy Azure deployment URL fixes that name for Chat Completions and embeddings, including
models resolved through the provider's Registry registration. Pass the decoded deployment name as
its model ID. Requests preserve the encoded deployment segment from the endpoint. The legacy URL
defaults to `api-version=2024-10-21` and honors an explicit `api-version` query parameter. Use
`AzureOpenAiProvider::embedding_model` for text embeddings. Each embedding request accepts up to
2,048 inputs. The preset shares endpoint settings and authentication across both model families.
[Azure OpenAI API reference](https://learn.microsoft.com/en-us/azure/foundry/openai/reference)
[Azure OpenAI embedding limits](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/embeddings)

All preset builders accept `with_http_transport_settings` before `build()`, including builders
loaded with `from_env()`. Use `ProviderHttpTransportSettings::strict_direct()` for direct routing
or set an explicit trusted CONNECT route for a public HTTPS endpoint.

Mistral, Together, Fireworks, Cerebras, DeepInfra, SiliconFlow, NVIDIA, Ollama, LM Studio, and vLLM
report tool suppression support at their exact default base URL. A different URL supplied by a
builder or environment variable disables that capability.

| Feature | Environment key | Chat endpoint or base URL | Official source |
| --- | --- | --- | --- |
| `ollama` | `OLLAMA_API_KEY` (optional) | `http://127.0.0.1:11434/v1` | [Ollama OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility) |
| `openrouter` | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` | [OpenRouter API and attribution headers](https://openrouter.ai/docs/api_reference/overview) |
| `azure-openai` | `AZURE_OPENAI_API_KEY` | `<endpoint>/openai/v1` or `/openai/deployments/<deployment>` | [Azure OpenAI v1](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle), [deployment routes](https://learn.microsoft.com/en-us/azure/ai-foundry/agents/how-to/ai-gateway) |
| `mistral` | `MISTRAL_API_KEY` | `https://api.mistral.ai/v1` | [Mistral Chat API](https://docs.mistral.ai/api/endpoint/chat) |
| `together` | `TOGETHER_API_KEY` | `https://api.together.ai/v1` | [Together serverless inference](https://www.together.ai/serverless-inference), [Chat API](https://docs.together.ai/reference/chat-completions) |
| `fireworks` | `FIREWORKS_API_KEY` | `https://api.fireworks.ai/inference/v1` | [Fireworks Chat API](https://docs.fireworks.ai/api-reference/post-chatcompletions) |
| `perplexity` | `PERPLEXITY_API_KEY` | `https://api.perplexity.ai/v1/sonar` | [Perplexity Sonar migration and compatibility](https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview) |
| `cerebras` | `CEREBRAS_API_KEY` | `https://api.cerebras.ai/v1` | [Cerebras Chat API](https://inference-docs.cerebras.ai/api-reference/chat-completions) |
| `deepinfra` | `DEEPINFRA_API_KEY` | `https://api.deepinfra.com/v1/openai` | [DeepInfra Chat Completions](https://docs.deepinfra.com/chat/overview) |
| `siliconflow` | `SILICONFLOW_API_KEY` | `https://api.siliconflow.cn/v1` | [SiliconFlow Chat Completions](https://docs.siliconflow.cn/docs/api/chat-completions-post) |
| `nvidia` | `NVIDIA_API_KEY` | `https://integrate.api.nvidia.com/v1` | [NVIDIA NIM LLM APIs](https://docs.api.nvidia.com/nim/reference/llm-apis) |
| `lmstudio` | `LMSTUDIO_API_KEY` (optional) | `http://127.0.0.1:1234/v1` | [LM Studio compatibility](https://lmstudio.ai/docs/developer/openai-compat), [authentication](https://lmstudio.ai/docs/developer/core/authentication) |
| `vllm` | `VLLM_API_KEY` (optional) | `http://127.0.0.1:8000/v1` | [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) |

Endpoint and authentication evidence was checked on 2026-12-06. These presets expose the
experimental compatible language-model profile with open model IDs and the shared Chat
Completions request and response handling. Perplexity ended Sonar support on 2026-09-27 and
continues to document synchronous and streaming compatibility through `/v1/sonar` during its
Agent API migration.

OpenRouter drops request-level plugins and web search options when `CallOptions::with_tools_disabled`
is enabled. An `:online` model rejects that option before sending a request. OpenRouter also supports
separate account-level plugin settings. The Perplexity Sonar preset reports that tool suppression is
unavailable. [OpenRouter plugin behavior](https://openrouter.ai/docs/guides/features/plugins/overview)

## Custom endpoints

```rust
use siumai_providers_compat::OpenAiCompatibleProvider;

let provider = OpenAiCompatibleProvider::custom("local-server", "http://localhost:8000/v1")?
    .without_auth()
    .build()?;
let model = provider.language("your-served-model")?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

The custom constructor grants loopback access to `127.0.0.1`, `localhost`, and `[::1]`.
Other endpoints require public HTTPS. Use `.with_api_key(...)` for bearer authentication.
Each construction creates a distinct non-secret replay domain. Generic profiles report that tool
suppression is unavailable and reject `CallOptions::with_tools_disabled(true)`. For replay across
independently configured instances, configure an explicit [`OpenAiCompatibleProfile`](https://docs.rs/siumai-providers-compat/latest/siumai_providers_compat/struct.OpenAiCompatibleProfile.html)
with the intended replay domain. This crate re-exports both engines from `siumai-compat-core`.
The OpenAI-compatible engine exposes `extension::v1` and `extension::v2`. The
Anthropic-compatible engine exposes `anthropic_compatible`.

## Bundled vendor APIs

Enable `alibaba`, `deepseek`, `groq`, `minimax`, `moonshotai`, `volcengine`, or `xai` for its
provider module. Each module carries its typed options,
model advisories, and native resources. `from_env()` loads the module's provider API key and
constructs a provider. Alibaba also requires `DASHSCOPE_BASE_URL` with the full
OpenAI-compatible base URL for the selected Model Studio workspace or regional endpoint. The
shared DashScope `/compatible-mode/v1` URLs also configure the native embedding base at `/api/v1`
on the same origin. Set `DASHSCOPE_NATIVE_BASE_URL` to supply a separate full HTTPS base URL for
embeddings. Its builder exposes other Model Studio API modes and native resources.
[DashScope base URLs](https://www.alibabacloud.com/help/en/model-studio/base-url)

Use `siumai-provider-cohere` for native Cohere APIs. Enable `deepgram` or `elevenlabs` on
`siumai-provider-audio` for the respective native audio provider, or enable `all-audio` for both.
