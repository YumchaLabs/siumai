//! Process-shared lazy model selectors (`openai("gpt-6.2-sol")`, `anthropic(...)`, `ollama(...)`, etc.).
//!
//! Each selector initializes its provider from the process environment on first resolution and
//! caches it in a retryable slot. Selectors reuse the provider's configured transports and their
//! connection pools and admission semaphores. Standard Vertex Gemini reads `GOOGLE_VERTEX_ACCESS_TOKEN`
//! when authenticating each request. Missing initial credentials return a typed configuration error
//! without poisoning the cache.

use std::fmt;
use std::sync::{Arc, Mutex};

use siumai_core::middleware::{LanguageModelMiddleware, wrap_shared_language_model};
use siumai_core::{Error, LanguageModel, LanguageModelProvider, ModelId, ModelLookupError};

#[allow(dead_code)]
struct RetryableSlot<P> {
    inner: Mutex<Option<Arc<P>>>,
}

#[allow(dead_code)]
impl<P> RetryableSlot<P> {
    const fn new() -> Self {
        Self {
            inner: Mutex::new(None),
        }
    }

    fn get_or_init<E>(&self, init: impl FnOnce() -> Result<P, E>) -> Result<Arc<P>, Error>
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let provider = init().map_err(|err| {
            Error::configuration("failed to initialize provider from environment").with_source(err)
        })?;
        let shared = Arc::new(provider);
        *guard = Some(Arc::clone(&shared));
        Ok(shared)
    }
}

type SelectorResolver = Box<dyn FnOnce(ModelId) -> Result<Arc<dyn LanguageModel>, Error> + Send>;

/// Owned lazy model handle returned by ergonomic selectors such as `openai("gpt-6.2-sol")`.
///
/// Implements [`siumai_runtime::ModelSource`] when the `runtime` feature is enabled so it can
/// be passed directly to `generate_text(...)`, `stream_text(...)`, `generate_object(...)`,
/// `stream_object(...)`, and `Agent::builder(...)`.
pub struct ModelSelector {
    provider_name: &'static str,
    model_id: String,
    resolver: SelectorResolver,
    middlewares: Vec<Arc<dyn LanguageModelMiddleware>>,
}

impl fmt::Debug for ModelSelector {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelSelector")
            .field("provider", &self.provider_name)
            .field("model", &self.model_id)
            .field("middlewares", &self.middlewares.len())
            .finish()
    }
}

impl ModelSelector {
    #[allow(dead_code)]
    fn new<F>(provider_name: &'static str, model_id: String, resolver: F) -> Self
    where
        F: FnOnce(ModelId) -> Result<Arc<dyn LanguageModel>, Error> + Send + 'static,
    {
        Self {
            provider_name,
            model_id,
            resolver: Box::new(resolver),
            middlewares: Vec::new(),
        }
    }

    /// Attach a [`LanguageModelMiddleware`] layer applied in registration order (outer-to-inner).
    pub fn with_middleware<M>(mut self, middleware: M) -> Self
    where
        M: LanguageModelMiddleware + 'static,
    {
        self.middlewares.push(Arc::new(middleware));
        self
    }

    /// Attach an already-shared middleware layer.
    pub fn with_shared_middleware(mut self, middleware: Arc<dyn LanguageModelMiddleware>) -> Self {
        self.middlewares.push(middleware);
        self
    }

    /// Resolve the cached provider, bind the requested model ID, and apply any attached middleware.
    pub fn resolve(self) -> Result<Arc<dyn LanguageModel>, Error> {
        let model_id = ModelId::new(self.model_id).map_err(|err| {
            Error::invalid_input("invalid model identifier for selector").with_source(err)
        })?;
        let model = (self.resolver)(model_id)?;
        if self.middlewares.is_empty() {
            Ok(model)
        } else {
            Ok(Arc::new(
                wrap_shared_language_model(model).layers(self.middlewares),
            ))
        }
    }
}

#[cfg(feature = "runtime")]
impl siumai_runtime::ModelSource for ModelSelector {
    fn resolve_model(self) -> Result<Arc<dyn LanguageModel>, Error> {
        self.resolve()
    }
}

#[allow(dead_code)]
fn map_model_lookup_error(construction_message: &'static str, err: ModelLookupError) -> Error {
    match err {
        ModelLookupError::Construction { source } => {
            Error::new(source.kind(), construction_message).with_source(source)
        }
        ModelLookupError::InvalidModelReference { source } => {
            Error::new(source.kind(), "invalid model reference for selector").with_source(source)
        }
        other @ ModelLookupError::UnsupportedFamily { .. } => {
            Error::unsupported("provider does not expose the requested model family")
                .with_source(other)
        }
        other @ ModelLookupError::InvalidModelId(_) => {
            Error::invalid_input("invalid model identifier for selector").with_source(other)
        }
        other @ ModelLookupError::IdentityMismatch { .. } => {
            Error::configuration("provider returned an inconsistent model descriptor")
                .with_source(other)
        }
        other => Error::invalid_input(construction_message).with_source(other),
    }
}

#[allow(dead_code)]
fn resolve_from_slot<P, E>(
    slot: &'static RetryableSlot<P>,
    init: fn() -> Result<P, E>,
    model_id: ModelId,
) -> Result<Arc<dyn LanguageModel>, Error>
where
    P: LanguageModelProvider + Send + Sync + 'static,
    P::Model: LanguageModel + 'static,
    E: std::error::Error + Send + Sync + 'static,
{
    let provider = slot.get_or_init(init)?;
    let model = provider.language_model(model_id).map_err(|err| {
        map_model_lookup_error("provider could not construct requested language model", err)
    })?;
    Ok(Arc::new(model))
}

macro_rules! define_env_selector {
    ($(#[$meta:meta])* $feature:literal, $fn_name:ident, $provider_label:literal, $slot_name:ident, $provider_ty:path) => {
        #[cfg(feature = $feature)]
        static $slot_name: RetryableSlot<$provider_ty> = RetryableSlot::new();

        #[cfg(feature = $feature)]
        $(#[$meta])*
        pub fn $fn_name(model: impl Into<String>) -> ModelSelector {
            ModelSelector::new($provider_label, model.into(), |model_id| {
                resolve_from_slot(&$slot_name, <$provider_ty>::from_env, model_id)
            })
        }
    };
}

define_env_selector!(
    /// Select an OpenAI language model using a process-shared `OpenAiProvider::from_env()`.
    "openai",
    openai,
    "openai",
    OPENAI_SLOT,
    siumai_provider_openai::OpenAiProvider
);

define_env_selector!(
    /// Select an Anthropic Claude language model using a process-shared `AnthropicProvider::from_env()`.
    "anthropic",
    anthropic,
    "anthropic",
    ANTHROPIC_SLOT,
    siumai_provider_anthropic::AnthropicProvider
);

define_env_selector!(
    /// Select a Google Gemini language model using a process-shared `GeminiProvider::from_env()`.
    "google",
    google,
    "google",
    GOOGLE_SLOT,
    siumai_provider_gemini::GeminiProvider
);

/// Alias for [`google`] selecting a Google Gemini language model from the environment.
#[cfg(feature = "google")]
pub fn gemini(model: impl Into<String>) -> ModelSelector {
    google(model)
}

define_env_selector!(
    /// Select a Google Vertex AI Gemini language model using Vertex environment variables.
    /// Standard mode reads the current `GOOGLE_VERTEX_ACCESS_TOKEN` for each request.
    "google-vertex-gemini",
    vertex_gemini,
    "google-vertex-gemini",
    VERTEX_GEMINI_SLOT,
    siumai_provider_gemini::vertex::VertexGeminiProvider
);

define_env_selector!(
    /// Select an Amazon Bedrock Converse language model using AWS environment variables
    /// (`AWS_REGION`/`AWS_DEFAULT_REGION` plus `AWS_BEARER_TOKEN_BEDROCK` or AWS SigV4 keys).
    ///
    /// On first resolution that initializes the shared provider, the environment slot captures a
    /// static snapshot of `AWS_*` credentials. For long-lived services with rotating temporary
    /// STS credentials, configure a dynamic [`BedrockCredentialSource`](crate::providers::aws_bedrock::BedrockCredentialSource)
    /// through [`Siumai::builder().aws_bedrock()`](crate::SiumaiBuilder::aws_bedrock).
    "aws-bedrock",
    bedrock,
    "aws-bedrock",
    AWS_BEDROCK_SLOT,
    siumai_provider_bedrock::BedrockProvider
);

define_env_selector!(
    /// Select a local or configured Ollama language model (`OLLAMA_BASE_URL`/`OLLAMA_HOST`, defaults to `http://127.0.0.1:11434/v1`).
    "ollama",
    ollama,
    "ollama",
    OLLAMA_SLOT,
    siumai_providers_compat::OllamaProvider
);

define_env_selector!(
    /// Select an OpenRouter language model using `OPENROUTER_API_KEY`.
    "openrouter",
    openrouter,
    "openrouter",
    OPENROUTER_SLOT,
    siumai_providers_compat::OpenRouterProvider
);

define_env_selector!(
    /// Select an Azure OpenAI deployment using `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`.
    "azure-openai",
    azure_openai,
    "azure-openai",
    AZURE_OPENAI_SLOT,
    siumai_providers_compat::AzureOpenAiProvider
);

define_env_selector!(
    /// Select a Mistral language model using `MISTRAL_API_KEY`.
    "mistral",
    mistral,
    "mistral",
    MISTRAL_SLOT,
    siumai_providers_compat::MistralProvider
);

define_env_selector!(
    /// Select a Together AI language model using `TOGETHER_API_KEY`.
    "together",
    together,
    "together",
    TOGETHER_SLOT,
    siumai_providers_compat::TogetherProvider
);

define_env_selector!(
    /// Select a Fireworks AI language model using `FIREWORKS_API_KEY`.
    "fireworks",
    fireworks,
    "fireworks",
    FIREWORKS_SLOT,
    siumai_providers_compat::FireworksProvider
);

define_env_selector!(
    /// Select a Perplexity Sonar language model using `PERPLEXITY_API_KEY`.
    "perplexity",
    perplexity,
    "perplexity",
    PERPLEXITY_SLOT,
    siumai_providers_compat::PerplexityProvider
);

define_env_selector!(
    /// Select a Cerebras language model using `CEREBRAS_API_KEY`.
    "cerebras",
    cerebras,
    "cerebras",
    CEREBRAS_SLOT,
    siumai_providers_compat::CerebrasProvider
);

define_env_selector!(
    /// Select a DeepInfra language model using `DEEPINFRA_API_KEY`.
    "deepinfra",
    deepinfra,
    "deepinfra",
    DEEPINFRA_SLOT,
    siumai_providers_compat::DeepInfraProvider
);

define_env_selector!(
    /// Select a SiliconFlow language model using `SILICONFLOW_API_KEY`.
    "siliconflow",
    siliconflow,
    "siliconflow",
    SILICONFLOW_SLOT,
    siumai_providers_compat::SiliconFlowProvider
);

define_env_selector!(
    /// Select an NVIDIA NIM language model using `NVIDIA_API_KEY`.
    "nvidia",
    nvidia,
    "nvidia",
    NVIDIA_SLOT,
    siumai_providers_compat::NvidiaProvider
);

define_env_selector!(
    /// Select an LM Studio language model using optional `LMSTUDIO_BASE_URL` and `LMSTUDIO_API_KEY`.
    "lmstudio",
    lmstudio,
    "lmstudio",
    LMSTUDIO_SLOT,
    siumai_providers_compat::LmStudioProvider
);

define_env_selector!(
    /// Select a vLLM language model using optional `VLLM_BASE_URL` and `VLLM_API_KEY`.
    "vllm",
    vllm,
    "vllm",
    VLLM_SLOT,
    siumai_providers_compat::VllmProvider
);

define_env_selector!(
    /// Select a DeepSeek language model using `DEEPSEEK_API_KEY`.
    "deepseek",
    deepseek,
    "deepseek",
    DEEPSEEK_SLOT,
    siumai_providers_compat::DeepSeekProvider
);

define_env_selector!(
    /// Select a Groq language model using `GROQ_API_KEY`.
    "groq",
    groq,
    "groq",
    GROQ_SLOT,
    siumai_providers_compat::GroqProvider
);

define_env_selector!(
    /// Select an xAI Grok language model using `XAI_API_KEY`.
    "xai",
    xai,
    "xai",
    XAI_SLOT,
    siumai_providers_compat::XaiProvider
);

define_env_selector!(
    /// Select an Alibaba Model Studio language model using `DASHSCOPE_API_KEY` and `DASHSCOPE_BASE_URL`.
    "alibaba",
    alibaba,
    "alibaba",
    ALIBABA_SLOT,
    siumai_providers_compat::AlibabaProvider
);

define_env_selector!(
    /// Select a Moonshot AI Kimi language model using `MOONSHOT_API_KEY`.
    "moonshotai",
    moonshotai,
    "moonshotai",
    MOONSHOT_SLOT,
    siumai_providers_compat::MoonshotProvider
);

define_env_selector!(
    /// Select a Volcengine ARK language model using `ARK_API_KEY`.
    "volcengine",
    volcengine,
    "volcengine",
    VOLCENGINE_SLOT,
    siumai_providers_compat::VolcengineProvider
);

define_env_selector!(
    /// Select a MiniMax language model using `MINIMAX_API_KEY`.
    "minimax",
    minimax,
    "minimax",
    MINIMAX_SLOT,
    siumai_providers_compat::MinimaxProvider
);

define_env_selector!(
    /// Select a Cohere v2 Chat model using `COHERE_API_KEY` and the shared Cohere provider.
    "cohere",
    cohere,
    "cohere",
    COHERE_SLOT,
    siumai_provider_cohere::CohereProvider
);

// These providers expose other model families without a language selector.
#[cfg(feature = "deepgram")]
static DEEPGRAM_SLOT: RetryableSlot<siumai_provider_audio::deepgram::DeepgramProvider> =
    RetryableSlot::new();
#[cfg(feature = "elevenlabs")]
static ELEVENLABS_SLOT: RetryableSlot<siumai_provider_audio::elevenlabs::ElevenLabsProvider> =
    RetryableSlot::new();

type FamilyResolver<M> = Box<dyn FnOnce(ModelId) -> Result<Arc<M>, Error> + Send>;

macro_rules! define_family_selectors {
    (
        $(#[$selector_doc:meta])* $selector:ident, $model:ident, $provider_trait:ident,
        $lookup:ident, $family:literal;
        $($(#[$doc:meta])* $feature:literal, $function:ident, $slot:ident, $provider:path;)+
    ) => {
        $(#[$selector_doc])*
        pub struct $selector {
            provider_name: &'static str,
            model_id: String,
            resolver: FamilyResolver<dyn siumai_core::$model>,
        }

        impl fmt::Debug for $selector {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .debug_struct(stringify!($selector))
                    .field("provider", &self.provider_name)
                    .field("model", &self.model_id)
                    .finish()
            }
        }

        impl $selector {
            /// Resolve the cached provider and bind the requested model ID.
            pub fn resolve(self) -> Result<Arc<dyn siumai_core::$model>, Error> {
                let model_id = ModelId::new(self.model_id).map_err(|err| {
                    Error::invalid_input(concat!("invalid ", $family, " model identifier for selector"))
                        .with_source(err)
                })?;
                (self.resolver)(model_id)
            }
        }

        $(
            #[cfg(feature = $feature)]
            $(#[$doc])*
            pub fn $function(model: impl Into<String>) -> $selector {
                $selector {
                    provider_name: $feature,
                    model_id: model.into(),
                    resolver: Box::new(|model_id| {
                        let provider = $slot.get_or_init(<$provider>::from_env)?;
                        let model = siumai_core::$provider_trait::$lookup(provider.as_ref(), model_id)
                            .map_err(|err| {
                                map_model_lookup_error(
                                    concat!(
                                        "provider could not construct requested ",
                                        $family,
                                        " model"
                                    ),
                                    err,
                                )
                            })?;
                        Ok(Arc::new(model))
                    }),
                }
            }
        )+
    };
}

define_family_selectors! {
    /// Lazy embedding model handle using the corresponding process-shared provider.
    EmbeddingSelector, EmbeddingModel, EmbeddingModelProvider, embedding_model, "embedding";

    /// Select an OpenAI embedding model using the shared OpenAI provider.
    "openai", openai_embedding, OPENAI_SLOT, siumai_provider_openai::OpenAiProvider;
    /// Select a Google Gemini embedding model using the shared Gemini provider.
    "google", google_embedding, GOOGLE_SLOT, siumai_provider_gemini::GeminiProvider;
    /// Select a Google Vertex AI Gemini text embedding model using the shared Vertex Gemini provider.
    "google-vertex-gemini", vertex_gemini_embedding, VERTEX_GEMINI_SLOT, siumai_provider_gemini::vertex::VertexGeminiProvider;
    /// Select an Amazon Bedrock text embedding model using the shared Bedrock provider.
    ///
    /// On first resolution that initializes the shared provider, the environment slot captures a
    /// static snapshot of `AWS_*` credentials. For long-lived services with rotating temporary
    /// STS credentials, configure a dynamic [`BedrockCredentialSource`](crate::providers::aws_bedrock::BedrockCredentialSource)
    /// through [`Siumai::builder().aws_bedrock()`](crate::SiumaiBuilder::aws_bedrock).
    "aws-bedrock", bedrock_embedding, AWS_BEDROCK_SLOT, siumai_provider_bedrock::BedrockProvider;
    /// Select an Azure OpenAI embedding deployment using `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`.
    "azure-openai", azure_openai_embedding, AZURE_OPENAI_SLOT, siumai_providers_compat::AzureOpenAiProvider;
    /// Select a Mistral embedding model using the shared Mistral provider.
    "mistral", mistral_embedding, MISTRAL_SLOT, siumai_providers_compat::MistralProvider;
    /// Select an Alibaba Model Studio embedding model using `DASHSCOPE_API_KEY` and `DASHSCOPE_BASE_URL`.
    "alibaba", alibaba_embedding, ALIBABA_SLOT, siumai_providers_compat::AlibabaProvider;
    /// Select a Cohere embedding model using `COHERE_API_KEY`.
    "cohere", cohere_embedding, COHERE_SLOT, siumai_provider_cohere::CohereProvider;
}

define_family_selectors! {
    /// Lazy image-generation model handle using the corresponding process-shared provider.
    ImageSelector, ImageModel, ImageModelProvider, image_model, "image";

    /// Select an OpenAI image model using the shared OpenAI provider.
    "openai", openai_image, OPENAI_SLOT, siumai_provider_openai::OpenAiProvider;
    /// Select a Google Gemini image model using the shared Gemini provider.
    "google", google_image, GOOGLE_SLOT, siumai_provider_gemini::GeminiProvider;
    /// Select a Google Vertex AI Imagen model using the shared Vertex Gemini provider.
    "google-vertex-gemini", vertex_gemini_image, VERTEX_GEMINI_SLOT, siumai_provider_gemini::vertex::VertexGeminiProvider;
    /// Select an Amazon Bedrock image generation model using the shared Bedrock provider.
    ///
    /// On first resolution that initializes the shared provider, the environment slot captures a
    /// static snapshot of `AWS_*` credentials. For long-lived services with rotating temporary
    /// STS credentials, configure a dynamic [`BedrockCredentialSource`](crate::providers::aws_bedrock::BedrockCredentialSource)
    /// through [`Siumai::builder().aws_bedrock()`](crate::SiumaiBuilder::aws_bedrock).
    "aws-bedrock", bedrock_image, AWS_BEDROCK_SLOT, siumai_provider_bedrock::BedrockProvider;
    /// Select an Azure OpenAI image deployment using the shared Azure OpenAI provider.
    "azure-openai", azure_openai_image, AZURE_OPENAI_SLOT, siumai_providers_compat::AzureOpenAiProvider;
    /// Select an xAI image model using `XAI_API_KEY`.
    "xai", xai_image, XAI_SLOT, siumai_providers_compat::XaiProvider;
    /// Select a Volcengine ARK image model using `ARK_API_KEY`.
    "volcengine", volcengine_image, VOLCENGINE_SLOT, siumai_providers_compat::VolcengineProvider;
    /// Select a MiniMax image model using `MINIMAX_API_KEY`.
    "minimax", minimax_image, MINIMAX_SLOT, siumai_providers_compat::MinimaxProvider;
}

define_family_selectors! {
    /// Lazy speech-synthesis model handle using the corresponding process-shared provider.
    SpeechSelector, SpeechModel, SpeechModelProvider, speech_model, "speech";

    /// Select an OpenAI speech model using the shared OpenAI provider.
    "openai", openai_speech, OPENAI_SLOT, siumai_provider_openai::OpenAiProvider;
    /// Select an Azure OpenAI speech deployment using the shared Azure OpenAI provider.
    "azure-openai", azure_openai_speech, AZURE_OPENAI_SLOT, siumai_providers_compat::AzureOpenAiProvider;
    /// Select a Google Gemini speech model using the shared Gemini provider.
    "google", google_speech, GOOGLE_SLOT, siumai_provider_gemini::GeminiProvider;
    /// Select an ElevenLabs speech model using `ELEVENLABS_API_KEY`.
    "elevenlabs", elevenlabs_speech, ELEVENLABS_SLOT, siumai_provider_audio::elevenlabs::ElevenLabsProvider;
    /// Select a Deepgram speech model using `DEEPGRAM_API_KEY`.
    "deepgram", deepgram_speech, DEEPGRAM_SLOT, siumai_provider_audio::deepgram::DeepgramProvider;
    /// Select a Groq speech model using `GROQ_API_KEY`.
    "groq", groq_speech, GROQ_SLOT, siumai_providers_compat::GroqProvider;
    /// Select an xAI speech model using `XAI_API_KEY`.
    "xai", xai_speech, XAI_SLOT, siumai_providers_compat::XaiProvider;
    /// Select a MiniMax speech model using `MINIMAX_API_KEY`.
    "minimax", minimax_speech, MINIMAX_SLOT, siumai_providers_compat::MinimaxProvider;
}

define_family_selectors! {
    /// Lazy transcription model handle using the corresponding process-shared provider.
    TranscriptionSelector, TranscriptionModel, TranscriptionModelProvider, transcription_model,
    "transcription";

    /// Select an OpenAI transcription model using the shared OpenAI provider.
    "openai", openai_transcription, OPENAI_SLOT, siumai_provider_openai::OpenAiProvider;
    /// Select an Azure OpenAI transcription deployment using the shared Azure OpenAI provider.
    "azure-openai", azure_openai_transcription, AZURE_OPENAI_SLOT, siumai_providers_compat::AzureOpenAiProvider;
    /// Select a Mistral transcription model using the shared Mistral provider.
    "mistral", mistral_transcription, MISTRAL_SLOT, siumai_providers_compat::MistralProvider;
    /// Select a Groq transcription model using `GROQ_API_KEY`.
    "groq", groq_transcription, GROQ_SLOT, siumai_providers_compat::GroqProvider;
    /// Select a Deepgram transcription model using `DEEPGRAM_API_KEY`.
    "deepgram", deepgram_transcription, DEEPGRAM_SLOT, siumai_provider_audio::deepgram::DeepgramProvider;
    /// Select an ElevenLabs transcription model using `ELEVENLABS_API_KEY`.
    "elevenlabs", elevenlabs_transcription, ELEVENLABS_SLOT, siumai_provider_audio::elevenlabs::ElevenLabsProvider;
    /// Select an xAI transcription model using `XAI_API_KEY`.
    "xai", xai_transcription, XAI_SLOT, siumai_providers_compat::XaiProvider;
}

define_family_selectors! {
    /// Lazy rerank model handle using the corresponding process-shared provider.
    RerankSelector, RerankModel, RerankModelProvider, rerank_model, "rerank";

    /// Select an Amazon Bedrock Agent Runtime reranker using the shared Bedrock provider.
    ///
    /// Set `AWS_REGION` or `AWS_DEFAULT_REGION` and supply AWS SigV4 keys. A Bedrock bearer
    /// token takes precedence during environment loading, so leave `AWS_BEARER_TOKEN_BEDROCK`
    /// unset for Rerank. The slot captures credentials on first successful initialization.
    "aws-bedrock", bedrock_rerank, AWS_BEDROCK_SLOT, siumai_provider_bedrock::BedrockProvider;
    /// Select a Cohere rerank model using `COHERE_API_KEY`.
    "cohere", cohere_rerank, COHERE_SLOT, siumai_provider_cohere::CohereProvider;
}

/// Alias for [`google_embedding`] selecting a Google Gemini embedding model from the environment.
#[cfg(feature = "google")]
pub fn gemini_embedding(model: impl Into<String>) -> EmbeddingSelector {
    google_embedding(model)
}

/// Alias for [`google_image`] selecting a Google Gemini image model from the environment.
#[cfg(feature = "google")]
pub fn gemini_image(model: impl Into<String>) -> ImageSelector {
    google_image(model)
}

/// Alias for [`google_speech`] selecting a Google Gemini speech model from the environment.
#[cfg(feature = "google")]
pub fn gemini_speech(model: impl Into<String>) -> SpeechSelector {
    google_speech(model)
}
