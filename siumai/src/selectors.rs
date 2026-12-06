//! Process-shared lazy model selectors (`openai("gpt-5")`, `anthropic(...)`, `ollama(...)`, etc.).
//!
//! Each selector reads credentials from the process environment once on first resolution and
//! caches the constructed provider instance in a retryable slot so HTTP connection pools and
//! transport admission semaphores are shared across calls. Missing credentials return a typed
//! configuration error without poisoning the cache.

use std::fmt;
use std::sync::{Arc, Mutex};

use siumai_core::middleware::{LanguageModelMiddleware, wrap_shared_language_model};
use siumai_core::{
    EmbeddingModel, EmbeddingModelProvider, Error, LanguageModel, LanguageModelProvider, ModelId,
};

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

/// Owned lazy model handle returned by ergonomic selectors such as `openai("gpt-5")`.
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
        Error::invalid_input("provider could not construct requested language model")
            .with_source(err)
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

// ---------------------------------------------------------------------------
// Process-shared lazy embedding selectors (reusing the same provider pools)
// ---------------------------------------------------------------------------

type EmbeddingSelectorResolver =
    Box<dyn FnOnce(ModelId) -> Result<Arc<dyn EmbeddingModel>, Error> + Send>;

/// Owned lazy embedding model handle returned by ergonomic selectors such as
/// `openai_embedding("text-embedding-3-small")`.
///
/// Shares the exact same process-wide retryable provider slot (HTTP pool and
/// admission bounds) as the corresponding language selector.
pub struct EmbeddingSelector {
    provider_name: &'static str,
    model_id: String,
    resolver: EmbeddingSelectorResolver,
}

impl fmt::Debug for EmbeddingSelector {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmbeddingSelector")
            .field("provider", &self.provider_name)
            .field("model", &self.model_id)
            .finish()
    }
}

impl EmbeddingSelector {
    #[allow(dead_code)]
    fn new<F>(provider_name: &'static str, model_id: String, resolver: F) -> Self
    where
        F: FnOnce(ModelId) -> Result<Arc<dyn EmbeddingModel>, Error> + Send + 'static,
    {
        Self {
            provider_name,
            model_id,
            resolver: Box::new(resolver),
        }
    }

    /// Resolve the cached provider and bind the requested embedding model ID.
    pub fn resolve(self) -> Result<Arc<dyn EmbeddingModel>, Error> {
        let model_id = ModelId::new(self.model_id).map_err(|err| {
            Error::invalid_input("invalid embedding model identifier for selector").with_source(err)
        })?;
        (self.resolver)(model_id)
    }
}

#[allow(dead_code)]
fn resolve_embedding_from_slot<P, E>(
    slot: &'static RetryableSlot<P>,
    init: fn() -> Result<P, E>,
    model_id: ModelId,
) -> Result<Arc<dyn EmbeddingModel>, Error>
where
    P: EmbeddingModelProvider + Send + Sync + 'static,
    P::Model: EmbeddingModel + 'static,
    E: std::error::Error + Send + Sync + 'static,
{
    let provider = slot.get_or_init(init)?;
    let model = provider.embedding_model(model_id).map_err(|err| {
        Error::invalid_input("provider could not construct requested embedding model")
            .with_source(err)
    })?;
    Ok(Arc::new(model))
}

macro_rules! define_embedding_selector {
    ($(#[$meta:meta])* $feature:literal, $fn_name:ident, $provider_label:literal, $slot_name:ident, $provider_ty:path) => {
        #[cfg(feature = $feature)]
        $(#[$meta])*
        pub fn $fn_name(model: impl Into<String>) -> EmbeddingSelector {
            EmbeddingSelector::new($provider_label, model.into(), |model_id| {
                resolve_embedding_from_slot(&$slot_name, <$provider_ty>::from_env, model_id)
            })
        }
    };
}

define_embedding_selector!(
    /// Select an OpenAI embedding model using the shared `OpenAiProvider::from_env()` pool.
    "openai",
    openai_embedding,
    "openai",
    OPENAI_SLOT,
    siumai_provider_openai::OpenAiProvider
);

define_embedding_selector!(
    /// Select a Google Gemini embedding model using the shared `GeminiProvider::from_env()` pool.
    "google",
    google_embedding,
    "google",
    GOOGLE_SLOT,
    siumai_provider_gemini::GeminiProvider
);

/// Alias for [`google_embedding`] selecting a Google Gemini embedding model from the environment.
#[cfg(feature = "google")]
pub fn gemini_embedding(model: impl Into<String>) -> EmbeddingSelector {
    google_embedding(model)
}

define_embedding_selector!(
    /// Select an Azure OpenAI embedding deployment using `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`.
    "azure-openai",
    azure_openai_embedding,
    "azure-openai",
    AZURE_OPENAI_SLOT,
    siumai_providers_compat::AzureOpenAiProvider
);

define_embedding_selector!(
    /// Select an Alibaba Model Studio embedding model using `DASHSCOPE_API_KEY` and `DASHSCOPE_BASE_URL`.
    "alibaba",
    alibaba_embedding,
    "alibaba",
    ALIBABA_SLOT,
    siumai_providers_compat::AlibabaProvider
);

#[cfg(feature = "cohere")]
static COHERE_SLOT: RetryableSlot<siumai_providers_compat::CohereProvider> = RetryableSlot::new();

define_embedding_selector!(
    /// Select a Cohere embedding model using `COHERE_API_KEY`.
    "cohere",
    cohere_embedding,
    "cohere",
    COHERE_SLOT,
    siumai_providers_compat::CohereProvider
);
