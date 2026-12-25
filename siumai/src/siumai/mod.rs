//! Typed provider hub (`Siumai<P>`) and unified `Siumai::builder()` entry point.
//!
//! `Siumai::builder()` preserves the ergonomic provider construction journey without
//! duplicating per-provider typestate stages. A configured hub binds concrete family models
//! and exposes its provider's native resources through dereferencing or [`Siumai::provider`].

use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

use siumai_core::{
    CallOptions, EmbeddingModelProvider, Error, ImageEditModelProvider, ImageModelProvider,
    LanguageModelProvider, ModelId, ModelListPage, ModelListRequest, ModelLookupError, Provider,
    ProviderId, RemoteModelCatalog, RerankModelProvider, SpeechModelProvider,
    StreamingSpeechModelProvider, StreamingTranscriptionModelProvider, TranscriptionModelProvider,
    VideoModelProvider,
};

/// A typed hub around one concrete configured provider.
///
/// Family selectors return concrete model handles when `P` implements the corresponding provider
/// trait. Native provider methods can be called directly on the hub unless a family selector
/// has the same name. Call the parameterless native methods through [`Self::provider`] in
/// that case, such as `hub.provider().video()` and `hub.provider().speech()` for MiniMax, or
/// `hub.provider().speech()` and `hub.provider().transcription()` for xAI.
pub struct Siumai<P = ()> {
    provider: Arc<P>,
}

impl Siumai<()> {
    /// Start the zero-state typed provider construction journey.
    pub const fn builder() -> SiumaiBuilder {
        SiumaiBuilder::new()
    }

    /// Wrap an already configured provider without rebuilding it.
    pub fn from_provider<P>(provider: P) -> Siumai<P>
    where
        P: Provider,
    {
        Siumai {
            provider: Arc::new(provider),
        }
    }
}

impl<P> Siumai<P> {
    /// Return the concrete configured provider retained by this hub.
    pub fn provider(&self) -> &P {
        self.provider.as_ref()
    }
}

impl<P> Deref for Siumai<P> {
    type Target = P;

    fn deref(&self) -> &P {
        self.provider()
    }
}

impl<P> Clone for Siumai<P> {
    fn clone(&self) -> Self {
        Self {
            provider: self.provider.clone(),
        }
    }
}

impl<P> fmt::Debug for Siumai<P>
where
    P: Provider,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Siumai")
            .field("provider_id", self.provider().provider_id())
            .finish_non_exhaustive()
    }
}

impl<P> Siumai<P>
where
    P: LanguageModelProvider,
{
    /// Bind a language model produced by this configured provider.
    pub fn language(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.language_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: EmbeddingModelProvider,
{
    /// Bind an embedding model produced by this configured provider.
    pub fn embedding(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.embedding_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: RerankModelProvider,
{
    /// Bind a rerank model produced by this configured provider.
    pub fn rerank(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.rerank_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: ImageModelProvider,
{
    /// Bind an image model produced by this configured provider.
    pub fn image(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.image_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: ImageEditModelProvider,
{
    /// Bind an image editing model produced by this configured provider.
    pub fn image_edit(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.image_edit_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: SpeechModelProvider,
{
    /// Bind a speech model produced by this configured provider.
    pub fn speech(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.speech_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: StreamingSpeechModelProvider,
{
    /// Bind a streaming speech model produced by this configured provider.
    pub fn streaming_speech(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.streaming_speech_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: TranscriptionModelProvider,
{
    /// Bind a transcription model produced by this configured provider.
    pub fn transcription(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.transcription_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: StreamingTranscriptionModelProvider,
{
    /// Bind a streaming transcription model produced by this configured provider.
    pub fn streaming_transcription(
        &self,
        model: impl Into<String>,
    ) -> Result<P::Model, ModelLookupError> {
        self.provider
            .streaming_transcription_model(ModelId::new(model)?)
    }
}

impl<P> Siumai<P>
where
    P: VideoModelProvider,
{
    /// Bind a video model produced by this configured provider.
    pub fn video(&self, model: impl Into<String>) -> Result<P::Model, ModelLookupError> {
        self.provider.video_model(ModelId::new(model)?)
    }
}

impl<P> Provider for Siumai<P>
where
    P: Provider,
{
    fn provider_id(&self) -> &ProviderId {
        self.provider.provider_id()
    }
}

#[async_trait::async_trait]
impl<P> RemoteModelCatalog for Siumai<P>
where
    P: RemoteModelCatalog,
{
    async fn list_models_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<ModelListPage, Error> {
        self.provider.list_models_page(request, options).await
    }
}

impl<P> Siumai<P>
where
    P: RemoteModelCatalog + 'static,
{
    /// Return a shared type-erased remote model catalog handle for this configured provider.
    pub fn catalog(&self) -> Arc<dyn RemoteModelCatalog> {
        self.provider.clone()
    }

    /// Consume this hub and return its shared type-erased remote model catalog handle.
    pub fn into_catalog(self) -> Arc<dyn RemoteModelCatalog> {
        self.provider
    }
}

/// Generic builder adapter wrapping any concrete provider builder `B` so callers can
/// customize native provider settings via `.configure(...)` and finalize into [`Siumai<P>`].
pub struct SiumaiProviderBuilder<B, P, E> {
    inner: B,
    build_fn: fn(B) -> Result<P, E>,
}

impl<B, P, E> fmt::Debug for SiumaiProviderBuilder<B, P, E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SiumaiProviderBuilder")
            .finish_non_exhaustive()
    }
}

impl<B, P, E> SiumaiProviderBuilder<B, P, E>
where
    P: Provider,
{
    /// Wrap a native provider builder together with its terminal build function.
    pub fn new(inner: B, build_fn: fn(B) -> Result<P, E>) -> Self {
        Self { inner, build_fn }
    }

    /// Customize the underlying native provider builder in place.
    pub fn configure(mut self, f: impl FnOnce(B) -> B) -> Self {
        self.inner = f(self.inner);
        self
    }

    /// Fallibly customize the underlying native provider builder.
    pub fn try_configure<CE>(mut self, f: impl FnOnce(B) -> Result<B, CE>) -> Result<Self, CE> {
        self.inner = f(self.inner)?;
        Ok(self)
    }

    /// Unwrap the underlying provider builder.
    pub fn into_inner(self) -> B {
        self.inner
    }

    /// Build the concrete provider and wrap it into a [`Siumai<P>`] hub.
    pub fn build(self) -> Result<Siumai<P>, E> {
        (self.build_fn)(self.inner).map(Siumai::from_provider)
    }
}

/// Zero-state entry point for typed provider hub construction (`Siumai::builder()`).
#[derive(Debug, Default, Clone, Copy)]
pub struct SiumaiBuilder;

impl SiumaiBuilder {
    /// Create a zero-state [`SiumaiBuilder`] entry point.
    pub const fn new() -> Self {
        Self
    }

    /// Wrap any custom provider builder into a [`SiumaiProviderBuilder`].
    pub fn custom_provider<B, P, E>(
        self,
        builder: B,
        build_fn: fn(B) -> Result<P, E>,
    ) -> SiumaiProviderBuilder<B, P, E>
    where
        P: Provider,
    {
        SiumaiProviderBuilder::new(builder, build_fn)
    }
}

// ---------------------------------------------------------------------------
// Flagship native providers
// ---------------------------------------------------------------------------

#[cfg(feature = "openai")]
impl SiumaiBuilder {
    /// Build an OpenAI hub directly from environment variables (`OPENAI_API_KEY`, etc.).
    pub fn openai_from_env(
        self,
    ) -> Result<
        Siumai<siumai_provider_openai::OpenAiProvider>,
        siumai_provider_openai::OpenAiConfigError,
    > {
        siumai_provider_openai::OpenAiProvider::from_env().map(Siumai::from_provider)
    }

    /// Start configuring an OpenAI hub from environment variables.
    pub fn openai_env_builder(
        self,
    ) -> Result<
        SiumaiProviderBuilder<
            siumai_provider_openai::OpenAiProviderBuilder,
            siumai_provider_openai::OpenAiProvider,
            siumai_provider_openai::OpenAiConfigError,
        >,
        siumai_provider_openai::OpenAiConfigError,
    > {
        Ok(SiumaiProviderBuilder::new(
            siumai_provider_openai::OpenAiProviderBuilder::from_env()?,
            siumai_provider_openai::OpenAiProviderBuilder::build,
        ))
    }

    /// Start configuring an OpenAI hub with an explicit API key.
    pub fn openai(
        self,
        api_key: impl Into<String>,
    ) -> SiumaiProviderBuilder<
        siumai_provider_openai::OpenAiProviderBuilder,
        siumai_provider_openai::OpenAiProvider,
        siumai_provider_openai::OpenAiConfigError,
    > {
        SiumaiProviderBuilder::new(
            siumai_provider_openai::OpenAiProvider::builder(
                siumai_provider_openai::OpenAiCredential::api_key(api_key),
            ),
            siumai_provider_openai::OpenAiProviderBuilder::build,
        )
    }
}

#[cfg(feature = "anthropic")]
impl SiumaiBuilder {
    /// Build an Anthropic hub directly from environment variables (`ANTHROPIC_API_KEY`, etc.).
    pub fn anthropic_from_env(
        self,
    ) -> Result<
        Siumai<siumai_provider_anthropic::AnthropicProvider>,
        siumai_provider_anthropic::AnthropicConfigError,
    > {
        siumai_provider_anthropic::AnthropicProvider::from_env().map(Siumai::from_provider)
    }

    /// Start configuring an Anthropic hub from environment variables.
    pub fn anthropic_env_builder(
        self,
    ) -> Result<
        SiumaiProviderBuilder<
            siumai_provider_anthropic::AnthropicProviderBuilder,
            siumai_provider_anthropic::AnthropicProvider,
            siumai_provider_anthropic::AnthropicConfigError,
        >,
        siumai_provider_anthropic::AnthropicConfigError,
    > {
        Ok(SiumaiProviderBuilder::new(
            siumai_provider_anthropic::AnthropicProviderBuilder::from_env()?,
            siumai_provider_anthropic::AnthropicProviderBuilder::build,
        ))
    }

    /// Start configuring an Anthropic hub with an explicit API key.
    pub fn anthropic(
        self,
        api_key: impl Into<String>,
    ) -> SiumaiProviderBuilder<
        siumai_provider_anthropic::AnthropicProviderBuilder,
        siumai_provider_anthropic::AnthropicProvider,
        siumai_provider_anthropic::AnthropicConfigError,
    > {
        SiumaiProviderBuilder::new(
            siumai_provider_anthropic::AnthropicProvider::builder(
                siumai_provider_anthropic::AnthropicCredential::api_key(api_key),
            ),
            siumai_provider_anthropic::AnthropicProviderBuilder::build,
        )
    }
}

#[cfg(feature = "google")]
impl SiumaiBuilder {
    /// Build a Google Gemini hub directly from environment variables (`GEMINI_API_KEY` / `GOOGLE_GENERATIVE_AI_API_KEY`).
    pub fn google_from_env(
        self,
    ) -> Result<
        Siumai<siumai_provider_gemini::GeminiProvider>,
        siumai_provider_gemini::GeminiConfigError,
    > {
        siumai_provider_gemini::GeminiProvider::from_env().map(Siumai::from_provider)
    }

    /// Start configuring a Google Gemini hub with an explicit API key.
    pub fn google(
        self,
        api_key: impl Into<String>,
    ) -> SiumaiProviderBuilder<
        siumai_provider_gemini::GeminiProviderBuilder,
        siumai_provider_gemini::GeminiProvider,
        siumai_provider_gemini::GeminiConfigError,
    > {
        SiumaiProviderBuilder::new(
            siumai_provider_gemini::GeminiProvider::builder(
                siumai_provider_gemini::GeminiCredential::api_key(api_key),
            ),
            siumai_provider_gemini::GeminiProviderBuilder::build,
        )
    }
}

#[cfg(feature = "google-vertex-gemini")]
impl SiumaiBuilder {
    /// Build a Google Vertex AI Gemini hub directly from environment variables
    /// (`GOOGLE_VERTEX_API_KEY` for Express Mode, or `GOOGLE_VERTEX_ACCESS_TOKEN` +
    /// `GOOGLE_VERTEX_PROJECT`/`GOOGLE_CLOUD_PROJECT` + optional `GOOGLE_VERTEX_LOCATION`).
    pub fn google_vertex_gemini_from_env(
        self,
    ) -> Result<
        Siumai<siumai_provider_gemini::vertex::VertexGeminiProvider>,
        siumai_provider_gemini::vertex::VertexGeminiConfigError,
    > {
        siumai_provider_gemini::vertex::VertexGeminiProvider::from_env().map(Siumai::from_provider)
    }

    /// Start configuring a Google Vertex AI Gemini hub from environment variables.
    pub fn google_vertex_gemini_env_builder(
        self,
    ) -> Result<
        SiumaiProviderBuilder<
            siumai_provider_gemini::vertex::VertexGeminiProviderBuilder,
            siumai_provider_gemini::vertex::VertexGeminiProvider,
            siumai_provider_gemini::vertex::VertexGeminiConfigError,
        >,
        siumai_provider_gemini::vertex::VertexGeminiConfigError,
    > {
        Ok(SiumaiProviderBuilder::new(
            siumai_provider_gemini::vertex::VertexGeminiProviderBuilder::from_env()?,
            siumai_provider_gemini::vertex::VertexGeminiProviderBuilder::build,
        ))
    }

    /// Start configuring a Google Vertex AI Gemini hub explicitly.
    pub fn google_vertex_gemini(
        self,
    ) -> SiumaiProviderBuilder<
        siumai_provider_gemini::vertex::VertexGeminiProviderBuilder,
        siumai_provider_gemini::vertex::VertexGeminiProvider,
        siumai_provider_gemini::vertex::VertexGeminiConfigError,
    > {
        SiumaiProviderBuilder::new(
            siumai_provider_gemini::vertex::VertexGeminiProvider::builder(),
            siumai_provider_gemini::vertex::VertexGeminiProviderBuilder::build,
        )
    }
}

#[cfg(feature = "aws-bedrock")]
impl SiumaiBuilder {
    /// Build an Amazon Bedrock hub directly from AWS environment variables
    /// (`AWS_REGION`/`AWS_DEFAULT_REGION` plus `AWS_BEARER_TOKEN_BEDROCK` or
    /// `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY` + optional `AWS_SESSION_TOKEN`).
    pub fn aws_bedrock_from_env(
        self,
    ) -> Result<
        Siumai<siumai_provider_bedrock::BedrockProvider>,
        siumai_provider_bedrock::BedrockConfigError,
    > {
        siumai_provider_bedrock::BedrockProvider::from_env().map(Siumai::from_provider)
    }

    /// Start configuring an Amazon Bedrock hub from AWS environment variables.
    pub fn aws_bedrock_env_builder(
        self,
    ) -> Result<
        SiumaiProviderBuilder<
            siumai_provider_bedrock::BedrockProviderBuilder,
            siumai_provider_bedrock::BedrockProvider,
            siumai_provider_bedrock::BedrockConfigError,
        >,
        siumai_provider_bedrock::BedrockConfigError,
    > {
        Ok(SiumaiProviderBuilder::new(
            siumai_provider_bedrock::BedrockProviderBuilder::from_env()?,
            siumai_provider_bedrock::BedrockProviderBuilder::build,
        ))
    }

    /// Start configuring an Amazon Bedrock hub explicitly.
    pub fn aws_bedrock(
        self,
    ) -> SiumaiProviderBuilder<
        siumai_provider_bedrock::BedrockProviderBuilder,
        siumai_provider_bedrock::BedrockProvider,
        siumai_provider_bedrock::BedrockConfigError,
    > {
        SiumaiProviderBuilder::new(
            siumai_provider_bedrock::BedrockProvider::builder(),
            siumai_provider_bedrock::BedrockProviderBuilder::build,
        )
    }
}

// ---------------------------------------------------------------------------
// OpenAI-compatible custom endpoints and presets
// ---------------------------------------------------------------------------

#[cfg(feature = "openai-compatible")]
impl SiumaiBuilder {
    /// Start configuring a custom OpenAI-compatible hub (vLLM, LM Studio, LiteLLM, etc.)
    /// with automatic instance-scoped replay domain and loopback detection.
    pub fn openai_compatible(
        self,
        name: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<
        SiumaiProviderBuilder<
            siumai_providers_compat::OpenAiCompatibleProviderBuilder,
            siumai_providers_compat::OpenAiCompatibleProvider,
            siumai_providers_compat::OpenAiCompatibleConfigError,
        >,
        siumai_providers_compat::OpenAiCompatibleConfigError,
    > {
        Ok(SiumaiProviderBuilder::new(
            siumai_providers_compat::OpenAiCompatibleProvider::custom(name, base_url)?,
            siumai_providers_compat::OpenAiCompatibleProviderBuilder::build,
        ))
    }

    /// Start configuring a custom OpenAI-compatible hub with an explicit
    /// [`siumai_transport::EndpointConfig`] (supporting LAN, Docker, Tailscale, or internal HTTPS
    /// gateways).
    pub fn openai_compatible_endpoint(
        self,
        name: impl Into<String>,
        endpoint: siumai_transport::EndpointConfig,
    ) -> Result<
        SiumaiProviderBuilder<
            siumai_providers_compat::OpenAiCompatibleProviderBuilder,
            siumai_providers_compat::OpenAiCompatibleProvider,
            siumai_providers_compat::OpenAiCompatibleConfigError,
        >,
        siumai_providers_compat::OpenAiCompatibleConfigError,
    > {
        Ok(SiumaiProviderBuilder::new(
            siumai_providers_compat::OpenAiCompatibleProvider::custom_endpoint(name, endpoint)?,
            siumai_providers_compat::OpenAiCompatibleProviderBuilder::build,
        ))
    }
}

#[cfg(feature = "ollama")]
impl SiumaiBuilder {
    /// Build a local Ollama hub (`http://127.0.0.1:11434/v1`, no API key required).
    pub fn ollama_local(
        self,
    ) -> Result<
        Siumai<siumai_providers_compat::OllamaProvider>,
        siumai_providers_compat::presets::PresetConfigError,
    > {
        siumai_providers_compat::OllamaProvider::local().map(Siumai::from_provider)
    }

    /// Build an Ollama hub reading optional `OLLAMA_BASE_URL` / `OLLAMA_HOST` / `OLLAMA_API_KEY`.
    pub fn ollama_from_env(
        self,
    ) -> Result<
        Siumai<siumai_providers_compat::OllamaProvider>,
        siumai_providers_compat::presets::PresetConfigError,
    > {
        siumai_providers_compat::OllamaProvider::from_env().map(Siumai::from_provider)
    }

    /// Start configuring an Ollama hub (call `.build()` directly for localhost defaults).
    pub fn ollama(
        self,
    ) -> SiumaiProviderBuilder<
        siumai_providers_compat::OllamaProviderBuilder,
        siumai_providers_compat::OllamaProvider,
        siumai_providers_compat::presets::PresetConfigError,
    > {
        SiumaiProviderBuilder::new(
            siumai_providers_compat::OllamaProvider::builder(),
            siumai_providers_compat::OllamaProviderBuilder::build,
        )
    }
}

macro_rules! impl_preset_builder_methods {
    ($feature:literal, $method:ident, $env_method:ident, $provider:path, $builder:path $(, $local_method:ident)?) => {
        #[cfg(feature = $feature)]
        impl SiumaiBuilder {
            /// Start configuring the provider hub with the preset's builder.
            pub fn $method(
                self,
            ) -> SiumaiProviderBuilder<
                $builder,
                $provider,
                siumai_providers_compat::presets::PresetConfigError,
            > {
                SiumaiProviderBuilder::new(<$provider>::builder(), <$builder>::build)
            }

            /// Build a provider hub from the preset's environment variables.
            pub fn $env_method(
                self,
            ) -> Result<Siumai<$provider>, siumai_providers_compat::presets::PresetConfigError>
            {
                <$provider>::from_env().map(Siumai::from_provider)
            }

            $(
                /// Build a hub for the default loopback endpoint without authentication.
                pub fn $local_method(
                    self,
                ) -> Result<Siumai<$provider>, siumai_providers_compat::presets::PresetConfigError>
                {
                    <$provider>::local().map(Siumai::from_provider)
                }
            )?
        }
    };
}

impl_preset_builder_methods!(
    "openrouter",
    openrouter,
    openrouter_from_env,
    siumai_providers_compat::OpenRouterProvider,
    siumai_providers_compat::OpenRouterProviderBuilder
);
impl_preset_builder_methods!(
    "azure-openai",
    azure_openai,
    azure_openai_from_env,
    siumai_providers_compat::AzureOpenAiProvider,
    siumai_providers_compat::AzureOpenAiProviderBuilder
);
impl_preset_builder_methods!(
    "mistral",
    mistral,
    mistral_from_env,
    siumai_providers_compat::MistralProvider,
    siumai_providers_compat::MistralProviderBuilder
);
impl_preset_builder_methods!(
    "together",
    together,
    together_from_env,
    siumai_providers_compat::TogetherProvider,
    siumai_providers_compat::TogetherProviderBuilder
);
impl_preset_builder_methods!(
    "fireworks",
    fireworks,
    fireworks_from_env,
    siumai_providers_compat::FireworksProvider,
    siumai_providers_compat::FireworksProviderBuilder
);
impl_preset_builder_methods!(
    "perplexity",
    perplexity,
    perplexity_from_env,
    siumai_providers_compat::PerplexityProvider,
    siumai_providers_compat::PerplexityProviderBuilder
);
impl_preset_builder_methods!(
    "cerebras",
    cerebras,
    cerebras_from_env,
    siumai_providers_compat::CerebrasProvider,
    siumai_providers_compat::CerebrasProviderBuilder
);
impl_preset_builder_methods!(
    "deepinfra",
    deepinfra,
    deepinfra_from_env,
    siumai_providers_compat::DeepInfraProvider,
    siumai_providers_compat::DeepInfraProviderBuilder
);
impl_preset_builder_methods!(
    "siliconflow",
    siliconflow,
    siliconflow_from_env,
    siumai_providers_compat::SiliconFlowProvider,
    siumai_providers_compat::SiliconFlowProviderBuilder
);
impl_preset_builder_methods!(
    "nvidia",
    nvidia,
    nvidia_from_env,
    siumai_providers_compat::NvidiaProvider,
    siumai_providers_compat::NvidiaProviderBuilder
);
impl_preset_builder_methods!(
    "lmstudio",
    lmstudio,
    lmstudio_from_env,
    siumai_providers_compat::LmStudioProvider,
    siumai_providers_compat::LmStudioProviderBuilder,
    lmstudio_local
);
impl_preset_builder_methods!(
    "vllm",
    vllm,
    vllm_from_env,
    siumai_providers_compat::VllmProvider,
    siumai_providers_compat::VllmProviderBuilder,
    vllm_local
);

// ---------------------------------------------------------------------------
// Focused compatible vendors (`*_from_env` + `Siumai::from_provider(...)`)
// ---------------------------------------------------------------------------

macro_rules! impl_vendor_from_env {
    ($feature:literal, $env_method:ident, $provider:path, $err:path) => {
        #[cfg(feature = $feature)]
        impl SiumaiBuilder {
            pub fn $env_method(self) -> Result<Siumai<$provider>, $err> {
                <$provider>::from_env().map(Siumai::from_provider)
            }
        }
    };
}

impl_vendor_from_env!(
    "deepseek",
    deepseek_from_env,
    siumai_providers_compat::DeepSeekProvider,
    siumai_providers_compat::DeepSeekConfigError
);
impl_vendor_from_env!(
    "groq",
    groq_from_env,
    siumai_providers_compat::GroqProvider,
    siumai_providers_compat::GroqConfigError
);
impl_vendor_from_env!(
    "xai",
    xai_from_env,
    siumai_providers_compat::XaiProvider,
    siumai_providers_compat::XaiConfigError
);
impl_vendor_from_env!(
    "alibaba",
    alibaba_from_env,
    siumai_providers_compat::AlibabaProvider,
    siumai_providers_compat::AlibabaConfigError
);
impl_vendor_from_env!(
    "moonshotai",
    moonshotai_from_env,
    siumai_providers_compat::MoonshotProvider,
    siumai_providers_compat::MoonshotConfigError
);
impl_vendor_from_env!(
    "volcengine",
    volcengine_from_env,
    siumai_providers_compat::VolcengineProvider,
    siumai_providers_compat::VolcengineConfigError
);
impl_vendor_from_env!(
    "minimax",
    minimax_from_env,
    siumai_providers_compat::MinimaxProvider,
    siumai_providers_compat::MinimaxConfigError
);
impl_vendor_from_env!(
    "cohere",
    cohere_from_env,
    siumai_provider_cohere::CohereProvider,
    siumai_provider_cohere::CohereConfigError
);

#[cfg(feature = "cohere")]
impl SiumaiBuilder {
    /// Start configuring a Cohere hub with an explicit API key.
    pub fn cohere(
        self,
        api_key: impl Into<String>,
    ) -> SiumaiProviderBuilder<
        siumai_provider_cohere::CohereProviderBuilder,
        siumai_provider_cohere::CohereProvider,
        siumai_provider_cohere::CohereConfigError,
    > {
        SiumaiProviderBuilder::new(
            siumai_provider_cohere::CohereProvider::builder(api_key),
            siumai_provider_cohere::CohereProviderBuilder::build,
        )
    }
}

impl_vendor_from_env!(
    "deepgram",
    deepgram_from_env,
    siumai_provider_audio::deepgram::DeepgramProvider,
    siumai_provider_audio::deepgram::DeepgramConfigError
);
impl_vendor_from_env!(
    "elevenlabs",
    elevenlabs_from_env,
    siumai_provider_audio::elevenlabs::ElevenLabsProvider,
    siumai_provider_audio::elevenlabs::ElevenLabsConfigError
);
