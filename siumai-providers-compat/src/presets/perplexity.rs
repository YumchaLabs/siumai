//! Perplexity Agent API (`/v1/agent`), Sonar compatibility (`/v1/sonar`), and quantized embeddings.
//!
//! Starting in v0.13.0, [`PerplexityProvider`] defaults to [`PerplexityApiMode::Agent`]
//! (`POST /v1/agent`). Callers needing legacy Chat Completions semantics can select
//! [`PerplexityApiMode::Sonar`] via [`PerplexityProviderBuilder::with_api_mode`] or
//! [`PerplexityProvider::sonar`].
//!
//! [Agent API]: https://docs.perplexity.ai/docs/agent-api/overview
//! [migration guide]: https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview
//! [legacy search filters]: https://docs.perplexity.ai/docs/legacy/sonar/filters

use std::sync::Arc;

use async_trait::async_trait;
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{
    CallOptions, EmbeddingModelProvider, Error, LanguageModel, LanguageModelProvider,
    LanguageRequest, LanguageResponse, LanguageStream, Model, ModelDescriptor, ModelId,
    ModelLookupError, Provider, ProviderId, ProviderRegistration, ProviderScope,
    StructuredOutputSchemaRules,
};
use siumai_protocol_openai::chat_completions::ChatCompletionsDialect;
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings};

use crate::openai_compatible::instance_profile;
use crate::{
    OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleLanguageModel,
    OpenAiCompatibleProvider,
};
use siumai_compat_core::configured::language_registration;

use super::native::family_scope;
use super::{PresetConfigError, optional_env};

mod agent;
mod codec;
mod embedding;
mod options;

pub use embedding::{
    PerplexityEmbeddingEncodingFormat, PerplexityEmbeddingModel, PerplexityEmbeddingOptions,
};
pub use options::{
    PerplexityAgentOptions, PerplexityAgentReasoning, PerplexityOptions,
    PerplexitySearchContextSize, PerplexitySearchMode, PerplexitySearchRecency,
    PerplexityUserLocation, PerplexityWebSearchOptions,
};

/// Default Perplexity API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.perplexity.ai";
/// Environment variable containing the Perplexity API key.
pub const ENV_API_KEY: &str = "PERPLEXITY_API_KEY";

/// API mode selected for Perplexity language requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PerplexityApiMode {
    /// Perplexity Agent API (`POST /v1/agent`, default in v0.13.0).
    #[default]
    Agent,
    /// Legacy Sonar Chat Completions compatibility endpoint (`POST /v1/sonar`).
    Sonar,
}

/// Lightweight Perplexity language model handle for either `/v1/agent` or `/v1/sonar`.
#[derive(Clone, Debug)]
pub struct PerplexityLanguageModel(PerplexityLanguageModelInner);

#[derive(Clone, Debug)]
enum PerplexityLanguageModelInner {
    Agent(agent::PerplexityAgentModel),
    Sonar(OpenAiCompatibleLanguageModel),
}

impl PerplexityLanguageModel {
    /// Return the API mode bound to this model handle.
    pub const fn api_mode(&self) -> PerplexityApiMode {
        match &self.0 {
            PerplexityLanguageModelInner::Agent(_) => PerplexityApiMode::Agent,
            PerplexityLanguageModelInner::Sonar(_) => PerplexityApiMode::Sonar,
        }
    }
}

impl Model for PerplexityLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        match &self.0 {
            PerplexityLanguageModelInner::Agent(model) => model.descriptor(),
            PerplexityLanguageModelInner::Sonar(model) => model.descriptor(),
        }
    }
}

#[async_trait]
impl LanguageModel for PerplexityLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        match &self.0 {
            PerplexityLanguageModelInner::Agent(model) => model.supports_tool_suppression(),
            PerplexityLanguageModelInner::Sonar(model) => model.supports_tool_suppression(),
        }
    }

    fn structured_output_schema_rules(&self) -> StructuredOutputSchemaRules {
        match &self.0 {
            PerplexityLanguageModelInner::Agent(model) => model.structured_output_schema_rules(),
            PerplexityLanguageModelInner::Sonar(model) => model.structured_output_schema_rules(),
        }
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        match &self.0 {
            PerplexityLanguageModelInner::Agent(model) => model.generate(request, options).await,
            PerplexityLanguageModelInner::Sonar(model) => model.generate(request, options).await,
        }
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        match &self.0 {
            PerplexityLanguageModelInner::Agent(model) => model.stream(request, options).await,
            PerplexityLanguageModelInner::Sonar(model) => model.stream(request, options).await,
        }
    }
}

/// Perplexity provider supporting Agent API (`/v1/agent`, default), Sonar (`/v1/sonar`),
/// and quantized text embeddings (`/v1/embeddings`).
#[derive(Clone, Debug)]
pub struct PerplexityProvider {
    inner: OpenAiCompatibleProvider,
    default_mode: PerplexityApiMode,
    agent_scope: Arc<ProviderScope>,
    embedding_scope: Arc<ProviderScope>,
}

impl PerplexityProvider {
    pub const DEFAULT_BASE_URL: &str = DEFAULT_BASE_URL;
    pub const ENV_API_KEY: &str = ENV_API_KEY;

    /// Configure the provider before constructing its shared runtime.
    pub fn builder() -> PerplexityProviderBuilder {
        PerplexityProviderBuilder::default()
    }

    /// Read `PERPLEXITY_API_KEY` from the process environment.
    pub fn from_env() -> Result<Self, PresetConfigError> {
        PerplexityProviderBuilder::from_env()?.build()
    }

    /// Configure the default endpoint with a caller-supplied API key.
    pub fn with_api_key(api_key: impl Into<String>) -> Result<Self, PresetConfigError> {
        Self::builder().with_api_key(api_key).build()
    }

    /// Return the default language API mode configured for this provider.
    pub const fn api_mode(&self) -> PerplexityApiMode {
        self.default_mode
    }

    /// Create a language model handle using the provider's configured default mode (`Agent` by default).
    pub fn language_model(
        &self,
        model_id: impl Into<String>,
    ) -> Result<PerplexityLanguageModel, ModelLookupError> {
        self.language_model_with_mode(self.default_mode, model_id)
    }

    /// Create a language model handle targeting an explicit Perplexity API mode.
    pub fn language_model_with_mode(
        &self,
        mode: PerplexityApiMode,
        model_id: impl Into<String>,
    ) -> Result<PerplexityLanguageModel, ModelLookupError> {
        let model = ModelId::new(model_id.into())?;
        self.create_language_model(mode, model)
    }

    /// Create a Perplexity Agent API (`POST /v1/agent`) model handle.
    pub fn agent(
        &self,
        model_id: impl Into<String>,
    ) -> Result<PerplexityLanguageModel, ModelLookupError> {
        self.language_model_with_mode(PerplexityApiMode::Agent, model_id)
    }

    /// Create a legacy Perplexity Sonar (`POST /v1/sonar`) Chat Completions handle.
    pub fn sonar(
        &self,
        model_id: impl Into<String>,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        self.inner.language(model_id)
    }

    /// Create a Perplexity quantized text-embedding handle (`POST /v1/embeddings`).
    pub fn embedding(
        &self,
        model_id: impl Into<String>,
    ) -> Result<PerplexityEmbeddingModel, ModelLookupError> {
        self.embedding_model(model_id)
    }

    /// Create a Perplexity quantized text-embedding handle (`POST /v1/embeddings`).
    pub fn embedding_model(
        &self,
        model_id: impl Into<String>,
    ) -> Result<PerplexityEmbeddingModel, ModelLookupError> {
        EmbeddingModelProvider::embedding_model(self, ModelId::new(model_id.into())?)
    }

    /// Capture Perplexity's language (in the configured default mode) and embedding bindings for Registry.
    pub fn registration(&self) -> ProviderRegistration {
        let language = self.clone();
        let embedding = self.clone();
        let language_scope = match self.default_mode {
            PerplexityApiMode::Agent => self.agent_scope.clone(),
            PerplexityApiMode::Sonar => self.inner.profile().recommended_scope().clone(),
        };
        language_registration(language_scope, move |model| {
            LanguageModelProvider::language_model(&language, model)
        })
        .bind_embedding(
            self.embedding_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(EmbeddingModelProvider::embedding_model(
                    &embedding, model,
                )?))
            }),
        )
        .expect("Perplexity family scopes share one provider identity")
    }

    fn create_language_model(
        &self,
        mode: PerplexityApiMode,
        model: ModelId,
    ) -> Result<PerplexityLanguageModel, ModelLookupError> {
        Ok(match mode {
            PerplexityApiMode::Agent => PerplexityLanguageModel(
                PerplexityLanguageModelInner::Agent(agent::PerplexityAgentModel::new(self, model)),
            ),
            PerplexityApiMode::Sonar => PerplexityLanguageModel(
                PerplexityLanguageModelInner::Sonar(self.inner.language_model(model)?),
            ),
        })
    }
}

impl Provider for PerplexityProvider {
    fn provider_id(&self) -> &ProviderId {
        self.inner.provider_id()
    }
}

#[async_trait]
impl siumai_core::RemoteModelCatalog for PerplexityProvider {
    async fn list_models_page(
        &self,
        request: siumai_core::ModelListRequest,
        options: CallOptions,
    ) -> Result<siumai_core::ModelListPage, Error> {
        self.inner.list_models_page(request, options).await
    }
}

impl LanguageModelProvider for PerplexityProvider {
    type Model = PerplexityLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.create_language_model(self.default_mode, model)
    }
}

impl EmbeddingModelProvider for PerplexityProvider {
    type Model = PerplexityEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(PerplexityEmbeddingModel::new(self, model))
    }
}

/// Builder for the Perplexity provider preset.
#[derive(Debug, Default)]
pub struct PerplexityProviderBuilder {
    base_url: Option<SecretString>,
    endpoint: Option<EndpointConfig>,
    api_key: Option<SecretString>,
    api_mode: PerplexityApiMode,
    chat_dialect: Option<ChatCompletionsDialect>,
    http_transport_settings: ProviderHttpTransportSettings,
}

impl PerplexityProviderBuilder {
    /// Load `PERPLEXITY_API_KEY` from the process environment.
    pub fn from_env() -> Result<Self, PresetConfigError> {
        let api_key =
            optional_env(ENV_API_KEY)?.ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        Ok(Self::default().with_api_key(api_key))
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(SecretString::from(api_key.into()));
        self
    }

    /// Replace the default endpoint with a caller-controlled base URL.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(SecretString::from(base_url.into()));
        self.endpoint = None;
        self
    }

    /// Replace the default endpoint with an explicit [`EndpointConfig`]
    /// (for example LAN, Docker, Tailscale, or internal HTTPS gateways).
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.endpoint = Some(endpoint);
        self.base_url = None;
        self
    }

    /// Select the default Perplexity language API mode (`PerplexityApiMode::Agent` by default).
    pub fn with_api_mode(mut self, mode: PerplexityApiMode) -> Self {
        self.api_mode = mode;
        self
    }

    /// Override the Chat Completions compatibility dialect used by [`PerplexityApiMode::Sonar`].
    pub fn with_chat_dialect(mut self, dialect: ChatCompletionsDialect) -> Self {
        self.chat_dialect = Some(dialect);
        self
    }

    /// Apply settings to the provider's shared HTTP transport.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    /// Validate credentials and construct the provider without a network call.
    pub fn build(self) -> Result<PerplexityProvider, PresetConfigError> {
        let api_key = self
            .api_key
            .filter(|key| !key.expose_secret().trim().is_empty())
            .ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        let endpoint = match self.endpoint {
            Some(endpoint) => endpoint,
            None => {
                let base_url = self
                    .base_url
                    .as_ref()
                    .map_or(DEFAULT_BASE_URL, ExposeSecret::expose_secret);
                EndpointConfig::public_or_loopback(base_url)?
            }
        };
        let profile = instance_profile(
            "perplexity",
            endpoint,
            OpenAiCompatibleApiMode::ChatCompletions,
        )?
        .with_tool_suppression(false)
        .with_chat_codec_policy(Arc::new(codec::PerplexityChatCodec));
        let profile = match self.chat_dialect {
            Some(dialect) => profile.with_chat_dialect(dialect),
            None => profile,
        };
        let credential = OpenAiCompatibleCredential::api_key(api_key.expose_secret());
        let inner = OpenAiCompatibleProvider::builder(profile, credential)
            .with_http_transport_settings(self.http_transport_settings)
            .with_chat_target("v1/sonar")
            .build()?;
        let base = inner.profile().recommended_scope();
        let agent_scope = family_scope(base, agent::AGENT_PROTOCOL_ID, agent::AGENT_API_MODE_ID);
        let embedding_scope = family_scope(
            base,
            embedding::EMBEDDING_PROTOCOL_ID,
            embedding::EMBEDDING_API_MODE_ID,
        );
        Ok(PerplexityProvider {
            inner,
            default_mode: self.api_mode,
            agent_scope,
            embedding_scope,
        })
    }
}
