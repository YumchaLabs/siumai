//! Perplexity Agent API (`POST /v1/agent`) and quantized embeddings (`POST /v1/embeddings`).
//!
//! [Agent API]: https://docs.perplexity.ai/docs/agent-api/overview

use std::sync::Arc;

use async_trait::async_trait;
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{
    CallOptions, EmbeddingModelProvider, Error, LanguageModel, LanguageModelProvider,
    LanguageRequest, LanguageResponse, LanguageStream, Model, ModelDescriptor, ModelId,
    ModelLookupError, Provider, ProviderId, ProviderRegistration, ProviderScope,
    StructuredOutputSchemaRules,
};
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings};

use crate::openai_compatible::instance_profile;
use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProvider};
use siumai_compat_core::configured::language_registration;

use super::native::family_scope;
use super::{PresetConfigError, optional_env};

mod agent;
mod embedding;
mod options;

pub use embedding::{
    PerplexityEmbeddingEncodingFormat, PerplexityEmbeddingModel, PerplexityEmbeddingOptions,
};
pub use options::{PerplexityAgentOptions, PerplexityAgentReasoning};

/// Default Perplexity API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.perplexity.ai";
/// Environment variable containing the Perplexity API key.
pub const ENV_API_KEY: &str = "PERPLEXITY_API_KEY";

/// Lightweight Perplexity Agent API (`POST /v1/agent`) language model handle.
#[derive(Clone, Debug)]
pub struct PerplexityLanguageModel(agent::PerplexityAgentModel);

impl Model for PerplexityLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.0.descriptor()
    }
}

#[async_trait]
impl LanguageModel for PerplexityLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        self.0.supports_tool_suppression()
    }

    fn structured_output_schema_rules(&self) -> StructuredOutputSchemaRules {
        self.0.structured_output_schema_rules()
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        self.0.generate(request, options).await
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        self.0.stream(request, options).await
    }
}

/// Perplexity provider supporting the Agent API (`/v1/agent`) and quantized text embeddings
/// (`/v1/embeddings`).
#[derive(Clone, Debug)]
pub struct PerplexityProvider {
    inner: OpenAiCompatibleProvider,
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

    /// Create a Perplexity Agent API (`POST /v1/agent`) language model handle.
    pub fn language_model(
        &self,
        model_id: impl Into<String>,
    ) -> Result<PerplexityLanguageModel, ModelLookupError> {
        let model = ModelId::new(model_id.into())?;
        Ok(self.create_language_model(model))
    }

    /// Create a Perplexity Agent API (`POST /v1/agent`) model handle.
    pub fn agent(
        &self,
        model_id: impl Into<String>,
    ) -> Result<PerplexityLanguageModel, ModelLookupError> {
        self.language_model(model_id)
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

    /// Capture Perplexity's Agent API language and embedding bindings for Registry.
    pub fn registration(&self) -> ProviderRegistration {
        let language = self.clone();
        let embedding = self.clone();
        language_registration(self.agent_scope.clone(), move |model| {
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

    fn create_language_model(&self, model: ModelId) -> PerplexityLanguageModel {
        PerplexityLanguageModel(agent::PerplexityAgentModel::new(self, model))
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
        Ok(self.create_language_model(model))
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
        )?;
        let credential = OpenAiCompatibleCredential::api_key(api_key.expose_secret());
        let inner = OpenAiCompatibleProvider::builder(profile, credential)
            .with_http_transport_settings(self.http_transport_settings)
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
            agent_scope,
            embedding_scope,
        })
    }
}
