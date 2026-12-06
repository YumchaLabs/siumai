//! Azure OpenAI v1 and deployment-scoped Chat Completions preset.

use std::{fmt, sync::Arc};

use async_trait::async_trait;
use http::header::{HeaderName, HeaderValue};
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{
    ApiModeId, EmbeddingModel, EmbeddingModelProvider, Error, ErrorContext, LanguageModel,
    LanguageModelProvider, ModelId, ModelLookupError, ProtocolId, Provider, ProviderId,
    ProviderRegistration, ProviderScope,
};
use siumai_protocol_openai::embedding::{API_MODE_ID, PROTOCOL_ID};
use siumai_transport::{
    AuthApplier, AuthContext, AuthRefresh, CredentialPatch, EndpointError,
    ProviderHttpTransportSettings,
};
use url::Url;

use crate::openai_compatible::{endpoint_for_url, instance_profile};
use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleLanguageModel, OpenAiCompatibleProvider};

use super::{PresetConfigError, optional_env};

/// Environment variable containing the Azure OpenAI API key.
pub const ENV_API_KEY: &str = "AZURE_OPENAI_API_KEY";
/// Environment variable declaring the caller's Azure OpenAI resource endpoint.
pub const ENV_ENDPOINT: &str = "AZURE_OPENAI_ENDPOINT";
const LEGACY_API_VERSION: &str = "2024-10-21";
const MAX_API_KEY_BYTES: usize = 16 * 1024;

mod embedding;
pub use embedding::AzureOpenAiEmbeddingModel;

/// Azure OpenAI provider. Use the Azure deployment name as the model ID.
#[derive(Clone)]
pub struct AzureOpenAiProvider {
    inner: OpenAiCompatibleProvider,
    fixed_deployment: Option<String>,
    embedding_scope: Arc<ProviderScope>,
}

impl AzureOpenAiProvider {
    pub const ENV_API_KEY: &str = ENV_API_KEY;
    pub const ENV_ENDPOINT: &str = ENV_ENDPOINT;

    pub fn builder() -> AzureOpenAiProviderBuilder {
        AzureOpenAiProviderBuilder::default()
    }

    pub fn from_env() -> Result<Self, PresetConfigError> {
        AzureOpenAiProviderBuilder::from_env()?.build()
    }

    /// Create a Chat Completions handle for an Azure deployment.
    pub fn language_model(
        &self,
        model: impl Into<String>,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        LanguageModelProvider::language_model(self, ModelId::new(model.into())?)
    }

    /// Select a language mode exposed by this preset for the specified deployment.
    pub fn language_model_with_mode(
        &self,
        mode: OpenAiCompatibleApiMode,
        model: impl Into<String>,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        self.validate_deployment(&model)?;
        self.inner.create_language_model(mode, model)
    }

    /// Create a text embedding handle for an Azure deployment.
    pub fn embedding_model(
        &self,
        model: impl Into<String>,
    ) -> Result<AzureOpenAiEmbeddingModel, ModelLookupError> {
        EmbeddingModelProvider::embedding_model(self, ModelId::new(model.into())?)
    }

    /// Register language and embedding factories with the same deployment checks as direct lookup.
    pub fn registration(&self) -> ProviderRegistration {
        let language = self.clone();
        let embedding = self.clone();
        ProviderRegistration::from_language(
            self.inner.profile().recommended_scope().clone(),
            Arc::new(move |model| {
                Ok(
                    Arc::new(LanguageModelProvider::language_model(&language, model)?)
                        as Arc<dyn LanguageModel>,
                )
            }),
        )
        .bind_embedding(
            self.embedding_scope.clone(),
            Arc::new(move |model| {
                Ok(
                    Arc::new(EmbeddingModelProvider::embedding_model(&embedding, model)?)
                        as Arc<dyn EmbeddingModel>,
                )
            }),
        )
        .expect("Azure OpenAI embedding and language share a provider identity")
    }

    fn validate_deployment(&self, model: &ModelId) -> Result<(), ModelLookupError> {
        if self
            .fixed_deployment
            .as_deref()
            .is_some_and(|deployment| deployment != model.as_str())
        {
            return Err(ModelLookupError::Construction {
                source: Error::invalid_input(
                    "model ID must match the deployment in the Azure OpenAI endpoint",
                )
                .with_context(ErrorContext {
                    provider: Some(self.provider_id().clone()),
                    model: Some(model.clone()),
                    ..ErrorContext::default()
                }),
            });
        }
        Ok(())
    }

    /// Use a caller-supplied key with the endpoint from `AZURE_OPENAI_ENDPOINT`.
    pub fn with_api_key(api_key: impl Into<String>) -> Result<Self, PresetConfigError> {
        let endpoint =
            optional_env(ENV_ENDPOINT)?.ok_or(PresetConfigError::MissingSetting(ENV_ENDPOINT))?;
        Self::builder()
            .with_endpoint(endpoint)
            .with_api_key(api_key)
            .build()
    }
}

impl fmt::Debug for AzureOpenAiProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AzureOpenAiProvider")
            .field("inner", &self.inner)
            .field("has_fixed_deployment", &self.fixed_deployment.is_some())
            .finish()
    }
}

impl Provider for AzureOpenAiProvider {
    fn provider_id(&self) -> &ProviderId {
        self.inner.provider_id()
    }
}

impl LanguageModelProvider for AzureOpenAiProvider {
    type Model = OpenAiCompatibleLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.validate_deployment(&model)?;
        self.inner.language_model(model)
    }
}

impl EmbeddingModelProvider for AzureOpenAiProvider {
    type Model = AzureOpenAiEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.validate_deployment(&model)?;
        Ok(AzureOpenAiEmbeddingModel::new(self, model))
    }
}

/// Builder for one Azure OpenAI resource or an explicit deployment base URL.
#[derive(Debug, Default)]
pub struct AzureOpenAiProviderBuilder {
    endpoint: Option<SecretString>,
    api_key: Option<SecretString>,
    http_transport_settings: ProviderHttpTransportSettings,
}

impl AzureOpenAiProviderBuilder {
    /// Load `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` from the environment.
    pub fn from_env() -> Result<Self, PresetConfigError> {
        let endpoint =
            optional_env(ENV_ENDPOINT)?.ok_or(PresetConfigError::MissingSetting(ENV_ENDPOINT))?;
        let key =
            optional_env(ENV_API_KEY)?.ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        Ok(Self::default().with_endpoint(endpoint).with_api_key(key))
    }

    /// Accept the resource origin, a full `/openai/v1` base, or `/openai/deployments/{deployment}`.
    /// A deployment base defaults to `api-version=2024-10-21` when the query omits it.
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(SecretString::from(endpoint.into()));
        self
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(SecretString::from(api_key.into()));
        self
    }

    /// Apply settings to the provider's shared stateless HTTP transport.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    /// Validate the Azure endpoint and credentials before any request is sent.
    pub fn build(self) -> Result<AzureOpenAiProvider, PresetConfigError> {
        let endpoint = self
            .endpoint
            .ok_or(PresetConfigError::MissingSetting(ENV_ENDPOINT))?;
        let key = self
            .api_key
            .ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        let key = key.expose_secret();
        if key.trim().is_empty() || key.len() > MAX_API_KEY_BYTES {
            return Err(PresetConfigError::InvalidAzureApiKey);
        }
        let key = HeaderValue::from_str(key).map_err(|_| PresetConfigError::InvalidAzureApiKey)?;
        let patch = CredentialPatch::new().try_insert(HeaderName::from_static("api-key"), key)?;
        let (url, fixed_deployment) = azure_base_url(endpoint.expose_secret())?;
        let profile = instance_profile(
            "azure-openai",
            endpoint_for_url(url.as_str())?,
            OpenAiCompatibleApiMode::ChatCompletions,
        )?
        .with_tool_suppression(true);
        let embedding_scope = Arc::new(
            profile
                .recommended_scope()
                .as_ref()
                .clone()
                .with_protocol(ProtocolId::new(PROTOCOL_ID).expect("static protocol ID"))
                .with_api_mode(ApiModeId::new(API_MODE_ID).expect("static API mode ID")),
        );
        let inner =
            OpenAiCompatibleProvider::builder_with_auth(profile, Arc::new(AzureApiKeyAuth(patch)))
                .with_http_transport_settings(self.http_transport_settings)
                .build()?;
        Ok(AzureOpenAiProvider {
            inner,
            fixed_deployment,
            embedding_scope,
        })
    }
}

fn azure_base_url(endpoint: &str) -> Result<(Url, Option<String>), PresetConfigError> {
    let mut url = Url::parse(endpoint).map_err(|_| EndpointError::InvalidUrl)?;
    let path = url.path().trim_end_matches('/');
    let deployment = match path {
        "" | "/openai" => {
            url.set_path("/openai/v1");
            None
        }
        "/openai/v1" => None,
        _ => {
            let deployment = path
                .strip_prefix("/openai/deployments/")
                .filter(|deployment| !deployment.is_empty() && !deployment.contains('/'))
                .and_then(decode_deployment_segment)
                .ok_or(PresetConfigError::InvalidAzureEndpoint)?;
            if !url.query_pairs().any(|(name, _)| name == "api-version") {
                url.query_pairs_mut()
                    .append_pair("api-version", LEGACY_API_VERSION);
            }
            Some(deployment)
        }
    };
    Ok((url, deployment))
}

fn decode_deployment_segment(segment: &str) -> Option<String> {
    let mut bytes = segment.bytes();
    let mut decoded = Vec::with_capacity(segment.len());
    while let Some(byte) = bytes.next() {
        let byte = if byte == b'%' {
            let high = char::from(bytes.next()?).to_digit(16)? as u8;
            let low = char::from(bytes.next()?).to_digit(16)? as u8;
            (high << 4) | low
        } else {
            byte
        };
        decoded.push(byte);
    }
    let deployment = String::from_utf8(decoded).ok()?;
    (!deployment
        .chars()
        .any(|ch| matches!(ch, '/' | '\\') || ch.is_control()))
    .then_some(deployment)
}

struct AzureApiKeyAuth(CredentialPatch);

#[async_trait]
impl AuthApplier for AzureApiKeyAuth {
    async fn apply(
        &self,
        _context: AuthContext<'_>,
        _refresh: AuthRefresh,
    ) -> Result<CredentialPatch, siumai_core::Error> {
        Ok(self.0.clone())
    }
}
