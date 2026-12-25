//! Azure OpenAI deployments on resource v1 and legacy deployment endpoints.
//!
//! Verified on 2026-12-07 against the [v1 lifecycle], [Responses guide], [v1 media reference],
//! [legacy media reference], and [legacy speech quickstart]. Deployments determine which
//! models and controls the Azure endpoint can serve.
//!
//! [v1 lifecycle]: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle
//! [Responses guide]: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/responses
//! [v1 media reference]: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference-preview-latest
//! [legacy media reference]: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference
//! [legacy speech quickstart]: https://learn.microsoft.com/azure/ai-services/openai/text-to-speech-quickstart?tabs=command-line%2Capi-key

use std::{fmt, sync::Arc};

use async_trait::async_trait;
use http::header::{HeaderName, HeaderValue};
use jiff::civil::Date;
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{
    EmbeddingModelProvider, Error, ErrorContext, ImageModelProvider, LanguageModelProvider,
    ModelFamily, ModelId, ModelLookupError, Provider, ProviderId, ProviderRegistration,
    ProviderScope, SpeechModelProvider, StructuredOutputSchemaRules, TranscriptionModelProvider,
};
use siumai_protocol_openai::{
    chat_completions::ChatCompletionsDialect, embedding as embedding_wire, image, speech,
    transcription,
};
use siumai_transport::{
    AuthApplier, AuthContext, AuthRefresh, CredentialPatch, EndpointConfig, EndpointError,
    ProviderHttpTransportSettings,
};
use url::Url;

use crate::openai_compatible::{instance_profile, instance_replay_domain};
use crate::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource,
    OpenAiCompatibleApiMode, OpenAiCompatibleConfigError, OpenAiCompatibleCredential,
    OpenAiCompatibleLanguageModel, OpenAiCompatibleProfile, OpenAiCompatibleProvider,
};
use siumai_compat_core::configured::language_registration;

use super::{PresetConfigError, native::family_scope, optional_env};

/// Environment variable containing the Azure OpenAI API key.
pub const ENV_API_KEY: &str = "AZURE_OPENAI_API_KEY";
/// Environment variable declaring the caller's Azure OpenAI resource endpoint.
pub const ENV_ENDPOINT: &str = "AZURE_OPENAI_ENDPOINT";
const LEGACY_API_VERSION: &str = "2024-10-21";
const MIN_DEPLOYMENT_SPEECH_API_DATE: Date = Date::constant(2025, 4, 1);

mod embedding;
mod media;
pub use embedding::AzureOpenAiEmbeddingModel;
pub use media::{AzureOpenAiImageModel, AzureOpenAiSpeechModel, AzureOpenAiTranscriptionModel};

/// Dynamic Microsoft Entra ID / bearer token supplier for Azure OpenAI.
///
/// Implementations are wrapped in a refreshing bearer authenticator (`supports_refresh() == true`)
/// so expired tokens and `401` rejections automatically trigger a single-flight refresh.
#[async_trait]
pub trait AzureTokenProvider: Send + Sync {
    async fn acquire_token(
        &self,
        request: CredentialRequest,
    ) -> Result<BearerCredential, CredentialSourceError>;
}

struct AzureTokenAdapter(Arc<dyn AzureTokenProvider>);

#[async_trait]
impl DynamicCredentialSource for AzureTokenAdapter {
    async fn load(
        &self,
        request: CredentialRequest,
    ) -> Result<BearerCredential, CredentialSourceError> {
        self.0.acquire_token(request).await
    }
}

/// Authentication mechanism for Azure OpenAI endpoints.
#[derive(Clone)]
pub enum AzureCredential {
    /// Static `api-key` header authentication.
    ApiKey(SecretString),
    /// Static Microsoft Entra ID / bearer token sent in `Authorization: Bearer ...`.
    BearerToken(BearerCredential),
    /// Refreshable Microsoft Entra ID token provider with automatic 401 refresh support.
    TokenProvider(Arc<dyn AzureTokenProvider>),
}

impl AzureCredential {
    /// Authenticate with a static Azure OpenAI `api-key` header.
    pub fn api_key(api_key: impl Into<String>) -> Self {
        Self::ApiKey(SecretString::from(api_key.into()))
    }

    /// Authenticate with a static Microsoft Entra ID / bearer access token.
    pub fn bearer_token(token: impl Into<String>) -> Self {
        Self::BearerToken(BearerCredential::new(token))
    }

    /// Authenticate with a static [`BearerCredential`] (optionally carrying an expiry timestamp).
    pub fn bearer_credential(credential: BearerCredential) -> Self {
        Self::BearerToken(credential)
    }

    /// Authenticate with a dynamic Microsoft Entra ID token provider supporting refresh on `401`.
    pub fn token_provider(provider: Arc<dyn AzureTokenProvider>) -> Self {
        Self::TokenProvider(provider)
    }

    fn into_auth(self) -> Result<Arc<dyn AuthApplier>, PresetConfigError> {
        match self {
            Self::ApiKey(key) => {
                let key = key.expose_secret();
                if key.trim().is_empty()
                    || key.len() > siumai_compat_core::auth::MAX_CREDENTIAL_BYTES
                {
                    return Err(PresetConfigError::InvalidAzureApiKey);
                }
                let key = HeaderValue::from_str(key)
                    .map_err(|_| PresetConfigError::InvalidAzureApiKey)?;
                let patch =
                    CredentialPatch::new().try_insert(HeaderName::from_static("api-key"), key)?;
                Ok(Arc::new(AzureApiKeyAuth(patch)))
            }
            Self::BearerToken(credential) => {
                let compat = OpenAiCompatibleCredential::Static(credential);
                compat
                    .validate_static()
                    .map_err(OpenAiCompatibleConfigError::from)?;
                Ok(compat.into_auth())
            }
            Self::TokenProvider(provider) => {
                let compat =
                    OpenAiCompatibleCredential::dynamic(Arc::new(AzureTokenAdapter(provider)));
                Ok(compat.into_auth())
            }
        }
    }
}

impl fmt::Debug for AzureCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("AzureCredential")
            .field(&match self {
                Self::ApiKey(_) => "ApiKey([REDACTED])",
                Self::BearerToken(_) => "BearerToken([REDACTED])",
                Self::TokenProvider(_) => "TokenProvider",
            })
            .finish()
    }
}

/// Endpoint input accepted by [`AzureOpenAiProviderBuilder::with_endpoint`].
///
/// Accepts either a URL string (resource origin, `/openai/v1`, or `/openai/deployments/{name}`,
/// validated with [`EndpointConfig::public_or_loopback`]) or an explicit [`EndpointConfig`]
/// preserving custom network policies such as LAN, Docker, Tailscale, or internal HTTPS gateways.
pub struct AzureEndpoint(AzureEndpointKind);

enum AzureEndpointKind {
    Url(SecretString),
    Config(EndpointConfig),
}

impl fmt::Debug for AzureEndpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            AzureEndpointKind::Url(_) => formatter
                .debug_tuple("AzureEndpoint::Url")
                .field(&"[REDACTED]")
                .finish(),
            AzureEndpointKind::Config(config) => formatter
                .debug_tuple("AzureEndpoint::Config")
                .field(config)
                .finish(),
        }
    }
}

impl From<String> for AzureEndpoint {
    fn from(value: String) -> Self {
        Self(AzureEndpointKind::Url(SecretString::from(value)))
    }
}

impl From<&str> for AzureEndpoint {
    fn from(value: &str) -> Self {
        Self(AzureEndpointKind::Url(SecretString::from(value.to_owned())))
    }
}

impl From<&String> for AzureEndpoint {
    fn from(value: &String) -> Self {
        Self(AzureEndpointKind::Url(SecretString::from(value.clone())))
    }
}

impl From<EndpointConfig> for AzureEndpoint {
    fn from(config: EndpointConfig) -> Self {
        Self(AzureEndpointKind::Config(config))
    }
}

/// Azure OpenAI provider. Use the Azure deployment name as the model ID.
#[derive(Clone)]
pub struct AzureOpenAiProvider {
    inner: OpenAiCompatibleProvider,
    fixed_deployment: Option<String>,
    supports_speech: bool,
    embedding_scope: Arc<ProviderScope>,
    image_scope: Arc<ProviderScope>,
    speech_scope: Arc<ProviderScope>,
    transcription_scope: Arc<ProviderScope>,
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

    /// Select Chat Completions or Responses for the specified deployment.
    /// Responses requires a resource origin or an `/openai/v1` base URL.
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

    /// Create an image generation handle for an Azure deployment.
    pub fn image_model(
        &self,
        model: impl Into<String>,
    ) -> Result<AzureOpenAiImageModel, ModelLookupError> {
        ImageModelProvider::image_model(self, ModelId::new(model.into())?)
    }

    /// Create a speech synthesis handle for an Azure deployment.
    /// Deployment-scoped speech requires an API version that exposes speech, such as `2025-04-01-preview`.
    pub fn speech_model(
        &self,
        model: impl Into<String>,
    ) -> Result<AzureOpenAiSpeechModel, ModelLookupError> {
        SpeechModelProvider::speech_model(self, ModelId::new(model.into())?)
    }

    /// Create an audio transcription handle for an Azure deployment.
    pub fn transcription_model(
        &self,
        model: impl Into<String>,
    ) -> Result<AzureOpenAiTranscriptionModel, ModelLookupError> {
        TranscriptionModelProvider::transcription_model(self, ModelId::new(model.into())?)
    }

    /// Register the model families exposed by the configured Azure endpoint.
    /// Language lookup defaults to Chat Completions.
    /// Factories apply the same endpoint and deployment checks as direct lookup.
    pub fn registration(&self) -> ProviderRegistration {
        let language = self.clone();
        let embedding = self.clone();
        let image = self.clone();
        let transcription = self.clone();
        let chat_scope = self
            .inner
            .profile()
            .scope_arc(OpenAiCompatibleApiMode::ChatCompletions)
            .expect("Azure OpenAI always exposes Chat Completions");
        let registration = language_registration(chat_scope, move |model| {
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
        .expect("Azure OpenAI family scopes share one provider identity")
        .bind_image(
            self.image_scope.clone(),
            Arc::new(move |model| Ok(Arc::new(ImageModelProvider::image_model(&image, model)?))),
        )
        .expect("Azure OpenAI family scopes share one provider identity")
        .bind_transcription(
            self.transcription_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(TranscriptionModelProvider::transcription_model(
                    &transcription,
                    model,
                )?))
            }),
        )
        .expect("Azure OpenAI family scopes share one provider identity");
        if !self.supports_speech {
            return registration;
        }
        let speech = self.clone();
        registration
            .bind_speech(
                self.speech_scope.clone(),
                Arc::new(move |model| {
                    Ok(Arc::new(SpeechModelProvider::speech_model(&speech, model)?))
                }),
            )
            .expect("Azure OpenAI family scopes share one provider identity")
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

/// Only resource v1 endpoints expose a resource-wide model catalog (`GET /openai/v1/models`).
///
/// Returned model IDs reflect the Azure resource's catalog inventory and do not provide
/// a mapping to host-configured deployment names used for inference calls.
#[async_trait::async_trait]
impl siumai_core::RemoteModelCatalog for AzureOpenAiProvider {
    async fn list_models_page(
        &self,
        request: siumai_core::ModelListRequest,
        options: siumai_core::CallOptions,
    ) -> Result<siumai_core::ModelListPage, Error> {
        if self.fixed_deployment.is_some() {
            request.validate()?;
            return Err(Error::unsupported(
                "Azure OpenAI deployment endpoints do not support model listing",
            ));
        }
        self.inner.list_models_page(request, options).await
    }
}

impl LanguageModelProvider for AzureOpenAiProvider {
    type Model = OpenAiCompatibleLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.validate_deployment(&model)?;
        self.inner
            .create_language_model(OpenAiCompatibleApiMode::ChatCompletions, model)
    }
}

impl EmbeddingModelProvider for AzureOpenAiProvider {
    type Model = AzureOpenAiEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.validate_deployment(&model)?;
        Ok(AzureOpenAiEmbeddingModel::new(self, model))
    }
}

impl ImageModelProvider for AzureOpenAiProvider {
    type Model = AzureOpenAiImageModel;

    fn image_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.validate_deployment(&model)?;
        Ok(AzureOpenAiImageModel::new(self, model))
    }
}

impl SpeechModelProvider for AzureOpenAiProvider {
    type Model = AzureOpenAiSpeechModel;

    fn speech_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.validate_deployment(&model)?;
        if !self.supports_speech {
            return Err(ModelLookupError::UnsupportedFamily {
                provider: self.provider_id().clone(),
                family: ModelFamily::Speech,
            });
        }
        Ok(AzureOpenAiSpeechModel::new(self, model))
    }
}

impl TranscriptionModelProvider for AzureOpenAiProvider {
    type Model = AzureOpenAiTranscriptionModel;

    fn transcription_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.validate_deployment(&model)?;
        Ok(AzureOpenAiTranscriptionModel::new(self, model))
    }
}

/// Builder for one Azure OpenAI resource or an explicit deployment base URL.
#[derive(Debug, Default)]
pub struct AzureOpenAiProviderBuilder {
    endpoint: Option<AzureEndpoint>,
    credential: Option<AzureCredential>,
    chat_dialect: Option<ChatCompletionsDialect>,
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

    /// Accept a resource origin, `/openai/v1` base, `/openai/deployments/{deployment}` URL string,
    /// or an explicit [`EndpointConfig`] (preserving custom network grants such as LAN or Tailscale).
    /// A deployment base defaults to `api-version=2024-10-21` when the query omits it.
    pub fn with_endpoint(mut self, endpoint: impl Into<AzureEndpoint>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.credential = Some(AzureCredential::api_key(api_key));
        self
    }

    /// Authenticate with an explicit [`AzureCredential`] (API key, bearer token, or Entra ID provider).
    pub fn with_credential(mut self, credential: AzureCredential) -> Self {
        self.credential = Some(credential);
        self
    }

    /// Authenticate with a static Microsoft Entra ID / bearer access token.
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.credential = Some(AzureCredential::bearer_token(token));
        self
    }

    /// Authenticate with a dynamic Microsoft Entra ID token provider supporting refresh on `401`.
    pub fn with_token_provider(mut self, provider: Arc<dyn AzureTokenProvider>) -> Self {
        self.credential = Some(AzureCredential::token_provider(provider));
        self
    }

    /// Override the Chat Completions compatibility dialect for this Azure provider.
    pub fn with_chat_dialect(mut self, dialect: ChatCompletionsDialect) -> Self {
        self.chat_dialect = Some(dialect);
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
        let credential = self
            .credential
            .ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        let auth = credential.into_auth()?;
        let (url, fixed_deployment, endpoint) = match endpoint.0 {
            AzureEndpointKind::Url(raw) => {
                let (url, fixed_deployment) = azure_base_url(raw.expose_secret())?;
                let config = EndpointConfig::public_or_loopback(url.as_str())?;
                (url, fixed_deployment, config)
            }
            AzureEndpointKind::Config(config) => {
                let policy = config.policy();
                let (url, fixed_deployment) = azure_base_url(config.expose_base_url().as_str())?;
                let normalized = EndpointConfig::new(url.as_str(), policy)?;
                (url, fixed_deployment, normalized)
            }
        };
        let supports_speech = fixed_deployment.is_none() || deployment_supports_speech(&url);
        let dialect = self
            .chat_dialect
            .unwrap_or_else(ChatCompletionsDialect::openai_compatible);
        let profile = if fixed_deployment.is_some() {
            instance_profile(
                "azure-openai",
                endpoint,
                OpenAiCompatibleApiMode::ChatCompletions,
            )?
            .with_chat_dialect(dialect)
        } else {
            OpenAiCompatibleProfile::custom_chat_and_responses(
                ProviderId::new("azure-openai").map_err(OpenAiCompatibleConfigError::from)?,
                endpoint,
                instance_replay_domain()?,
                dialect,
            )?
        }
        .with_tool_suppression(true)
        .with_structured_output_schema_rules(StructuredOutputSchemaRules::strict_object());
        let base = profile.recommended_scope();
        let embedding_scope = family_scope(
            base,
            embedding_wire::PROTOCOL_ID,
            embedding_wire::API_MODE_ID,
        );
        let image_scope = family_scope(base, image::PROTOCOL_ID, image::API_MODE_ID);
        let speech_scope = family_scope(base, speech::PROTOCOL_ID, speech::API_MODE_ID);
        let transcription_scope =
            family_scope(base, transcription::PROTOCOL_ID, transcription::API_MODE_ID);
        let inner = OpenAiCompatibleProvider::builder_with_auth(profile, auth)
            .with_http_transport_settings(self.http_transport_settings)
            .build()?;
        Ok(AzureOpenAiProvider {
            inner,
            fixed_deployment,
            supports_speech,
            embedding_scope,
            image_scope,
            speech_scope,
            transcription_scope,
        })
    }
}

fn deployment_supports_speech(url: &Url) -> bool {
    let mut versions = url.query_pairs().filter(|(name, _)| name == "api-version");
    let Some((_, version)) = versions.next() else {
        return false;
    };
    if versions.next().is_some() {
        return false;
    }
    is_supported_speech_api_version(version.as_ref())
}

fn is_supported_speech_api_version(version: &str) -> bool {
    if version.len() < 10 || !version.is_ascii() {
        return false;
    }
    let (date_part, suffix) = version.split_at(10);
    let date_bytes = date_part.as_bytes();
    if !(date_bytes[0..4].iter().all(u8::is_ascii_digit)
        && date_bytes[4] == b'-'
        && date_bytes[5..7].iter().all(u8::is_ascii_digit)
        && date_bytes[7] == b'-'
        && date_bytes[8..10].iter().all(u8::is_ascii_digit))
    {
        return false;
    }
    if !suffix.is_empty() {
        let Some(rest) = suffix.strip_prefix('-') else {
            return false;
        };
        if rest.is_empty()
            || !rest
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_'))
        {
            return false;
        }
    }
    Date::strptime("%Y-%m-%d", date_part).is_ok_and(|date| date >= MIN_DEPLOYMENT_SPEECH_API_DATE)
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
