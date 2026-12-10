use std::env::{self, VarError};
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use rand::{TryRng, rngs::SysRng};
use secrecy::SecretString;
use siumai_core::{
    EmbeddingModelProvider, Error as CallError, ErrorKind, ImageModelProvider, InvalidId,
    LanguageModelProvider, ModelDescriptor, ModelFamily, ModelId, ModelLookupError, Provider,
    ProviderId, ProviderInstanceId, ProviderOptionError, ProviderOptions, ProviderProfile,
    ProviderRegistration, ProviderScope, ReplayDomain, ReplayDomainId, VideoModelProvider,
};
use siumai_transport::{
    AuthApplier, EndpointConfig, ProviderHttpTransportSettings, ProviderTransport,
    TransportConfigError,
};
use thiserror::Error;

use crate::GeminiGenerateContentOptions;
use crate::veo::{GeminiVideoModel, VeoApi};

use super::auth::{
    VertexGeminiAccessToken, VertexGeminiCredential, VertexGeminiCredentialError,
    VertexGeminiTokenSource,
};
use super::embedding::VertexGeminiEmbeddingModel;
use super::endpoint::{
    VertexGeminiEndpointError, express_endpoint, standard_endpoint, validate_model_id,
};
use super::image::VertexGeminiImageModel;
use super::predict::PredictModel;
use super::profile::{
    EXPRESS_PROFILE_ID, EndpointMode, VERTEX_GEMINI_PROVIDER_ID, VertexGeminiProfile,
    VertexGeminiProfileError,
};
use super::{VertexGeminiGenerateContentOptions, VertexGeminiLanguageModel};

const VERTEX_PROJECT: &str = "GOOGLE_VERTEX_PROJECT";
const CLOUD_PROJECT: &str = "GOOGLE_CLOUD_PROJECT";
const VERTEX_LOCATION: &str = "GOOGLE_VERTEX_LOCATION";
const CLOUD_LOCATION: &str = "GOOGLE_CLOUD_LOCATION";
const ACCESS_TOKEN: &str = "GOOGLE_VERTEX_ACCESS_TOKEN";
const EXPRESS_API_KEY: &str = "GOOGLE_VERTEX_API_KEY";

/// Long-lived, cheaply cloneable native Gemini provider for Google Vertex AI.
#[derive(Clone)]
pub struct VertexGeminiProvider {
    runtime: Arc<VertexGeminiRuntime>,
}

struct VertexGeminiRuntime {
    transport: ProviderTransport,
    instance_id: ProviderInstanceId,
    profile: VertexGeminiProfile,
    generate_content_defaults: Arc<GeminiGenerateContentOptions>,
}

impl VertexGeminiProvider {
    pub fn builder() -> VertexGeminiProviderBuilder {
        VertexGeminiProviderBuilder::new()
    }

    /// Load configuration from the environment and build without network I/O.
    /// Standard mode reads the current `GOOGLE_VERTEX_ACCESS_TOKEN` when authenticating each call.
    /// See [`VertexGeminiProviderBuilder::from_env`] for variable precedence.
    pub fn from_env() -> Result<Self, VertexGeminiConfigError> {
        VertexGeminiProviderBuilder::from_env()?.build()
    }

    /// Acquire a Generate Content language model by publisher model ID.
    pub fn language(
        &self,
        model: impl Into<String>,
    ) -> Result<VertexGeminiLanguageModel, ModelLookupError> {
        self.language_model(ModelId::new(model)?)
    }

    /// Acquire a text embedding model for the Vertex `predict` contract.
    /// Calls for Gemini Embedding 2 return `Unsupported` because it requires `embedContent`.
    pub fn embedding(
        &self,
        model: impl Into<String>,
    ) -> Result<VertexGeminiEmbeddingModel, ModelLookupError> {
        self.embedding_model(ModelId::new(model)?)
    }

    /// Acquire an Imagen model for the Vertex `predict` contract.
    pub fn image(
        &self,
        model: impl Into<String>,
    ) -> Result<VertexGeminiImageModel, ModelLookupError> {
        self.image_model(ModelId::new(model)?)
    }

    /// Acquire an asynchronous Veo model on a Vertex publisher endpoint.
    pub fn video(&self, model: impl Into<String>) -> Result<GeminiVideoModel, ModelLookupError> {
        self.video_model(ModelId::new(model)?)
    }

    pub fn video_model(&self, model: ModelId) -> Result<GeminiVideoModel, ModelLookupError> {
        VideoModelProvider::video_model(self, model)
    }

    /// Build the local registration for the configured endpoint's model families.
    pub fn registration(&self) -> ProviderRegistration {
        let language = self.clone();
        let registration = ProviderRegistration::from_language(
            self.runtime.profile.language.clone(),
            Arc::new(move |model| Ok(Arc::new(language.language_model(model)?))),
        );
        let Some(scopes) = &self.runtime.profile.predict else {
            return registration;
        };
        let embedding = self.clone();
        let image = self.clone();
        let video = self.clone();
        registration
            .bind_embedding(
                scopes.embedding.clone(),
                Arc::new(move |model| Ok(Arc::new(embedding.embedding_model(model)?))),
            )
            .expect("Vertex Gemini embedding scope belongs to this provider")
            .bind_image(
                scopes.image.clone(),
                Arc::new(move |model| Ok(Arc::new(image.image_model(model)?))),
            )
            .expect("Vertex Gemini image scope belongs to this provider")
            .bind_video(
                scopes.video.clone(),
                Arc::new(move |model| Ok(Arc::new(video.video_model(model)?))),
            )
            .expect("Vertex Gemini video scope belongs to this provider")
    }

    /// Return the support evidence for the configured publisher endpoint.
    pub fn profile(&self) -> &ProviderProfile {
        &self.runtime.profile.support
    }

    pub fn endpoint(&self) -> &EndpointConfig {
        self.runtime.transport.endpoint()
    }

    fn descriptor(
        &self,
        scope: &Arc<ProviderScope>,
        model: ModelId,
        family: ModelFamily,
    ) -> Result<ModelDescriptor, ModelLookupError> {
        validate_model_id(&model)?;
        Ok(ModelDescriptor::from_scope(
            scope.clone(),
            model,
            family,
            self.runtime.instance_id.clone(),
        ))
    }

    fn predict_scopes(
        &self,
        family: ModelFamily,
    ) -> Result<&super::profile::PredictScopes, ModelLookupError> {
        self.runtime
            .profile
            .predict
            .as_ref()
            .ok_or_else(|| ModelLookupError::UnsupportedFamily {
                provider: self.provider_id().clone(),
                family,
            })
    }
}

impl Provider for VertexGeminiProvider {
    fn provider_id(&self) -> &ProviderId {
        self.profile().provider_id()
    }
}

impl LanguageModelProvider for VertexGeminiProvider {
    type Model = VertexGeminiLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        let descriptor =
            self.descriptor(&self.runtime.profile.language, model, ModelFamily::Language)?;
        Ok(VertexGeminiLanguageModel::new_vertex(
            self.runtime.transport.clone(),
            descriptor,
            self.runtime.generate_content_defaults.clone(),
        ))
    }
}

impl EmbeddingModelProvider for VertexGeminiProvider {
    type Model = VertexGeminiEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        let scopes = self.predict_scopes(ModelFamily::Embedding)?;
        let descriptor = self.descriptor(&scopes.embedding, model, ModelFamily::Embedding)?;
        Ok(VertexGeminiEmbeddingModel(PredictModel::new(
            self.runtime.transport.clone(),
            descriptor,
        )))
    }
}

impl ImageModelProvider for VertexGeminiProvider {
    type Model = VertexGeminiImageModel;

    fn image_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        let scopes = self.predict_scopes(ModelFamily::Image)?;
        let descriptor = self.descriptor(&scopes.image, model, ModelFamily::Image)?;
        Ok(VertexGeminiImageModel(PredictModel::new(
            self.runtime.transport.clone(),
            descriptor,
        )))
    }
}

impl VideoModelProvider for VertexGeminiProvider {
    type Model = GeminiVideoModel;

    fn video_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        let scopes = self.predict_scopes(ModelFamily::Video)?;
        let descriptor = self.descriptor(&scopes.video, model, ModelFamily::Video)?;
        Ok(GeminiVideoModel::new(
            self.runtime.transport.clone(),
            descriptor,
            VeoApi::Vertex,
        ))
    }
}

impl fmt::Debug for VertexGeminiProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VertexGeminiProvider")
            .field("profile", &self.profile().id())
            .finish_non_exhaustive()
    }
}

enum ConfiguredAuth {
    Credential(VertexGeminiCredential),
    Explicit(Arc<dyn AuthApplier>),
}

impl ConfiguredAuth {
    fn into_applier(
        self,
        mode: EndpointMode,
    ) -> Result<Arc<dyn AuthApplier>, VertexGeminiConfigError> {
        use VertexGeminiCredential::{AccessToken, Dynamic, ExpressApiKey};

        match (mode, self) {
            (
                EndpointMode::Standard,
                Self::Credential(credential @ (AccessToken(_) | Dynamic(_))),
            )
            | (EndpointMode::Express, Self::Credential(credential @ ExpressApiKey(_))) => {
                Ok(credential.into_auth()?)
            }
            (EndpointMode::Standard | EndpointMode::Custom, Self::Explicit(auth)) => Ok(auth),
            (EndpointMode::Custom, _) => {
                Err(VertexGeminiConfigError::CustomEndpointRequiresExplicitAuth)
            }
            _ => Err(VertexGeminiConfigError::CredentialEndpointMismatch),
        }
    }
}

enum EndpointSelection {
    Standard { project: String, location: String },
    Express,
    Custom(EndpointConfig),
}

impl EndpointSelection {
    fn resolve(
        self,
        custom_replay: Option<ReplayDomain>,
    ) -> Result<(EndpointConfig, EndpointMode, ReplayDomain), VertexGeminiConfigError> {
        let (endpoint, mode, audience, caller_scope) = match self {
            Self::Custom(endpoint) => {
                let replay = custom_replay
                    .ok_or(VertexGeminiConfigError::CustomEndpointRequiresReplayDomain)?;
                if replay.audience().is_official() {
                    return Err(VertexGeminiConfigError::ReplayAudienceMismatch);
                }
                return Ok((endpoint, EndpointMode::Custom, replay));
            }
            _ if custom_replay.is_some() => {
                return Err(VertexGeminiConfigError::ReplayAudienceMismatch);
            }
            Self::Standard { project, location } => {
                let endpoint = standard_endpoint(&project, &location)?;
                // Valid project IDs exclude underscores, and locations exclude dots.
                let project = project.replace(':', "_");
                (
                    endpoint,
                    EndpointMode::Standard,
                    VERTEX_GEMINI_PROVIDER_ID,
                    ReplayDomainId::new(format!("{project}.{location}"))?,
                )
            }
            Self::Express => (
                express_endpoint()?,
                EndpointMode::Express,
                EXPRESS_PROFILE_ID,
                express_instance_scope()?,
            ),
        };
        let replay =
            ReplayDomain::official(ReplayDomainId::new(audience)?).with_caller_scope(caller_scope);
        Ok((endpoint, mode, replay))
    }
}

fn express_instance_scope() -> Result<ReplayDomainId, VertexGeminiConfigError> {
    let mut bytes = [0; 16];
    SysRng
        .try_fill_bytes(&mut bytes)
        .map_err(VertexGeminiConfigError::ReplayIdentityUnavailable)?;
    Ok(ReplayDomainId::new(format!(
        "instance-{:032x}",
        u128::from_be_bytes(bytes)
    ))?)
}

/// Builder for one immutable Vertex Gemini runtime.
#[derive(Default)]
pub struct VertexGeminiProviderBuilder {
    auth: Option<ConfiguredAuth>,
    endpoint: Option<EndpointSelection>,
    custom_replay: Option<ReplayDomain>,
    http_transport_settings: ProviderHttpTransportSettings,
    generate_content_defaults: VertexGeminiGenerateContentOptions,
}

impl VertexGeminiProviderBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the official project-scoped publisher endpoint.
    pub fn with_project_location(
        mut self,
        project: impl Into<String>,
        location: impl Into<String>,
    ) -> Self {
        self.endpoint = Some(EndpointSelection::Standard {
            project: project.into(),
            location: location.into(),
        });
        self
    }

    /// Configure a static OAuth 2.0 bearer token for the official project endpoint.
    pub fn with_bearer_token(self, token: impl Into<SecretString>) -> Self {
        self.with_credential(VertexGeminiCredential::access_token(token))
    }

    /// Configure a request-time bearer token source for the official project endpoint.
    pub fn with_token_source(self, source: Arc<dyn VertexGeminiTokenSource>) -> Self {
        self.with_credential(VertexGeminiCredential::dynamic(source))
    }

    /// Select the official Express Mode publisher endpoint and its API key.
    pub fn with_express_api_key(self, key: impl Into<SecretString>) -> Self {
        self.with_credential(VertexGeminiCredential::express_api_key(key))
    }

    /// Select a Vertex credential. An Express Mode key also selects its publisher endpoint.
    pub fn with_credential(mut self, credential: VertexGeminiCredential) -> Self {
        if matches!(&credential, VertexGeminiCredential::ExpressApiKey(_)) {
            self.endpoint = Some(EndpointSelection::Express);
        }
        self.auth = Some(ConfiguredAuth::Credential(credential));
        self
    }

    /// Select a caller-controlled publisher base URL with its transport policy.
    /// Also supply [`Self::with_auth`] and [`Self::with_replay_domain`].
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.endpoint = Some(EndpointSelection::Custom(endpoint));
        self
    }

    /// Explicitly supply an auth applier for the project or custom endpoint.
    pub fn with_auth(mut self, auth: Arc<dyn AuthApplier>) -> Self {
        self.auth = Some(ConfiguredAuth::Explicit(auth));
        self
    }

    /// Bind custom endpoint history to a custom replay audience. Use an audience
    /// unique to the base URL and a caller scope for any account boundary it serves.
    pub fn with_replay_domain(mut self, replay_domain: ReplayDomain) -> Self {
        self.custom_replay = Some(replay_domain);
        self
    }

    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    /// Configure defaults for this provider's Generate Content calls.
    pub fn with_generate_content_defaults(
        mut self,
        defaults: VertexGeminiGenerateContentOptions,
    ) -> Self {
        self.generate_content_defaults = defaults;
        self
    }

    /// Load `GOOGLE_VERTEX_API_KEY` for Express Mode when present. Otherwise use
    /// `GOOGLE_VERTEX_ACCESS_TOKEN` with `GOOGLE_VERTEX_PROJECT` (falling back to
    /// `GOOGLE_CLOUD_PROJECT`) and `GOOGLE_VERTEX_LOCATION` (falling back to
    /// `GOOGLE_CLOUD_LOCATION`, then `global`). Standard mode validates the initial
    /// token here and reads its current value when authenticating each request.
    pub fn from_env() -> Result<Self, VertexGeminiConfigError> {
        let builder = Self::new();
        if let Some(key) = read_env(EXPRESS_API_KEY)? {
            return Ok(builder.with_express_api_key(key));
        }
        let project = read_env_with_fallback(VERTEX_PROJECT, CLOUD_PROJECT)?
            .ok_or(VertexGeminiConfigError::MissingProject)?;
        let location = read_env_with_fallback(VERTEX_LOCATION, CLOUD_LOCATION)?
            .unwrap_or_else(|| "global".to_owned());
        let credential = env_access_token_credential(|| read_env(ACCESS_TOKEN))?;
        Ok(builder
            .with_project_location(project, location)
            .with_credential(credential))
    }

    /// Validate settings and create the shared runtime without DNS or credential I/O.
    pub fn build(self) -> Result<VertexGeminiProvider, VertexGeminiConfigError> {
        ProviderOptions::typed(&self.generate_content_defaults)?;
        let endpoint = self
            .endpoint
            .ok_or(VertexGeminiConfigError::MissingProject)?;
        let (endpoint, mode, replay) = endpoint.resolve(self.custom_replay)?;
        let auth = self
            .auth
            .ok_or(VertexGeminiConfigError::MissingCredential)?
            .into_applier(mode)?;
        let profile = VertexGeminiProfile::new(mode, replay)?;
        let transport = ProviderTransport::builder(endpoint)
            .with_auth(auth)
            .with_http_transport_settings(self.http_transport_settings)
            .build()?;
        Ok(VertexGeminiProvider {
            runtime: Arc::new(VertexGeminiRuntime {
                transport,
                instance_id: ProviderInstanceId::new(),
                profile,
                generate_content_defaults: Arc::new(self.generate_content_defaults.into_shared()),
            }),
        })
    }
}

impl fmt::Debug for VertexGeminiProviderBuilder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VertexGeminiProviderBuilder")
            .field("has_auth", &self.auth.is_some())
            .field("has_endpoint", &self.endpoint.is_some())
            .finish_non_exhaustive()
    }
}

pub(super) fn env_access_token_credential(
    read_access_token: impl Fn() -> Result<Option<String>, VertexGeminiConfigError>
    + Send
    + Sync
    + 'static,
) -> Result<VertexGeminiCredential, VertexGeminiConfigError> {
    let source = EnvBearerTokenSource(read_access_token);
    source.read_token()?;
    Ok(VertexGeminiCredential::dynamic(Arc::new(source)))
}

struct EnvBearerTokenSource<F>(F);

impl<F> EnvBearerTokenSource<F>
where
    F: Fn() -> Result<Option<String>, VertexGeminiConfigError>,
{
    fn read_token(&self) -> Result<VertexGeminiAccessToken, VertexGeminiConfigError> {
        let token = (self.0)()?.ok_or(VertexGeminiConfigError::MissingAccessToken)?;
        Ok(VertexGeminiAccessToken::new(token)?)
    }
}

#[async_trait]
impl<F> VertexGeminiTokenSource for EnvBearerTokenSource<F>
where
    F: Fn() -> Result<Option<String>, VertexGeminiConfigError> + Send + Sync,
{
    async fn token(&self) -> Result<VertexGeminiAccessToken, CallError> {
        self.read_token().map_err(|source| {
            CallError::new(
                ErrorKind::Authentication,
                "could not read GOOGLE_VERTEX_ACCESS_TOKEN",
            )
            .with_source(source)
        })
    }
}

fn read_env(name: &'static str) -> Result<Option<String>, VertexGeminiConfigError> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(VarError::NotPresent) => Ok(None),
        Err(VarError::NotUnicode(_)) => {
            Err(VertexGeminiConfigError::InvalidEnvironmentVariable(name))
        }
    }
}

fn read_env_with_fallback(
    primary: &'static str,
    fallback: &'static str,
) -> Result<Option<String>, VertexGeminiConfigError> {
    match read_env(primary)? {
        Some(value) => Ok(Some(value)),
        None => read_env(fallback),
    }
}

/// Sanitized errors returned by the Vertex Gemini provider builder.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VertexGeminiConfigError {
    #[error(
        "Vertex standard mode requires a project (GOOGLE_VERTEX_PROJECT or GOOGLE_CLOUD_PROJECT)"
    )]
    MissingProject,
    #[error("GOOGLE_VERTEX_ACCESS_TOKEN must be set for standard mode environment configuration")]
    MissingAccessToken,
    #[error("Vertex Gemini requires an explicit credential")]
    MissingCredential,
    #[error("{0} must contain valid Unicode")]
    InvalidEnvironmentVariable(&'static str),
    #[error("invalid Vertex Gemini endpoint: {0}")]
    Endpoint(#[from] VertexGeminiEndpointError),
    #[error("invalid Vertex Gemini credential: {0}")]
    Credential(#[from] VertexGeminiCredentialError),
    #[error("the selected credential does not match the Vertex Gemini endpoint mode")]
    CredentialEndpointMismatch,
    #[error("custom Vertex endpoints require an explicit AuthApplier")]
    CustomEndpointRequiresExplicitAuth,
    #[error("custom Vertex endpoints require an explicit non-secret replay domain")]
    CustomEndpointRequiresReplayDomain,
    #[error("a caller-supplied replay domain must have a custom audience and a custom endpoint")]
    ReplayAudienceMismatch,
    #[error("invalid Vertex Gemini replay identity: {0}")]
    ReplayIdentity(#[from] InvalidId),
    #[error("could not generate an Express Mode instance replay identity")]
    ReplayIdentityUnavailable(#[source] rand::rngs::SysError),
    #[error("invalid Vertex Gemini profile: {0}")]
    Profile(#[from] VertexGeminiProfileError),
    #[error("invalid Vertex Gemini transport settings: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("invalid Vertex Gemini Generate Content defaults: {0}")]
    GenerateContentDefaults(#[from] ProviderOptionError),
}
