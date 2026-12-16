use std::env::{self, VarError};
use std::fmt;
use std::sync::Arc;

use rand::{TryRng, rngs::SysRng};

use async_trait::async_trait;
use http::header::{HeaderName, HeaderValue};
use jiff::civil::Date;
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{
    ApiModeId, ApiStability, EmbeddingModel, EmbeddingModelProvider, Error as CoreError, ErrorKind,
    ImageModel, ImageModelProvider, InvalidId, LanguageModel, LanguageModelProvider, ModelId,
    ModelLookupError, NativeSupportScope, NativeSurfaceId, NativeSurfaceKind,
    NativeVerificationEvidence, OfficialSource, PlatformId, ProtocolId, Provider,
    ProviderInstanceId, ProviderOptionError, ProviderOptions, ProviderRegistration, ProviderScope,
    ProviderSupportManifest, ReplayDomain, ReplayDomainId, SpeechModel, SpeechModelProvider,
    SupportManifestError, UpstreamLifecycle, UpstreamMaturity, UpstreamSupportStatus,
    VerificationDate, VerifiedFidelity, VerifiedNativeSupportClaim,
};
use siumai_transport::{
    AuthApplier, AuthContext, AuthRefresh, CredentialPatch, EndpointConfig, EndpointError,
    OfficialOrigin, ProviderHttpTransportSettings, ProviderTransport, TransportConfigError,
};
use thiserror::Error;

use crate::cached_contents::GeminiCachedContents;
use crate::embedding::{GeminiEmbeddingModel, GeminiEmbeddingOptions};
use crate::files::GeminiFiles;
use crate::generate_content::{GeminiGenerateContentModel, GeminiGenerateContentOptions};
use crate::image::GeminiImageModel;
use crate::language::GeminiLanguageModel;
use crate::multimodal_embedding::{
    GEMINI_MULTIMODAL_EMBEDDING_API_MODE_ID, GeminiMultimodalEmbeddingModel,
};
use crate::options::{GeminiImageOptions, GeminiInteractionsOptions};
use crate::profile::{
    FILES_SOURCE, GeminiProfile, GeminiProfileError, PLATFORM_ID, PROVIDER_ID, VEO_SOURCE,
};
use crate::remote_models::GeminiModels;
use crate::speech::{GeminiSpeechModel, GeminiSpeechOptions};
use crate::veo::{GeminiVeo, GeminiVideoModel, VeoApi};
use siumai_core::{ModelDescriptor, ModelFamily, VideoModelProvider};

const OFFICIAL_BASE_URL: &str = "https://generativelanguage.googleapis.com";
const OFFICIAL_ORIGIN: &str = "https://generativelanguage.googleapis.com";
const OFFICIAL_REPLAY_DOMAIN: &str = "google-gemini-api";
const MAX_CREDENTIAL_BYTES: usize = 16 * 1024;

/// Authentication used by one configured Gemini runtime.
#[derive(Clone)]
#[non_exhaustive]
pub enum GeminiCredential {
    ApiKey(SecretString),
    Unauthenticated,
}

impl GeminiCredential {
    pub fn api_key(value: impl Into<String>) -> Self {
        Self::ApiKey(SecretString::from(value.into()))
    }

    /// Explicitly disable authentication for a trusted local test double or gateway.
    pub fn unauthenticated() -> Self {
        Self::Unauthenticated
    }

    fn validate(&self) -> Result<(), GeminiConfigError> {
        let Self::ApiKey(value) = self else {
            return Ok(());
        };
        let value = value.expose_secret();
        if value.trim().is_empty()
            || value != value.trim()
            || value.len() > MAX_CREDENTIAL_BYTES
            || HeaderValue::from_str(value).is_err()
        {
            return Err(GeminiConfigError::InvalidCredential);
        }
        Ok(())
    }

    fn into_auth(self) -> Arc<dyn AuthApplier> {
        match self {
            Self::ApiKey(value) => Arc::new(GeminiApiKeyAuth { value }),
            Self::Unauthenticated => Arc::new(siumai_transport::NoAuth),
        }
    }
}

impl fmt::Debug for GeminiCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("GeminiCredential")
            .field(&match self {
                Self::ApiKey(_) => "ApiKey([REDACTED])",
                Self::Unauthenticated => "Unauthenticated",
            })
            .finish()
    }
}

struct GeminiApiKeyAuth {
    value: SecretString,
}

#[async_trait]
impl AuthApplier for GeminiApiKeyAuth {
    async fn apply(
        &self,
        _context: AuthContext<'_>,
        _refresh: AuthRefresh,
    ) -> Result<CredentialPatch, CoreError> {
        let value = siumai_transport::sensitive_header_value(self.value.expose_secret()).map_err(
            |source| {
                CoreError::new(
                    ErrorKind::Authentication,
                    "Gemini API key could not be encoded as a request header",
                )
                .with_source(source)
            },
        )?;
        CredentialPatch::new()
            .try_insert(HeaderName::from_static("x-goog-api-key"), value)
            .map_err(|source| {
                CoreError::new(
                    ErrorKind::Configuration,
                    "Gemini authentication conflicts with the transport contract",
                )
                .with_source(source)
            })
    }
}

/// A long-lived, model-independent provider for the Google Gemini product surface.
#[derive(Clone)]
pub struct GeminiProvider {
    pub(crate) runtime: Arc<ProviderRuntime>,
    profile: GeminiProfile,
    support_manifest: Arc<ProviderSupportManifest>,
}

impl GeminiProvider {
    /// Build a Gemini provider from `GEMINI_API_KEY` or `GOOGLE_GENERATIVE_AI_API_KEY`.
    /// See [`GeminiProviderBuilder::from_env`] for optional settings.
    pub fn from_env() -> Result<Self, GeminiConfigError> {
        GeminiProviderBuilder::from_env()?.build()
    }

    pub fn builder(credential: GeminiCredential) -> GeminiProviderBuilder {
        GeminiProviderBuilder::new(credential)
    }

    pub fn image(&self, model: impl Into<String>) -> Result<GeminiImageModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_image_model(model))
    }

    /// Create a stable-v1 synchronous text embedding model handle.
    pub fn embedding(
        &self,
        model: impl Into<String>,
    ) -> Result<GeminiEmbeddingModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_embedding_model(model))
    }

    /// Create a provider-native v1beta multimodal embedding handle.
    pub fn multimodal_embedding(
        &self,
        model: impl Into<String>,
    ) -> Result<GeminiMultimodalEmbeddingModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_multimodal_embedding_model(model))
    }

    /// Create a current v1beta Interactions buffered TTS model handle.
    pub fn speech(&self, model: impl Into<String>) -> Result<GeminiSpeechModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_speech_model(model))
    }

    /// Access the Gemini Developer API v1beta model catalog without performing I/O.
    ///
    /// ```no_run
    /// # async fn example(provider: &siumai_provider_gemini::GeminiProvider) -> Result<(), siumai_core::Error> {
    /// use siumai_provider_gemini::GeminiModelListRequest;
    /// let page = provider.models().list(GeminiModelListRequest::new().with_page_size(10)?).await?;
    /// if let Some(first) = page.models.first() {
    ///     let details = provider.models().get(&first.name).await?;
    ///     assert_eq!(details.model_id, first.model_id);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn models(&self) -> GeminiModels {
        GeminiModels::new(self.runtime.clone())
    }

    /// Access stable-v1 File metadata lifecycle operations.
    pub fn files(&self) -> GeminiFiles {
        GeminiFiles::new(self.runtime.clone())
    }

    /// Access the Gemini Developer API v1beta context cache lifecycle.
    ///
    /// Use the same model ID when referencing a created cache in Generate Content.
    ///
    /// ```no_run
    /// use std::time::Duration;
    /// use siumai_core::{CallOptions, LanguageModel, LanguageRequest, LanguageResponse, Message};
    /// use siumai_provider_gemini::{
    ///     GeminiCachedContentExpiration, GeminiCreateCachedContentRequest,
    ///     GeminiGenerateContentOptions, GeminiProvider,
    /// };
    ///
    /// # async fn ask(
    /// #     provider: &GeminiProvider, model_id: &str, context: String, question: &str,
    /// # ) -> Result<LanguageResponse, Box<dyn std::error::Error>> {
    /// let request = GeminiCreateCachedContentRequest::new(model_id, vec![Message::user(context)])
    ///     .with_expiration(GeminiCachedContentExpiration::Ttl(Duration::from_secs(3600)));
    /// let cache = provider.cached_contents().create(request).await?;
    /// let model = provider.generate_content(model_id)?;
    /// let settings = GeminiGenerateContentOptions::new().with_cached_content(cache.name.as_str());
    /// let call = CallOptions::default().with_provider_options_for(&model, &settings)?;
    /// let request = LanguageRequest::new(vec![Message::user(question)]);
    /// Ok(model.generate(request, call).await?)
    /// # }
    /// ```
    pub fn cached_contents(&self) -> GeminiCachedContents {
        GeminiCachedContents::new(self.runtime.clone())
    }

    /// Access typed Veo long-running submit and operation-status APIs.
    pub fn veo(&self) -> GeminiVeo {
        GeminiVeo::new(self.runtime.clone())
    }

    /// Acquire an asynchronous Veo model on the Gemini Developer API.
    pub fn video(&self, model: impl Into<String>) -> Result<GeminiVideoModel, ModelLookupError> {
        self.video_model(ModelId::new(model)?)
    }

    pub fn video_model(&self, model: ModelId) -> Result<GeminiVideoModel, ModelLookupError> {
        VideoModelProvider::video_model(self, model)
    }

    /// Create the primary stable-v1 Interactions language model handle.
    pub fn language(
        &self,
        model: impl Into<String>,
    ) -> Result<GeminiLanguageModel, ModelLookupError> {
        self.interactions(model)
    }

    /// Create an explicit stable-v1 Interactions language model handle.
    pub fn interactions(
        &self,
        model: impl Into<String>,
    ) -> Result<GeminiLanguageModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_language_model(model))
    }

    /// Create the explicit Generate Content language model handle.
    ///
    /// This is a secondary compatibility mode. [`Self::language`] remains the primary
    /// Interactions API path. Generate Content uses v1 by default and v1beta
    /// when referencing Developer API cached content.
    pub fn generate_content(
        &self,
        model: impl Into<String>,
    ) -> Result<GeminiGenerateContentModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_generate_content_model(model))
    }

    pub fn registration(&self) -> ProviderRegistration {
        let language_provider = self.clone();
        let embedding_provider = self.clone();
        let image_provider = self.clone();
        let speech_provider = self.clone();
        let video_provider = self.clone();
        ProviderRegistration::from_language(
            self.runtime.interactions_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(language_provider.create_language_model(model))
                    as Arc<dyn LanguageModel>)
            }),
        )
        .merge(ProviderRegistration::from_embedding(
            self.runtime.embedding_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(embedding_provider.create_embedding_model(model))
                    as Arc<dyn EmbeddingModel>)
            }),
        ))
        .expect("Gemini language and embedding registrations share one provider")
        .merge(ProviderRegistration::from_image(
            self.runtime.image_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(image_provider.create_image_model(model)) as Arc<dyn ImageModel>)
            }),
        ))
        .expect("Gemini image registration shares one provider")
        .merge(ProviderRegistration::from_speech(
            self.runtime.speech_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(speech_provider.create_speech_model(model)) as Arc<dyn SpeechModel>)
            }),
        ))
        .expect("Gemini speech registration shares one provider")
        .bind_video(
            self.runtime.veo_scope.clone(),
            Arc::new(move |model| Ok(Arc::new(video_provider.video_model(model)?))),
        )
        .expect("Gemini video registration shares one provider")
    }

    /// Build a separate registration for the explicit Generate Content language mode.
    ///
    /// A Registry route selects one language API mode at a time, so this registration is
    /// intentionally separate from [`Self::registration`].
    pub fn generate_content_registration(&self) -> ProviderRegistration {
        let provider = self.clone();
        ProviderRegistration::from_language(
            self.runtime.generate_content_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(provider.create_generate_content_model(model))
                    as Arc<dyn LanguageModel>)
            }),
        )
    }

    pub fn profile(&self) -> &GeminiProfile {
        &self.profile
    }

    /// Return evidence-backed portable and native support claims for this configured endpoint.
    pub fn support_manifest(&self) -> &ProviderSupportManifest {
        self.support_manifest.as_ref()
    }

    fn create_image_model(&self, model: ModelId) -> GeminiImageModel {
        GeminiImageModel::new(self.runtime.clone(), model)
    }

    fn create_embedding_model(&self, model: ModelId) -> GeminiEmbeddingModel {
        GeminiEmbeddingModel::new(
            self.runtime.clone(),
            self.runtime.embedding_scope.clone(),
            model,
            self.runtime.embedding_defaults.clone(),
        )
    }

    fn create_multimodal_embedding_model(&self, model: ModelId) -> GeminiMultimodalEmbeddingModel {
        GeminiMultimodalEmbeddingModel::new(
            self.runtime.clone(),
            self.runtime.multimodal_embedding_scope.clone(),
            model,
        )
    }

    fn create_speech_model(&self, model: ModelId) -> GeminiSpeechModel {
        GeminiSpeechModel::new(self.runtime.clone(), model)
    }

    fn create_language_model(&self, model: ModelId) -> GeminiLanguageModel {
        GeminiLanguageModel::new(self.runtime.clone(), model)
    }

    fn create_generate_content_model(&self, model: ModelId) -> GeminiGenerateContentModel {
        GeminiGenerateContentModel::new(self.runtime.clone(), model)
    }
}

impl Provider for GeminiProvider {
    fn provider_id(&self) -> &siumai_core::ProviderId {
        self.support_manifest.provider_id()
    }
}

impl LanguageModelProvider for GeminiProvider {
    type Model = GeminiLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_language_model(model))
    }
}

impl EmbeddingModelProvider for GeminiProvider {
    type Model = GeminiEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_embedding_model(model))
    }
}

impl ImageModelProvider for GeminiProvider {
    type Model = GeminiImageModel;

    fn image_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_image_model(model))
    }
}

impl SpeechModelProvider for GeminiProvider {
    type Model = GeminiSpeechModel;

    fn speech_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_speech_model(model))
    }
}

impl VideoModelProvider for GeminiProvider {
    type Model = GeminiVideoModel;

    fn video_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        let descriptor = ModelDescriptor::from_scope(
            self.runtime.veo_scope.clone(),
            model,
            ModelFamily::Video,
            self.runtime.instance_id.clone(),
        );
        Ok(GeminiVideoModel::new(
            self.runtime.transport.clone(),
            descriptor,
            VeoApi::Gemini,
        ))
    }
}

impl fmt::Debug for GeminiProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiProvider")
            .field("interactions_scope", &self.runtime.interactions_scope)
            .field("embedding_scope", &self.runtime.embedding_scope)
            .field("image_scope", &self.runtime.image_scope)
            .field("speech_scope", &self.runtime.speech_scope)
            .field("veo_scope", &self.runtime.veo_scope)
            .field("transport", &"shared")
            .finish()
    }
}

/// Builder for one immutable Gemini provider runtime.
pub struct GeminiProviderBuilder {
    credential: GeminiCredential,
    endpoint: Result<EndpointConfig, EndpointError>,
    provider_selected_endpoint: bool,
    replay_domain: Option<ReplayDomain>,
    http_transport_settings: ProviderHttpTransportSettings,
    interactions_defaults: GeminiInteractionsOptions,
    embedding_defaults: GeminiEmbeddingOptions,
    image_defaults: GeminiImageOptions,
    speech_defaults: GeminiSpeechOptions,
    generate_content_defaults: GeminiGenerateContentOptions,
}

impl GeminiProviderBuilder {
    /// Load `GEMINI_API_KEY`, falling back to `GOOGLE_GENERATIVE_AI_API_KEY`, and optional
    /// `GEMINI_BASE_URL`.
    /// A URL override uses public HTTPS or a loopback-only grant and an instance-specific
    /// replay domain. Blank optional settings are ignored.
    pub fn from_env() -> Result<Self, GeminiConfigError> {
        Self::from_env_with(|name| env::var(name))
    }

    fn from_env_with(
        read: impl Fn(&str) -> Result<String, VarError>,
    ) -> Result<Self, GeminiConfigError> {
        let read_optional = |name| match read(name) {
            Ok(value) => Ok((!value.trim().is_empty()).then_some(value)),
            Err(VarError::NotPresent) => Ok(None),
            Err(VarError::NotUnicode(_)) => {
                Err(GeminiConfigError::InvalidEnvironmentVariable(name))
            }
        };
        let key = match read_optional("GEMINI_API_KEY")? {
            Some(key) => key,
            None => read_optional("GOOGLE_GENERATIVE_AI_API_KEY")?
                .ok_or(GeminiConfigError::MissingApiKey)?,
        };
        let credential = GeminiCredential::api_key(key);
        credential.validate()?;
        let mut builder = Self::new(credential);
        if let Some(base_url) = read_optional("GEMINI_BASE_URL")? {
            let endpoint = EndpointConfig::public_or_loopback(&base_url)?;
            builder = builder.with_endpoint(endpoint);
            let mut bytes = [0; 16];
            SysRng
                .try_fill_bytes(&mut bytes)
                .map_err(GeminiConfigError::ReplayIdentityUnavailable)?;
            let audience =
                ReplayDomainId::new(format!("instance-{:032x}", u128::from_be_bytes(bytes)))?;
            builder = builder.with_replay_domain(ReplayDomain::custom(audience));
        }
        Ok(builder)
    }

    fn new(credential: GeminiCredential) -> Self {
        let endpoint = OfficialOrigin::new(OFFICIAL_ORIGIN)
            .and_then(|origin| EndpointConfig::official(OFFICIAL_BASE_URL, origin));
        Self {
            credential,
            endpoint,
            provider_selected_endpoint: true,
            replay_domain: None,
            http_transport_settings: ProviderHttpTransportSettings::default(),
            interactions_defaults: GeminiInteractionsOptions::default(),
            embedding_defaults: GeminiEmbeddingOptions::default(),
            image_defaults: GeminiImageOptions::default(),
            speech_defaults: GeminiSpeechOptions::default(),
            generate_content_defaults: GeminiGenerateContentOptions::default(),
        }
    }

    /// Replace the provider-owned endpoint with a caller-controlled endpoint.
    ///
    /// Ownership remains caller-controlled even if `endpoint` uses an official transport policy.
    /// Call [`Self::with_replay_domain`] with an explicit custom audience before building.
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.endpoint = Ok(endpoint);
        self.provider_selected_endpoint = false;
        self
    }

    /// Replace the default endpoint with a caller-selected public endpoint.
    pub fn with_base_url(mut self, base_url: impl AsRef<str>) -> Self {
        self.endpoint = EndpointConfig::public_custom(base_url);
        self.provider_selected_endpoint = false;
        self
    }

    /// Bind provider-native replay data to a caller-declared, non-secret endpoint audience.
    pub fn with_replay_domain(mut self, replay_domain: ReplayDomain) -> Self {
        self.replay_domain = Some(replay_domain);
        self
    }

    /// Apply the complete provider stateless-HTTP infrastructure settings.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    pub fn with_image_defaults(mut self, defaults: GeminiImageOptions) -> Self {
        self.image_defaults = defaults;
        self
    }

    pub fn with_interactions_defaults(mut self, defaults: GeminiInteractionsOptions) -> Self {
        self.interactions_defaults = defaults;
        self
    }

    pub fn with_embedding_defaults(mut self, defaults: GeminiEmbeddingOptions) -> Self {
        self.embedding_defaults = defaults;
        self
    }

    pub fn with_speech_defaults(mut self, defaults: GeminiSpeechOptions) -> Self {
        self.speech_defaults = defaults;
        self
    }

    pub fn with_generate_content_defaults(
        mut self,
        defaults: GeminiGenerateContentOptions,
    ) -> Self {
        self.generate_content_defaults = defaults;
        self
    }

    /// Validate static settings and create exactly one shared transport runtime.
    pub fn build(self) -> Result<GeminiProvider, GeminiConfigError> {
        self.credential.validate()?;
        ProviderOptions::typed(&self.interactions_defaults)?;
        ProviderOptions::typed(&self.embedding_defaults)?;
        ProviderOptions::typed(&self.image_defaults)?;
        ProviderOptions::typed(&self.speech_defaults)?;
        ProviderOptions::typed(&self.generate_content_defaults)?;
        let endpoint = self.endpoint?;
        let verified_endpoint = self.provider_selected_endpoint;
        let replay_domain = match (self.replay_domain, verified_endpoint) {
            (Some(replay_domain), _) => replay_domain,
            (None, true) => ReplayDomain::official(ReplayDomainId::new(OFFICIAL_REPLAY_DOMAIN)?),
            (None, false) => return Err(GeminiConfigError::CustomEndpointRequiresReplayDomain),
        };
        if replay_domain.audience().is_official() != verified_endpoint {
            return Err(GeminiConfigError::ReplayAudienceMismatch);
        }
        let profile = if verified_endpoint {
            GeminiProfile::current(replay_domain)?
        } else {
            GeminiProfile::custom(replay_domain)?
        };
        let support_manifest = Arc::new(ProviderSupportManifest::new(
            siumai_core::ProviderId::new(PROVIDER_ID)?,
            [profile.provider_profile().clone()],
            if verified_endpoint {
                native_support_claims()?
            } else {
                Vec::new()
            },
        )?);
        let transport = ProviderTransport::builder(endpoint)
            .with_auth(self.credential.into_auth())
            .with_http_transport_settings(self.http_transport_settings)
            .build()?;
        Ok(GeminiProvider {
            runtime: Arc::new(ProviderRuntime {
                instance_id: ProviderInstanceId::new(),
                interactions_scope: profile.interactions_scope(),
                embedding_scope: profile.embedding_scope(),
                multimodal_embedding_scope: profile.multimodal_embedding_scope(),
                image_scope: profile.image_scope(),
                speech_scope: profile.speech_scope(),
                veo_scope: profile.veo_scope(),
                generate_content_scope: profile.generate_content_scope(),
                transport,
                interactions_defaults: self.interactions_defaults,
                embedding_defaults: self.embedding_defaults,
                image_defaults: self.image_defaults,
                speech_defaults: self.speech_defaults,
                generate_content_defaults: self.generate_content_defaults,
            }),
            profile,
            support_manifest,
        })
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GeminiConfigError {
    #[error("GEMINI_API_KEY or GOOGLE_GENERATIVE_AI_API_KEY must be set to a non-empty API key")]
    MissingApiKey,
    #[error("{0} must contain valid Unicode")]
    InvalidEnvironmentVariable(&'static str),
    #[error("could not generate an instance replay identity")]
    ReplayIdentityUnavailable(#[source] rand::rngs::SysError),
    #[error("Gemini API key must be non-empty and at most 16 KiB")]
    InvalidCredential,
    #[error("invalid Gemini profile: {0}")]
    Profile(#[from] GeminiProfileError),
    #[error("invalid Gemini provider options: {0}")]
    Options(#[from] ProviderOptionError),
    #[error("invalid Gemini endpoint: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("invalid Gemini transport settings: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("invalid Gemini identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("a caller-controlled Gemini endpoint requires an explicit custom replay domain")]
    CustomEndpointRequiresReplayDomain,
    #[error("replay audience does not match the configured Gemini endpoint ownership")]
    ReplayAudienceMismatch,
    #[error("invalid Gemini support manifest: {0}")]
    SupportManifest(#[from] SupportManifestError),
    #[error("invalid Gemini support evidence: {0}")]
    SupportEvidence(#[from] siumai_core::ProfileError),
    #[error("invalid Gemini support verification date")]
    SupportVerificationDate,
}

pub(crate) struct ProviderRuntime {
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) interactions_scope: Arc<ProviderScope>,
    pub(crate) embedding_scope: Arc<ProviderScope>,
    pub(crate) multimodal_embedding_scope: Arc<ProviderScope>,
    pub(crate) image_scope: Arc<ProviderScope>,
    pub(crate) speech_scope: Arc<ProviderScope>,
    pub(crate) veo_scope: Arc<ProviderScope>,
    pub(crate) generate_content_scope: Arc<ProviderScope>,
    pub(crate) transport: ProviderTransport,
    pub(crate) interactions_defaults: GeminiInteractionsOptions,
    pub(crate) embedding_defaults: GeminiEmbeddingOptions,
    pub(crate) image_defaults: GeminiImageOptions,
    pub(crate) speech_defaults: GeminiSpeechOptions,
    pub(crate) generate_content_defaults: GeminiGenerateContentOptions,
}

impl fmt::Debug for ProviderRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderRuntime")
            .field("interactions_scope", &self.interactions_scope)
            .field("embedding_scope", &self.embedding_scope)
            .field(
                "multimodal_embedding_scope",
                &self.multimodal_embedding_scope,
            )
            .field("image_scope", &self.image_scope)
            .field("speech_scope", &self.speech_scope)
            .field("veo_scope", &self.veo_scope)
            .field("generate_content_scope", &self.generate_content_scope)
            .field("transport", &"shared")
            .field("limits", self.transport.limits())
            .field("interactions_defaults", &self.interactions_defaults)
            .field("embedding_defaults", &self.embedding_defaults)
            .field("image_defaults", &self.image_defaults)
            .field("speech_defaults", &self.speech_defaults)
            .field("generate_content_defaults", &self.generate_content_defaults)
            .finish()
    }
}

fn native_support_claims() -> Result<Vec<VerifiedNativeSupportClaim>, GeminiConfigError> {
    let provider = siumai_core::ProviderId::new(PROVIDER_ID)?;
    let platform = PlatformId::new(PLATFORM_ID)?;
    let verified_at = VerificationDate::new(
        Date::new(2026, 8, 8)
            .ok()
            .ok_or(GeminiConfigError::SupportVerificationDate)?,
    );
    let mut claims = [
        (
            "files-metadata",
            NativeSurfaceKind::Resource,
            ApiStability::Stable,
            FILES_SOURCE,
            verified_at,
            UpstreamLifecycle::new(
                Some(UpstreamMaturity::Stable),
                Some(UpstreamSupportStatus::Active),
                None,
            ),
        ),
        (
            "veo-predict-long-running",
            NativeSurfaceKind::Job,
            ApiStability::Experimental,
            VEO_SOURCE,
            VerificationDate::new(
                Date::new(2026, 12, 10)
                    .ok()
                    .ok_or(GeminiConfigError::SupportVerificationDate)?,
            ),
            UpstreamLifecycle::new(
                Some(UpstreamMaturity::Preview),
                Some(UpstreamSupportStatus::Retired),
                Some("preview".to_string()),
            ),
        ),
    ]
    .into_iter()
    .map(
        |(surface, kind, stability, source, verified_at, upstream)| {
            Ok(VerifiedNativeSupportClaim::new(
                NativeSupportScope::surface(
                    provider.clone(),
                    platform.clone(),
                    kind,
                    NativeSurfaceId::new(surface)?,
                ),
                VerifiedFidelity::Native,
                stability,
                NativeVerificationEvidence::new(OfficialSource::new(source)?, verified_at)
                    .with_upstream(upstream),
            ))
        },
    )
    .collect::<Result<Vec<_>, GeminiConfigError>>()?;
    claims.push(VerifiedNativeSupportClaim::new(
        NativeSupportScope::surface(
            provider.clone(),
            platform.clone(),
            NativeSurfaceKind::Resource,
            NativeSurfaceId::new("cached-contents-lifecycle")?,
        ),
        VerifiedFidelity::Native,
        ApiStability::Stable,
        NativeVerificationEvidence::new(
            OfficialSource::new("https://ai.google.dev/api/caching")?,
            VerificationDate::new(
                Date::new(2026, 12, 6)
                    .ok()
                    .ok_or(GeminiConfigError::SupportVerificationDate)?,
            ),
        )
        .with_upstream(UpstreamLifecycle::new(
            None,
            Some(UpstreamSupportStatus::Active),
            Some("v1beta".to_string()),
        )),
    ));
    claims.push(VerifiedNativeSupportClaim::new(
        NativeSupportScope::surface(
            provider.clone(),
            platform.clone(),
            NativeSurfaceKind::Resource,
            NativeSurfaceId::new("models")?,
        ),
        VerifiedFidelity::Native,
        ApiStability::Stable,
        NativeVerificationEvidence::new(
            OfficialSource::new("https://ai.google.dev/api/models")?,
            VerificationDate::new(
                Date::new(2026, 12, 16)
                    .ok()
                    .ok_or(GeminiConfigError::SupportVerificationDate)?,
            ),
        )
        .with_upstream(UpstreamLifecycle::new(
            Some(UpstreamMaturity::Stable),
            Some(UpstreamSupportStatus::Active),
            Some("v1beta".to_string()),
        )),
    ));
    claims.push(VerifiedNativeSupportClaim::new(
        NativeSupportScope::protocol(
            provider,
            platform,
            NativeSurfaceKind::Resource,
            ProtocolId::new(crate::profile::EMBEDDING_PROTOCOL_ID)?,
            ApiModeId::new(GEMINI_MULTIMODAL_EMBEDDING_API_MODE_ID)?,
        ),
        VerifiedFidelity::Native,
        ApiStability::Experimental,
        NativeVerificationEvidence::new(
            OfficialSource::new(crate::profile::EMBEDDING_SOURCE)?,
            VerificationDate::new(
                Date::new(2026, 8, 15)
                    .ok()
                    .ok_or(GeminiConfigError::SupportVerificationDate)?,
            ),
        )
        .with_upstream(UpstreamLifecycle::new(
            Some(UpstreamMaturity::Stable),
            Some(UpstreamSupportStatus::Active),
            Some("stable Gemini Embedding 2 over v1beta REST".to_string()),
        )),
    ));
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use crate::request_target;
    use std::sync::Mutex;
    use std::time::Duration;
    use wiremock::matchers::{body_json, body_string_contains, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use base64::Engine as _;
    use siumai_core::{
        CallOptions, EmbeddingModel, EmbeddingRequest, ImageModel, ImageRequest, LanguageModel,
        LanguageRequest, Message, Model as _, Provider, ReplayAudience, SpeechModel, SpeechRequest,
        UsageValue,
    };
    use siumai_protocol_gemini::multimodal_embedding::{
        GeminiEmbeddingContentPart, GeminiMultimodalEmbeddingRequest,
    };
    use siumai_transport::{TransportEvent, TransportLimits, TransportObserver};

    use crate::{GEMINI_3_1_FLASH_TTS_PREVIEW, GEMINI_EMBEDDING_001, GEMINI_EMBEDDING_2};

    use super::*;

    #[test]
    fn environment_checks_loopback_addresses_and_rejects_spoofed_authorities() {
        let from_env = |url: &str| {
            GeminiProviderBuilder::from_env_with(|name| match name {
                "GEMINI_API_KEY" => Ok("offline-test-key".to_owned()),
                "GEMINI_BASE_URL" => Ok(url.to_owned()),
                _ => Err(VarError::NotPresent),
            })
        };
        assert!(
            from_env("http://127.0.0.2:11434/v1")
                .unwrap()
                .build()
                .is_ok()
        );
        assert!(matches!(
            from_env("http://localhost.evil.test/v1"),
            Err(GeminiConfigError::Endpoint(EndpointError::SchemeNotAllowed))
        ));
        assert!(matches!(
            from_env("http://user:pass@127.0.0.1:11434/v1"),
            Err(GeminiConfigError::Endpoint(
                EndpointError::UserInfoNotAllowed
            ))
        ));
    }

    #[test]
    fn environment_prefers_gemini_key_and_supports_google_key_fallback() {
        for primary in [None, Some("  "), Some("gemini-env-key")] {
            let builder = GeminiProviderBuilder::from_env_with(|name| match name {
                "GEMINI_API_KEY" => primary.map(str::to_owned).ok_or(VarError::NotPresent),
                "GOOGLE_GENERATIVE_AI_API_KEY" => Ok("google-env-key".to_owned()),
                "GEMINI_BASE_URL" => Ok("http://localhost:1234/gemini".to_owned()),
                _ => Err(VarError::NotPresent),
            })
            .unwrap();
            let GeminiCredential::ApiKey(key) = &builder.credential else {
                panic!("environment credential should use an API key");
            };
            let expected = if primary == Some("gemini-env-key") {
                "gemini-env-key"
            } else {
                "google-env-key"
            };
            assert_eq!(key.expose_secret(), expected);
            let provider = builder.build().unwrap();
            let endpoint = provider.runtime.transport.endpoint();
            assert_eq!(endpoint.expose_base_url().path(), "/gemini");
            assert!(matches!(
                endpoint.policy(),
                siumai_transport::EndpointPolicy::LocalExplicit(
                    siumai_transport::LocalNetworkGrant::Loopback
                )
            ));
            let debug = format!("{provider:?}");
            assert!(!debug.contains(expected));
        }
        assert!(matches!(
            GeminiProviderBuilder::from_env_with(|_| Err(VarError::NotPresent)),
            Err(GeminiConfigError::MissingApiKey)
        ));
    }

    #[derive(Default)]
    struct RecordingObserver {
        events: Mutex<Vec<TransportEvent>>,
    }

    impl TransportObserver for RecordingObserver {
        fn observe(&self, event: &TransportEvent) {
            self.events.lock().unwrap().push(event.clone());
        }
    }

    fn caller_declared_official_endpoint() -> EndpointConfig {
        let origin = OfficialOrigin::new("https://relay.example").unwrap();
        EndpointConfig::official("https://relay.example", origin).unwrap()
    }

    #[test]
    fn credential_debug_is_redacted() {
        let debug = format!("{:?}", GeminiCredential::api_key("canary-secret"));
        assert!(!debug.contains("canary-secret"));
        assert!(debug.contains("REDACTED"));
    }

    #[test]
    fn provider_debug_redacts_default_speech_voice() {
        let provider = GeminiProvider::builder(GeminiCredential::api_key("fixture"))
            .with_speech_defaults(
                GeminiSpeechOptions::new()
                    .with_voice("voicekey_secret_marker")
                    .unwrap(),
            )
            .build()
            .unwrap();
        assert!(!format!("{provider:?}").contains("voicekey_secret_marker"));
        let debug = format!("{:?}", provider.runtime);
        assert!(debug.contains("voice_configured: true"));
        assert!(!debug.contains("voicekey_secret_marker"));
    }

    #[test]
    fn configured_provider_models_share_one_instance_capability() {
        let first = GeminiProvider::builder(GeminiCredential::api_key("first-key"))
            .build()
            .unwrap();
        let second = GeminiProvider::builder(GeminiCredential::api_key("second-key"))
            .build()
            .unwrap();

        let language = first.language("future-language").unwrap();
        let image = first.image("future-image").unwrap();
        let embedding = first.embedding("future-embedding").unwrap();
        let other = second.language("future-language").unwrap();

        assert_eq!(
            language.descriptor().instance_id(),
            image.descriptor().instance_id()
        );
        assert_eq!(
            language.descriptor().instance_id(),
            embedding.descriptor().instance_id()
        );
        assert_ne!(
            language.descriptor().instance_id(),
            other.descriptor().instance_id()
        );
    }

    #[test]
    fn provider_applies_one_http_transport_settings_snapshot() {
        let limits = TransportLimits {
            max_response_bytes: 72 * 1024,
            ..TransportLimits::default()
        };
        let settings = ProviderHttpTransportSettings::default()
            .with_limits(limits)
            .unwrap();
        let provider = GeminiProvider::builder(GeminiCredential::unauthenticated())
            .with_http_transport_settings(settings)
            .build()
            .unwrap();

        assert_eq!(
            provider.runtime.transport.limits().max_response_bytes,
            72 * 1024
        );
    }

    #[tokio::test]
    async fn every_gemini_family_resolves_relative_timeout_before_planning() {
        let provider = GeminiProvider::builder(GeminiCredential::unauthenticated())
            .build()
            .unwrap();
        let options = CallOptions::default().with_timeout(Duration::MAX).unwrap();
        let language_request = || LanguageRequest::new(vec![Message::user("hello")]);

        let interactions_error = provider
            .interactions("future-interactions-model")
            .unwrap()
            .generate(language_request(), options.clone())
            .await
            .unwrap_err();
        assert_eq!(interactions_error.message(), "invalid call options");

        let generate_content_error = provider
            .generate_content("future-generate-content-model")
            .unwrap()
            .generate(language_request(), options.clone())
            .await
            .unwrap_err();
        assert_eq!(generate_content_error.message(), "invalid call options");

        let embedding_error = provider
            .embedding(GEMINI_EMBEDDING_001)
            .unwrap()
            .embed(EmbeddingRequest::single("hello").unwrap(), options.clone())
            .await
            .unwrap_err();
        assert_eq!(embedding_error.message(), "invalid call options");

        let image_error = provider
            .image("future-image-model")
            .unwrap()
            .generate_image(ImageRequest::new("hello").unwrap(), options.clone())
            .await
            .unwrap_err();
        assert_eq!(image_error.message(), "invalid call options");

        let speech_error = provider
            .speech(GEMINI_3_1_FLASH_TTS_PREVIEW)
            .unwrap()
            .synthesize(SpeechRequest::new("hello").unwrap(), options)
            .await
            .unwrap_err();
        assert_eq!(speech_error.message(), "invalid call options");
    }

    #[test]
    fn caller_endpoint_cannot_forge_official_evidence_or_replay_audience() {
        assert!(matches!(
            GeminiProvider::builder(GeminiCredential::unauthenticated())
                .with_endpoint(caller_declared_official_endpoint())
                .build(),
            Err(GeminiConfigError::CustomEndpointRequiresReplayDomain)
        ));
        assert!(matches!(
            GeminiProvider::builder(GeminiCredential::unauthenticated())
                .with_endpoint(caller_declared_official_endpoint())
                .with_replay_domain(ReplayDomain::official(
                    ReplayDomainId::new("forged-official").unwrap(),
                ))
                .build(),
            Err(GeminiConfigError::ReplayAudienceMismatch)
        ));

        let provider = GeminiProvider::builder(GeminiCredential::unauthenticated())
            .with_endpoint(caller_declared_official_endpoint())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("caller-relay").unwrap(),
            ))
            .build()
            .unwrap();
        assert_eq!(provider.provider_id().as_str(), PROVIDER_ID);
        assert!(
            provider
                .profile()
                .provider_profile()
                .verified_claims()
                .is_none()
        );
        assert!(provider.support_manifest().native_claims().is_empty());
        assert_eq!(
            provider
                .runtime
                .image_scope
                .replay_domain()
                .unwrap()
                .audience(),
            &ReplayAudience::Custom(ReplayDomainId::new("caller-relay").unwrap())
        );
    }

    #[tokio::test]
    async fn portable_embedding_and_speech_use_the_shared_provider_runtime() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1/models/gemini-embedding-001:embedContent",
            ))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_string_contains(r#""autoTruncate":false"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        serde_json::json!({
                            "embedding": {"values": [0.1, 0.2]},
                            "usageMetadata": {"promptTokenCount": 2}
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let audio = base64::engine::general_purpose::STANDARD.encode([0_u8, 1, 2, 3]);
        Mock::given(method("POST"))
            .and(request_target("/v1beta/interactions"))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_string_contains(r#""voice":"Kore""#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        serde_json::json!({
                            "id": "interaction-tts",
                            "status": "completed",
                            "model": GEMINI_3_1_FLASH_TTS_PREVIEW,
                            "steps": [{
                                "type": "model_output",
                                "content": [{
                                    "type": "audio",
                                    "mime_type": "audio/L16",
                                    "data": audio
                                }]
                            }],
                            "usage": {
                                "total_input_tokens": 2,
                                "total_output_tokens": 1,
                                "total_tokens": 3
                            }
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let observer = Arc::new(RecordingObserver::default());
        let provider = GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gemini-family-test").unwrap(),
            ))
            .with_http_transport_settings(
                ProviderHttpTransportSettings::default().with_observer(observer.clone()),
            )
            .build()
            .unwrap();

        let embedded = provider
            .embedding(GEMINI_EMBEDDING_001)
            .unwrap()
            .embed(
                EmbeddingRequest::single("hello").unwrap(),
                siumai_core::CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(embedded.embeddings, vec![vec![0.1_f32, 0.2_f32]]);
        assert_eq!(embedded.usage.input_tokens, UsageValue::Known(2));

        let spoken = provider
            .speech(GEMINI_3_1_FLASH_TTS_PREVIEW)
            .unwrap()
            .synthesize(
                SpeechRequest::new("hello")
                    .unwrap()
                    .with_voice("Kore")
                    .unwrap(),
                siumai_core::CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(spoken.audio.as_ref(), [0_u8, 1, 2, 3]);
        assert_eq!(spoken.media_type, "audio/pcm");

        server.verify().await;

        let events = observer.events.lock().unwrap();
        assert_eq!(events.len(), 8);
        for sequence in events.as_chunks::<4>().0 {
            assert!(matches!(
                sequence[0],
                TransportEvent::AttemptBudgetResolved { .. }
            ));
            assert!(matches!(sequence[1], TransportEvent::AttemptStarted { .. }));
            assert!(matches!(
                sequence[2],
                TransportEvent::ResponseHeadReceived { .. }
            ));
            assert!(matches!(
                sequence[3],
                TransportEvent::AttemptLoopFinished { .. }
            ));
            assert!(
                sequence
                    .iter()
                    .all(|event| event.call_id() == sequence[0].call_id())
            );
        }
        assert_ne!(events[0].call_id(), events[4].call_id());
    }

    #[tokio::test]
    async fn multimodal_embedding_uses_v1beta_native_wire_and_shared_runtime() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1beta/models/gemini-embedding-2:embedContent",
            ))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_json(serde_json::json!({
                "model": "models/gemini-embedding-2",
                "content": {
                    "parts": [
                        { "text": "describe the image" },
                        { "inlineData": { "mimeType": "image/png", "data": "AAEC" } }
                    ]
                },
                "embedContentConfig": {
                    "autoTruncate": false,
                    "outputDimensionality": 768
                }
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        serde_json::json!({
                            "embedding": { "values": [0.1, 0.2], "shape": [2] },
                            "usageMetadata": { "promptTokenCount": 7 }
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gemini-multimodal-test").unwrap(),
            ))
            .build()
            .unwrap();
        let model = provider.multimodal_embedding(GEMINI_EMBEDDING_2).unwrap();
        assert_eq!(
            model.descriptor().instance_id(),
            provider
                .embedding(GEMINI_EMBEDDING_001)
                .unwrap()
                .descriptor()
                .instance_id()
        );

        let response = model
            .embed(
                GeminiMultimodalEmbeddingRequest::new([
                    GeminiEmbeddingContentPart::text("describe the image").unwrap(),
                    GeminiEmbeddingContentPart::inline_data("image/png", vec![0_u8, 1, 2]).unwrap(),
                ])
                .unwrap()
                .with_output_dimensionality(768)
                .unwrap(),
                siumai_core::CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(response.embedding(), &[0.1_f32, 0.2_f32]);
        assert_eq!(response.usage().input_tokens, UsageValue::Known(7));
        server.verify().await;
    }
}
