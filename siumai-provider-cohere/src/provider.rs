use std::fmt;
use std::sync::Arc;

use http::header::AUTHORIZATION;
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{
    ApiStability, EmbeddingModelProvider, ErrorKind, InvalidId, LanguageModelProvider, ModelId,
    ModelLookupError, NativeSupportScope, NativeSurfaceId, NativeSurfaceKind,
    NativeVerificationEvidence, OfficialSource, Provider, ProviderInstanceId, ProviderRegistration,
    ProviderRegistrationError, ProviderScope, ProviderSupportManifest, RerankModelProvider,
    SupportManifestError, TranscriptionModelProvider, UpstreamLifecycle, UpstreamMaturity,
    UpstreamSupportStatus, VerificationDate, VerifiedFidelity, VerifiedNativeSupportClaim,
};
use siumai_transport::{
    EndpointConfig, EndpointError, OfficialOrigin, ProviderHttpTransportSettings,
    ProviderTransport, ReplaySafety, TransportConfigError,
};
use thiserror::Error;

use siumai_compat_core::auth::{HeaderAuth, MAX_CREDENTIAL_BYTES};
use siumai_compat_core::env;

use super::chat::CohereLanguageModel;
use super::model::{CohereEmbeddingModel, CohereRerankModel};
use super::profile::{CohereProfile, CohereProfileError, TRANSCRIPTION_SOURCE};
use super::remote_models::CohereModels;
use super::transcription::{CohereTranscriptionModel, CohereTranscriptions};

const COHERE_ORIGIN: &str = "https://api.cohere.com";
const COHERE_V2_BASE_URL: &str = "https://api.cohere.com/v2";

/// A synchronously configured Cohere v2 provider.
#[derive(Clone)]
pub struct CohereProvider {
    pub(crate) runtime: Arc<CohereRuntime>,
    profile: CohereProfile,
    registration: ProviderRegistration,
    support_manifest: Arc<ProviderSupportManifest>,
}

impl CohereProvider {
    /// Construct the default provider using `COHERE_API_KEY`.
    pub fn from_env() -> Result<Self, CohereConfigError> {
        let key = env::nonblank("COHERE_API_KEY").ok_or(CohereConfigError::MissingApiKey)?;
        Self::builder(key).build()
    }

    /// Start configuring Cohere with a static API key.
    pub fn builder(api_key: impl Into<String>) -> CohereProviderBuilder {
        CohereProviderBuilder::new(api_key)
    }

    /// Create a native v2 Chat model from an open model identifier.
    pub fn language(
        &self,
        model: impl Into<String>,
    ) -> Result<CohereLanguageModel, ModelLookupError> {
        self.language_model(parse_model_id(model)?)
    }

    /// Construct the canonical language family handle.
    pub fn language_model(&self, model: ModelId) -> Result<CohereLanguageModel, ModelLookupError> {
        Ok(CohereLanguageModel::new(self.runtime.clone(), model))
    }

    /// Create a lightweight embedding model from a textual open model ID.
    pub fn embedding(
        &self,
        model: impl Into<String>,
    ) -> Result<CohereEmbeddingModel, ModelLookupError> {
        let model = parse_model_id(model)?;
        Ok(self.create_embedding_model(model))
    }

    /// Construct the canonical embedding family handle.
    pub fn embedding_model(
        &self,
        model: ModelId,
    ) -> Result<CohereEmbeddingModel, ModelLookupError> {
        Ok(self.create_embedding_model(model))
    }

    /// Create a lightweight rerank model from a textual open model ID.
    pub fn reranker(
        &self,
        model: impl Into<String>,
    ) -> Result<CohereRerankModel, ModelLookupError> {
        let model = parse_model_id(model)?;
        Ok(self.create_rerank_model(model))
    }

    /// Construct the canonical rerank family handle.
    pub fn rerank_model(&self, model: ModelId) -> Result<CohereRerankModel, ModelLookupError> {
        Ok(self.create_rerank_model(model))
    }

    /// Acquire a modeled v2 transcription handle locally.
    pub fn transcription(
        &self,
        model: impl Into<String>,
    ) -> Result<CohereTranscriptionModel, ModelLookupError> {
        self.transcription_model(parse_model_id(model)?)
    }

    pub fn transcription_model(
        &self,
        model: ModelId,
    ) -> Result<CohereTranscriptionModel, ModelLookupError> {
        Ok(CohereTranscriptionModel::new(self.runtime.clone(), model))
    }

    /// Access Cohere's v1 model catalog without performing I/O.
    ///
    /// ```no_run
    /// # async fn example(provider: &siumai_provider_cohere::CohereProvider) -> Result<(), siumai_core::Error> {
    /// use siumai_core::ModelListRequest;
    /// let page = provider.models().list(ModelListRequest::new().with_limit(10)).await?;
    /// for model in page.models {
    ///     println!("{}", model.name);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn models(&self) -> CohereModels {
        CohereModels::new(self.runtime.clone())
    }

    /// Access Cohere's model-less v2 audio transcription operation.
    pub fn transcriptions(&self) -> CohereTranscriptions {
        CohereTranscriptions::new(self.runtime.clone())
    }

    /// Capture narrow factories backed by this provider's shared runtime.
    pub fn registration(&self) -> ProviderRegistration {
        self.registration.clone()
    }

    fn build_registration(
        runtime: Arc<CohereRuntime>,
    ) -> Result<ProviderRegistration, ProviderRegistrationError> {
        let language_runtime = runtime.clone();
        let embedding_runtime = runtime.clone();
        let rerank_runtime = runtime.clone();
        let transcription_runtime = runtime.clone();
        ProviderRegistration::from_language(
            runtime.language_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(CohereLanguageModel::new(
                    language_runtime.clone(),
                    model,
                )))
            }),
        )
        .bind_embedding(
            runtime.scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(CohereEmbeddingModel::new(
                    embedding_runtime.clone(),
                    model,
                )))
            }),
        )?
        .bind_rerank(
            runtime.scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(CohereRerankModel::new(
                    rerank_runtime.clone(),
                    model,
                )))
            }),
        )?
        .bind_transcription(
            runtime.transcription_scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(CohereTranscriptionModel::new(
                    transcription_runtime.clone(),
                    model,
                )))
            }),
        )
    }

    pub fn profile(&self) -> &CohereProfile {
        &self.profile
    }

    /// Return evidence-backed portable and provider-native support claims.
    pub fn support_manifest(&self) -> &ProviderSupportManifest {
        self.support_manifest.as_ref()
    }

    fn create_embedding_model(&self, model: ModelId) -> CohereEmbeddingModel {
        CohereEmbeddingModel::new(self.runtime.clone(), model)
    }

    fn create_rerank_model(&self, model: ModelId) -> CohereRerankModel {
        CohereRerankModel::new(self.runtime.clone(), model)
    }
}

impl Provider for CohereProvider {
    fn provider_id(&self) -> &siumai_core::ProviderId {
        self.support_manifest.provider_id()
    }
}

impl LanguageModelProvider for CohereProvider {
    type Model = CohereLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        CohereProvider::language_model(self, model)
    }
}

impl EmbeddingModelProvider for CohereProvider {
    type Model = CohereEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_embedding_model(model))
    }
}

impl RerankModelProvider for CohereProvider {
    type Model = CohereRerankModel;

    fn rerank_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_rerank_model(model))
    }
}

impl TranscriptionModelProvider for CohereProvider {
    type Model = CohereTranscriptionModel;

    fn transcription_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        CohereProvider::transcription_model(self, model)
    }
}

impl fmt::Debug for CohereProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CohereProvider")
            .field("scope", &self.runtime.scope)
            .field("transport", &"shared")
            .finish()
    }
}

/// Builder for one immutable Cohere provider runtime.
pub struct CohereProviderBuilder {
    api_key: SecretString,
    endpoint: Option<EndpointConfig>,
    http_transport_settings: ProviderHttpTransportSettings,
}

impl CohereProviderBuilder {
    fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: SecretString::from(api_key.into()),
            endpoint: None,
            http_transport_settings: ProviderHttpTransportSettings::default(),
        }
    }

    /// Replace the official endpoint with an explicitly validated endpoint.
    ///
    /// A trailing `/v2` becomes `/v1` for model listing. A base ending in `/v1`
    /// already includes the catalog version. Other bases receive `/v1/models`.
    /// Existing v2 operations always append their operation to the supplied base.
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.endpoint = Some(endpoint);
        self
    }

    /// Apply the complete provider stateless-HTTP infrastructure settings.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    /// Validate static settings and build one shared transport runtime.
    pub fn build(self) -> Result<CohereProvider, CohereConfigError> {
        let api_key = self.api_key.expose_secret();
        if api_key.is_empty()
            || api_key.len() > MAX_CREDENTIAL_BYTES
            || !api_key.bytes().all(|byte| byte.is_ascii_graphic())
        {
            return Err(CohereConfigError::InvalidApiKey);
        }
        let verified_endpoint = self.endpoint.is_none();
        let endpoint = match self.endpoint {
            Some(endpoint) => endpoint,
            None => default_endpoint()?,
        };
        let profile = if verified_endpoint {
            CohereProfile::current()?
        } else {
            CohereProfile::custom()?
        };
        let support_manifest = Arc::new(ProviderSupportManifest::new(
            profile.scope().provider_id().clone(),
            [profile.provider_profile().clone()],
            if verified_endpoint {
                vec![transcription_support_claim()?, models_support_claim()?]
            } else {
                Vec::new()
            },
        )?);
        let scope = profile.scope();
        let auth = HeaderAuth {
            name: AUTHORIZATION,
            prefix: "Bearer ",
            encoding_error: "Cohere API key could not be encoded as an authorization header",
            conflict_kind: ErrorKind::Configuration,
            conflict_error: "Cohere credential conflicts with the transport contract",
        }
        .into_applier(self.api_key);
        let (endpoint, routes) = CohereRoutes::for_endpoint(endpoint)?;
        let transport = ProviderTransport::builder(endpoint)
            .with_auth(auth)
            .with_http_transport_settings(self.http_transport_settings)
            .build()?;
        let runtime = Arc::new(CohereRuntime {
            scope,
            language_scope: profile.language_scope(),
            transcription_scope: profile.transcription_scope(),
            instance_id: ProviderInstanceId::new(),
            routes,
            transport,
            replay_safety: ReplaySafety::Never,
        });
        let registration = CohereProvider::build_registration(runtime.clone())?;
        Ok(CohereProvider {
            runtime,
            profile,
            registration,
            support_manifest,
        })
    }
}

impl fmt::Debug for CohereProviderBuilder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CohereProviderBuilder")
            .field("api_key", &"[REDACTED]")
            .field("has_custom_endpoint", &self.endpoint.is_some())
            .field("http_transport_settings", &self.http_transport_settings)
            .finish()
    }
}

pub(crate) struct CohereRuntime {
    pub(crate) scope: Arc<ProviderScope>,
    pub(crate) language_scope: Arc<ProviderScope>,
    pub(crate) transcription_scope: Arc<ProviderScope>,
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) routes: CohereRoutes,
    pub(crate) transport: ProviderTransport,
    pub(crate) replay_safety: ReplaySafety,
}

// Keep the common path prefix on one transport. Only a final /v2 selects the
// sibling version layout. Unversioned custom bases retain their original paths.
pub(crate) struct CohereRoutes {
    pub(crate) chat: &'static str,
    pub(crate) embed: &'static str,
    pub(crate) rerank: &'static str,
    pub(crate) transcriptions: &'static str,
    pub(crate) models: &'static str,
}

impl CohereRoutes {
    fn for_endpoint(endpoint: EndpointConfig) -> Result<(EndpointConfig, Self), EndpointError> {
        let base = endpoint.expose_base_url();
        let path = base.path();
        if let Some(prefix) = path
            .strip_suffix("/v2")
            .or_else(|| path.strip_suffix("/v2/"))
        {
            let mut root = base.clone();
            root.set_path(&format!("{prefix}/"));
            let endpoint = EndpointConfig::new(root.as_str(), endpoint.policy())?;
            Ok((
                endpoint,
                Self {
                    chat: "v2/chat",
                    embed: "v2/embed",
                    rerank: "v2/rerank",
                    transcriptions: "v2/audio/transcriptions",
                    models: "v1/models",
                },
            ))
        } else {
            let models = if path.ends_with("/v1") || path.ends_with("/v1/") {
                "models"
            } else {
                "v1/models"
            };
            Ok((
                endpoint,
                Self {
                    chat: "chat",
                    embed: "embed",
                    rerank: "rerank",
                    transcriptions: "audio/transcriptions",
                    models,
                },
            ))
        }
    }
}

impl fmt::Debug for CohereRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CohereRuntime")
            .field("scope", &self.scope)
            .field("transport", &"shared")
            .field("replay_safety", &self.replay_safety)
            .finish()
    }
}

fn parse_model_id(model: impl Into<String>) -> Result<ModelId, ModelLookupError> {
    ModelId::new(model.into()).map_err(ModelLookupError::from)
}

fn default_endpoint() -> Result<EndpointConfig, EndpointError> {
    EndpointConfig::official(COHERE_V2_BASE_URL, OfficialOrigin::new(COHERE_ORIGIN)?)
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CohereConfigError {
    #[error("COHERE_API_KEY must be set to a non-empty API key")]
    MissingApiKey,
    #[error("invalid Cohere provider identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid Cohere support profile: {0}")]
    Profile(#[from] CohereProfileError),
    #[error("Cohere API key is empty or contains invalid bytes")]
    InvalidApiKey,
    #[error("invalid Cohere endpoint: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("invalid Cohere transport settings: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("invalid Cohere default registration: {0}")]
    Registration(#[from] ProviderRegistrationError),
    #[error("invalid Cohere support manifest: {0}")]
    SupportManifest(#[from] SupportManifestError),
    #[error("invalid Cohere support evidence: {0}")]
    SupportEvidence(#[from] siumai_core::ProfileError),
    #[error("invalid Cohere support verification date")]
    SupportVerificationDate,
}

fn models_support_claim() -> Result<VerifiedNativeSupportClaim, CohereConfigError> {
    let verified_at = jiff::civil::Date::new(2026, 12, 16)
        .ok()
        .ok_or(CohereConfigError::SupportVerificationDate)?;
    Ok(VerifiedNativeSupportClaim::new(
        NativeSupportScope::surface(
            siumai_core::ProviderId::new(super::profile::PROVIDER_ID)?,
            siumai_core::PlatformId::new(super::profile::PLATFORM_ID)?,
            NativeSurfaceKind::Resource,
            NativeSurfaceId::new("models")?,
        ),
        VerifiedFidelity::Native,
        ApiStability::Stable,
        NativeVerificationEvidence::new(
            OfficialSource::new("https://docs.cohere.com/v2/reference/list-models")?,
            VerificationDate::new(verified_at),
        ),
    ))
}

fn transcription_support_claim() -> Result<VerifiedNativeSupportClaim, CohereConfigError> {
    let verified_at = jiff::civil::Date::new(2026, 12, 10)
        .ok()
        .ok_or(CohereConfigError::SupportVerificationDate)?;
    Ok(VerifiedNativeSupportClaim::new(
        NativeSupportScope::surface(
            siumai_core::ProviderId::new(super::profile::PROVIDER_ID)?,
            siumai_core::PlatformId::new(super::profile::PLATFORM_ID)?,
            NativeSurfaceKind::Resource,
            NativeSurfaceId::new("audio-transcriptions")?,
        ),
        VerifiedFidelity::Native,
        ApiStability::Stable,
        NativeVerificationEvidence::new(
            OfficialSource::new(TRANSCRIPTION_SOURCE)?,
            VerificationDate::new(verified_at),
        )
        .with_upstream(UpstreamLifecycle::new(
            Some(UpstreamMaturity::Stable),
            Some(UpstreamSupportStatus::Active),
            None,
        )),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::ModelFamily;
    use siumai_transport::TransportLimits;

    #[test]
    fn builder_accepts_one_http_transport_settings_snapshot() {
        let limits = TransportLimits {
            max_response_bytes: 96 * 1024,
            ..TransportLimits::default()
        };
        let settings = ProviderHttpTransportSettings::default()
            .with_limits(limits)
            .expect("valid settings");
        let provider = CohereProvider::builder("test-key")
            .with_endpoint(
                EndpointConfig::local_explicit("http://127.0.0.1:9/v2").expect("local endpoint"),
            )
            .with_http_transport_settings(settings)
            .build()
            .expect("provider");

        assert_eq!(
            provider.runtime.transport.limits().max_response_bytes,
            96 * 1024
        );
    }

    #[test]
    fn default_registration_exposes_native_families() {
        let provider = CohereProvider::builder("test-key")
            .with_endpoint(
                EndpointConfig::local_explicit("http://127.0.0.1:9/v2").expect("local endpoint"),
            )
            .build()
            .expect("provider");
        let registration = provider.registration();

        assert!(registration.supports_family(ModelFamily::Language));
        assert_eq!(
            registration
                .scope(ModelFamily::Language)
                .unwrap()
                .api_mode()
                .unwrap()
                .as_str(),
            "v2-chat"
        );
        assert!(registration.supports_family(ModelFamily::Embedding));
        assert!(registration.supports_family(ModelFamily::Rerank));
        assert_eq!(
            registration.scope(ModelFamily::Embedding),
            registration.scope(ModelFamily::Rerank)
        );
        assert_eq!(
            registration
                .embedding_model(ModelId::new("future-embed").expect("model ID"))
                .expect("embedding model")
                .descriptor()
                .family(),
            ModelFamily::Embedding
        );
        assert_eq!(
            registration
                .rerank_model(ModelId::new("future-rerank").expect("model ID"))
                .expect("rerank model")
                .descriptor()
                .family(),
            ModelFamily::Rerank
        );
    }
}
