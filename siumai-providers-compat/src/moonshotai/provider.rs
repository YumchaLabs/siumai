//! Long-lived Moonshot AI provider and synchronous Kimi model construction.

use std::fmt;
use std::sync::Arc;

use crate::internal::compat_delegate::{
    branded_credential, delegate_language_model, resolve_replay_domain, with_mode_defaults,
};
use crate::internal::support::native_claim;
use crate::openai_compatible::{
    CredentialSourceError, OpenAiCompatibleApiMode, OpenAiCompatibleConfigError,
    OpenAiCompatibleLanguageModel, OpenAiCompatibleProvider,
};
use siumai_core::{
    ApiStability, InvalidId, LanguageModelProvider, Model, ModelId, ModelLookupError,
    NativeSurfaceKind, ProfileError, Provider, ProviderInstanceId, ProviderOptionError,
    ProviderRegistration, ProviderSupportManifest, ReplayDomain, SupportManifestError,
    TypedProviderOptions,
};
use siumai_transport::{
    EndpointConfig, EndpointError, OfficialOrigin, ProviderHttpTransportSettings,
    ProviderTransport, TransportConfigError,
};
use thiserror::Error as ThisError;

use crate::moonshotai::files::{KimiFiles, MoonshotNativeRuntime};
use crate::moonshotai::language::{DEFAULT_BASE_URL, PROVIDER_ID, profile};
use crate::moonshotai::options::KimiLanguageOptions;

const OFFICIAL_ORIGIN: &str = "https://api.moonshot.ai";
const OFFICIAL_REPLAY_DOMAIN: &str = "moonshotai-kimi-public-api";
const FILES_SOURCE: &str = "https://platform.kimi.ai/docs/api/files";
const FILES_VERIFIED_ON: &str = "2026-08-08";

branded_credential!(
    /// Moonshot AI credential source.
    MoonshotCredential
);

/// Long-lived, model-independent Moonshot AI provider for the Kimi product surface.
#[derive(Clone)]
pub struct MoonshotProvider {
    language: OpenAiCompatibleProvider,
    native: Arc<MoonshotNativeRuntime>,
    registration: ProviderRegistration,
    support_manifest: Arc<ProviderSupportManifest>,
}

impl MoonshotProvider {
    /// Construct the default provider using `MOONSHOT_API_KEY`.
    pub fn from_env() -> Result<Self, MoonshotConfigError> {
        let key = siumai_compat_core::env::nonblank("MOONSHOT_API_KEY")
            .ok_or(MoonshotConfigError::MissingApiKey)?;
        Self::from_api_key(key)
    }

    pub fn builder(credential: MoonshotCredential) -> MoonshotProviderBuilder {
        MoonshotProviderBuilder::new(credential)
    }

    pub fn from_api_key(api_key: impl Into<String>) -> Result<Self, MoonshotConfigError> {
        Self::builder(MoonshotCredential::api_key(api_key)).build()
    }

    /// Create a lightweight Kimi Chat Completions model from an open textual model ID.
    pub fn language(
        &self,
        model: impl Into<String>,
    ) -> Result<MoonshotLanguageModel, ModelLookupError> {
        self.chat_completions(model)
    }

    pub fn chat_completions(
        &self,
        model: impl Into<String>,
    ) -> Result<MoonshotLanguageModel, ModelLookupError> {
        self.language
            .chat_completions(model)
            .map(|inner| MoonshotLanguageModel { inner })
    }

    /// Registration for the Kimi Chat Completions family surface.
    pub fn registration(&self) -> ProviderRegistration {
        self.registration.clone()
    }

    /// Provider-owned Kimi Files lifecycle.
    pub fn files(&self) -> KimiFiles {
        KimiFiles::new(self.native.clone())
    }

    pub fn support_manifest(&self) -> &ProviderSupportManifest {
        &self.support_manifest
    }

    /// Inspect the exact support evidence for this configured endpoint.
    ///
    /// The official endpoint exposes verified Kimi evidence. Caller-controlled endpoints retain
    /// the Moonshot AI provider identity but expose only generic compatibility evidence.
    pub fn profile(&self) -> &siumai_core::ProviderProfile {
        self.language.profile().provider_profile()
    }
}

crate::internal::compat_delegate::delegate_model_catalog!(MoonshotProvider, |p| &p.language);

impl Provider for MoonshotProvider {
    fn provider_id(&self) -> &siumai_core::ProviderId {
        self.support_manifest.provider_id()
    }
}

impl LanguageModelProvider for MoonshotProvider {
    type Model = MoonshotLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.language(model.to_string())
    }
}

impl fmt::Debug for MoonshotProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MoonshotProvider")
            .field("provider_id", &PROVIDER_ID)
            .finish()
    }
}

/// Builder for one immutable Moonshot AI provider runtime.
pub struct MoonshotProviderBuilder {
    credential: MoonshotCredential,
    endpoint: Result<EndpointConfig, EndpointError>,
    provider_selected_endpoint: bool,
    replay_domain: Option<ReplayDomain>,
    http_transport_settings: ProviderHttpTransportSettings,
    language_defaults: KimiLanguageOptions,
}

impl MoonshotProviderBuilder {
    fn new(credential: MoonshotCredential) -> Self {
        Self {
            credential,
            endpoint: official_endpoint(),
            provider_selected_endpoint: true,
            replay_domain: None,
            http_transport_settings: ProviderHttpTransportSettings::default(),
            language_defaults: KimiLanguageOptions::default(),
        }
    }

    /// Replace the provider-owned endpoint with a caller-controlled endpoint.
    ///
    /// Ownership remains caller-controlled even when `endpoint` uses an official transport
    /// policy. A matching custom replay domain is required before [`Self::build`].
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.endpoint = Ok(endpoint);
        self.provider_selected_endpoint = false;
        self
    }

    /// Replace the default endpoint with a caller-selected public endpoint.
    ///
    /// Call [`Self::with_replay_domain`] with an explicit custom audience before building.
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

    pub fn with_language_defaults(mut self, defaults: KimiLanguageOptions) -> Self {
        self.language_defaults = defaults;
        self
    }

    pub fn build(self) -> Result<MoonshotProvider, MoonshotConfigError> {
        self.language_defaults.validate()?;
        let endpoint = self.endpoint?;
        let verified_endpoint = self.provider_selected_endpoint;
        let replay_domain = resolve_replay_domain(
            self.replay_domain,
            verified_endpoint,
            OFFICIAL_REPLAY_DOMAIN,
            MoonshotConfigError::CustomEndpointRequiresReplayDomain,
            MoonshotConfigError::ReplayAudienceMismatch,
        )?;

        self.credential.0.validate_static()?;
        let auth = self.credential.0.into_auth();
        let profile = profile(endpoint.clone(), replay_domain, verified_endpoint)?;
        let native_claims = if verified_endpoint {
            vec![native_claim::<MoonshotConfigError>(
                (PROVIDER_ID, "kimi-public-api"),
                "files-basic-lifecycle",
                NativeSurfaceKind::Resource,
                ApiStability::Stable,
                FILES_SOURCE,
                FILES_VERIFIED_ON,
            )?]
        } else {
            Vec::new()
        };
        let support_manifest = Arc::new(ProviderSupportManifest::new(
            siumai_core::ProviderId::new(PROVIDER_ID)?,
            [profile.provider_profile().clone()],
            native_claims,
        )?);
        let instance_id = ProviderInstanceId::new();
        let transport = ProviderTransport::builder(endpoint)
            .with_auth(auth)
            .with_http_transport_settings(self.http_transport_settings)
            .build()?;
        let builder = OpenAiCompatibleProvider::builder_with_transport(profile, transport.clone())
            .with_provider_instance(instance_id);
        let builder = with_mode_defaults(
            builder,
            OpenAiCompatibleApiMode::ChatCompletions,
            &self.language_defaults,
            MoonshotConfigError::InvalidDefaultsShape,
        )?;

        let language = builder.build()?;
        let native = Arc::new(MoonshotNativeRuntime::new(transport));
        let registration = language
            .chat_completions_registration()
            .ok_or(MoonshotConfigError::MissingChatMode)?;
        Ok(MoonshotProvider {
            language,
            native,
            registration,
            support_manifest,
        })
    }
}

/// Concrete Kimi language model backed by one shared Moonshot AI provider runtime.
#[derive(Clone)]
pub struct MoonshotLanguageModel {
    inner: OpenAiCompatibleLanguageModel,
}

delegate_language_model!(MoonshotLanguageModel, |this| &this.inner);

impl fmt::Debug for MoonshotLanguageModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MoonshotLanguageModel")
            .field("descriptor", self.descriptor())
            .finish()
    }
}

fn official_endpoint() -> Result<EndpointConfig, EndpointError> {
    EndpointConfig::official(DEFAULT_BASE_URL, OfficialOrigin::new(OFFICIAL_ORIGIN)?)
}

#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum MoonshotConfigError {
    #[error("MOONSHOT_API_KEY must be set to a non-empty API key")]
    MissingApiKey,
    #[error("invalid Moonshot AI identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid Moonshot AI endpoint: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("invalid Moonshot AI compatible profile or runtime: {0}")]
    Compatible(#[from] OpenAiCompatibleConfigError),
    #[error("invalid Moonshot AI credential: {0}")]
    Credential(#[from] CredentialSourceError),
    #[error("invalid Moonshot AI native transport: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("invalid Moonshot AI support evidence: {0}")]
    SupportEvidence(#[from] ProfileError),
    #[error("invalid Moonshot AI model catalog: {0}")]
    Catalog(#[from] siumai_core::CatalogError),
    #[error("invalid Kimi wire dialect: {0}")]
    Dialect(#[from] siumai_protocol_openai::chat_completions::DialectError),
    #[error("invalid Moonshot AI support verification date: {0}")]
    SupportDate(#[from] jiff::Error),
    #[error("invalid Moonshot AI support manifest: {0}")]
    SupportManifest(#[from] SupportManifestError),
    #[error("invalid Kimi default options: {0}")]
    Options(#[from] ProviderOptionError),
    #[error("Kimi default options could not be serialized: {0}")]
    DefaultOptions(#[from] serde_json::Error),
    #[error("Kimi default options must serialize to an object")]
    InvalidDefaultsShape,
    #[error("the Moonshot AI profile omitted its required Chat Completions mode")]
    MissingChatMode,
    #[error("a caller-controlled Moonshot AI endpoint requires an explicit custom replay domain")]
    CustomEndpointRequiresReplayDomain,
    #[error("replay audience does not match the configured Moonshot AI endpoint ownership")]
    ReplayAudienceMismatch,
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{ApiModeId, ModelFamily, Provider, ReplayDomainId};
    use siumai_transport::EndpointPolicy;

    #[test]
    fn credentials_are_redacted() {
        let debug = format!("{:?}", MoonshotCredential::api_key("canary-secret"));
        assert!(!debug.contains("canary-secret"));
        assert!(debug.contains("REDACTED"));
    }

    #[test]
    fn builder_accepts_one_http_transport_settings_snapshot() {
        MoonshotProvider::builder(MoonshotCredential::api_key("test-key"))
            .with_http_transport_settings(ProviderHttpTransportSettings::default())
            .build()
            .expect("provider");
    }

    #[test]
    fn provider_owned_endpoint_exposes_dated_kimi_evidence() {
        let provider = MoonshotProvider::builder(MoonshotCredential::unauthenticated())
            .build()
            .expect("official provider");
        let claims = provider
            .profile()
            .verified_claims()
            .expect("verified claims");

        assert_eq!(provider.provider_id().as_str(), PROVIDER_ID);
        assert_eq!(claims.len(), 1);
        assert_eq!(
            claims[0].evidence().source().as_str(),
            crate::moonshotai::OFFICIAL_SOURCE
        );
        assert!(
            provider
                .language("kimi-k4-future")
                .expect("future model remains open")
                .descriptor()
                .model()
                .as_str()
                .starts_with("kimi-")
        );
    }

    #[test]
    fn caller_endpoint_requires_custom_replay_even_when_marked_official() {
        let endpoint = EndpointConfig::official(
            "https://relay.example.test/v1",
            OfficialOrigin::new("https://relay.example.test").expect("origin"),
        )
        .expect("endpoint");
        assert!(matches!(endpoint.policy(), EndpointPolicy::Official(_)));

        let missing = MoonshotProvider::builder(MoonshotCredential::unauthenticated())
            .with_endpoint(endpoint.clone())
            .build()
            .expect_err("caller endpoint needs an explicit replay domain");
        assert!(matches!(
            missing,
            MoonshotConfigError::CustomEndpointRequiresReplayDomain
        ));

        let official_audience = MoonshotProvider::builder(MoonshotCredential::unauthenticated())
            .with_endpoint(endpoint.clone())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("forged-official").expect("domain"),
            ))
            .build()
            .expect_err("caller endpoint cannot inherit official replay");
        assert!(matches!(
            official_audience,
            MoonshotConfigError::ReplayAudienceMismatch
        ));

        let provider = MoonshotProvider::builder(MoonshotCredential::unauthenticated())
            .with_endpoint(endpoint)
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("tenant-relay").expect("domain"),
            ))
            .build()
            .expect("custom provider");
        assert_eq!(provider.provider_id().as_str(), PROVIDER_ID);
        assert!(provider.profile().verified_claims().is_none());
        assert!(provider.profile().generic_claims().is_some());
    }

    #[test]
    fn future_model_ids_remain_callable_without_network_lookup() {
        let provider = MoonshotProvider::builder(MoonshotCredential::unauthenticated())
            .with_endpoint(
                EndpointConfig::local_explicit("http://127.0.0.1:9/v1").expect("local endpoint"),
            )
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("test-endpoint").expect("domain"),
            ))
            .build()
            .expect("provider");
        let model = provider.language("kimi-k4-future").expect("future model");

        assert_eq!(provider.provider_id().as_str(), PROVIDER_ID);
        assert_eq!(model.descriptor().model().as_str(), "kimi-k4-future");
        assert_eq!(
            provider
                .registration()
                .api_mode(ModelFamily::Language)
                .map(ApiModeId::as_str),
            Some("chat-completions")
        );
    }
}
