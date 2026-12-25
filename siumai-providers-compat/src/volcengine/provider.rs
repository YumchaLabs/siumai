//! Long-lived Volcengine provider and synchronous ARK model construction.

use std::fmt;
use std::sync::Arc;

use crate::internal::compat_delegate::{
    branded_credential, delegate_language_model, resolve_replay_domain,
    with_chat_and_responses_defaults,
};
use crate::internal::support::{media_scope, native_claim};
use crate::openai_compatible::{
    CredentialSourceError, OpenAiCompatibleApiMode, OpenAiCompatibleConfigError,
    OpenAiCompatibleLanguageModel, OpenAiCompatibleProvider,
};
use siumai_compat_core::support::verification_date;
use siumai_core::{
    ApiModeId, ApiStability, GenericSupportClaim, ImageModelProvider, InvalidId,
    LanguageModelProvider, Model, ModelCatalog, ModelFamily, ModelId, ModelLookupError,
    NativeSurfaceKind, OfficialSource, PlatformId, ProfileError, ProfileId, ProtocolContractId,
    ProtocolId, Provider, ProviderId, ProviderInstanceId, ProviderOptionError, ProviderOptions,
    ProviderProfile, ProviderRegistration, ProviderRegistrationError, ProviderScope,
    ProviderSupportManifest, ReplayDomain, SupportManifestError, SupportScope,
    TypedProviderOptions, VerificationEvidence, VerifiedFidelity, VerifiedNativeSupportClaim,
    VerifiedSupportClaim, VideoModelProvider,
};
use siumai_transport::{
    EndpointConfig, EndpointError, OfficialOrigin, ProviderHttpTransportSettings,
    ProviderTransport, TransportConfigError,
};
use thiserror::Error as ThisError;

use crate::volcengine::image::{ARK_IMAGE_API_MODE, ArkImageModel, ArkImageOptions, ArkImages};
use crate::volcengine::language::{
    DEFAULT_BASE_URL, PLATFORM_ID, PROVIDER_ID, VolcengineProfileError, profile,
};
use crate::volcengine::native::{ArkNativeRuntime, SharedArkNativeRuntime};
use crate::volcengine::options::{ArkChatOptions, ArkResponsesOptions};
use crate::volcengine::video::{ArkVideoModel, ArkVideoTasks};

const OFFICIAL_ORIGIN: &str = "https://ark.cn-beijing.volces.com";
const OFFICIAL_REPLAY_DOMAIN: &str = "volcengine-ark-cn-beijing";
const BYTEPLUS_SOUTHEAST_BASE_URL: &str = "https://ark.ap-southeast.bytepluses.com/api/v3";
const BYTEPLUS_SOUTHEAST_ORIGIN: &str = "https://ark.ap-southeast.bytepluses.com";
const BYTEPLUS_SOUTHEAST_REPLAY_DOMAIN: &str = "volcengine-byteplus-ap-southeast";
const ARK_IMAGE_PROTOCOL: &str = "ark-images";
const IMAGE_SOURCE: &str = "https://api.volcengine.com/api-docs/view?action=ImageGenerations&serviceCode=ark&version=2024-01-01";
const VIDEO_SOURCE: &str = "https://api.volcengine.com/api-docs/view?action=CreateContentsGenerationsTasks&serviceCode=ark&version=2024-01-01";
const MEDIA_VERIFIED_ON: &str = "2026-08-08";

/// Official Volcengine ARK and BytePlus ModelArk regional endpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VolcengineRegion {
    /// China (Beijing): `https://ark.cn-beijing.volces.com/api/v3` (default).
    #[default]
    ChinaBeijing,
    /// BytePlus ModelArk Asia-Pacific Southeast (Singapore):
    /// `https://ark.ap-southeast.bytepluses.com/api/v3`.
    BytePlusSoutheast,
}

impl VolcengineRegion {
    pub const fn base_url(self) -> &'static str {
        match self {
            Self::ChinaBeijing => DEFAULT_BASE_URL,
            Self::BytePlusSoutheast => BYTEPLUS_SOUTHEAST_BASE_URL,
        }
    }

    pub const fn origin(self) -> &'static str {
        match self {
            Self::ChinaBeijing => OFFICIAL_ORIGIN,
            Self::BytePlusSoutheast => BYTEPLUS_SOUTHEAST_ORIGIN,
        }
    }

    const fn replay_domain_id(self) -> &'static str {
        match self {
            Self::ChinaBeijing => OFFICIAL_REPLAY_DOMAIN,
            Self::BytePlusSoutheast => BYTEPLUS_SOUTHEAST_REPLAY_DOMAIN,
        }
    }

    fn official_endpoint(self) -> Result<EndpointConfig, EndpointError> {
        EndpointConfig::official(self.base_url(), OfficialOrigin::new(self.origin())?)
    }
}

/// Public Volcengine ARK language API selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VolcengineLanguageApi {
    ChatCompletions,
    #[default]
    Responses,
}

impl From<VolcengineLanguageApi> for OpenAiCompatibleApiMode {
    fn from(value: VolcengineLanguageApi) -> Self {
        match value {
            VolcengineLanguageApi::ChatCompletions => Self::ChatCompletions,
            VolcengineLanguageApi::Responses => Self::Responses,
        }
    }
}

branded_credential!(
    /// Volcengine credential source.
    VolcengineCredential
);

/// Long-lived, model-independent Volcengine provider for ARK language APIs.
#[derive(Clone)]
pub struct VolcengineProvider {
    language: OpenAiCompatibleProvider,
    native: SharedArkNativeRuntime,
    image_scope: Arc<ProviderScope>,
    video_scope: Arc<ProviderScope>,
    image_defaults: ArkImageOptions,
    chat_registration: ProviderRegistration,
    responses_registration: ProviderRegistration,
    support_manifest: Arc<ProviderSupportManifest>,
}

impl VolcengineProvider {
    /// Construct the default provider using `ARK_API_KEY`.
    pub fn from_env() -> Result<Self, VolcengineConfigError> {
        let key = siumai_compat_core::env::nonblank("ARK_API_KEY")
            .ok_or(VolcengineConfigError::MissingApiKey)?;
        Self::from_api_key(key)
    }

    pub fn builder(credential: VolcengineCredential) -> VolcengineProviderBuilder {
        VolcengineProviderBuilder::new(credential)
    }

    pub fn from_api_key(api_key: impl Into<String>) -> Result<Self, VolcengineConfigError> {
        Self::builder(VolcengineCredential::api_key(api_key)).build()
    }

    /// Create a lightweight model in the provider's recommended Responses mode.
    pub fn language(
        &self,
        model: impl Into<String>,
    ) -> Result<VolcengineLanguageModel, ModelLookupError> {
        self.responses(model)
    }

    pub fn chat_completions(
        &self,
        model: impl Into<String>,
    ) -> Result<VolcengineLanguageModel, ModelLookupError> {
        self.language_for(VolcengineLanguageApi::ChatCompletions, model)
    }

    pub fn responses(
        &self,
        model: impl Into<String>,
    ) -> Result<VolcengineLanguageModel, ModelLookupError> {
        self.language_for(VolcengineLanguageApi::Responses, model)
    }

    pub fn language_for(
        &self,
        api: VolcengineLanguageApi,
        model: impl Into<String>,
    ) -> Result<VolcengineLanguageModel, ModelLookupError> {
        self.language
            .language_for(api.into(), model)
            .map(|inner| VolcengineLanguageModel { inner, api })
    }

    /// Create a lightweight provider-neutral image handle over ARK Images.
    pub fn image(&self, model: impl Into<String>) -> Result<ArkImageModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_image_model(model))
    }

    /// Provider-owned ARK image-generation surface.
    pub fn images(&self) -> ArkImages {
        ArkImages::new(self.native.clone())
    }

    /// Provider-owned ARK asynchronous video task lifecycle.
    pub fn video_tasks(&self) -> ArkVideoTasks {
        ArkVideoTasks::new(self.native.clone())
    }

    /// Acquire a portable ARK video model.
    pub fn video_model(&self, model: ModelId) -> Result<ArkVideoModel, ModelLookupError> {
        VideoModelProvider::video_model(self, model)
    }

    /// Registration for the recommended Responses mode.
    pub fn registration(&self) -> ProviderRegistration {
        self.responses_registration.clone()
    }

    pub fn chat_completions_registration(&self) -> ProviderRegistration {
        self.chat_registration.clone()
    }

    pub fn responses_registration(&self) -> ProviderRegistration {
        self.responses_registration.clone()
    }

    pub fn registration_for(&self, api: VolcengineLanguageApi) -> ProviderRegistration {
        match api {
            VolcengineLanguageApi::ChatCompletions => self.chat_completions_registration(),
            VolcengineLanguageApi::Responses => self.responses_registration(),
        }
    }

    /// Inspect support evidence for this configured endpoint.
    ///
    /// The provider-owned default endpoint exposes verified ARK evidence. Caller-controlled
    /// endpoints retain the Volcengine identity but expose generic compatibility claims only.
    pub fn profile(&self) -> &siumai_core::ProviderProfile {
        self.language.profile().provider_profile()
    }

    pub fn support_manifest(&self) -> &ProviderSupportManifest {
        &self.support_manifest
    }

    fn create_image_model(&self, model: ModelId) -> ArkImageModel {
        ArkImageModel::new(
            self.native.clone(),
            self.image_scope.clone(),
            model,
            self.image_defaults.clone(),
        )
    }
}

crate::internal::compat_delegate::delegate_model_catalog!(VolcengineProvider, |p| &p.language);

impl Provider for VolcengineProvider {
    fn provider_id(&self) -> &siumai_core::ProviderId {
        self.support_manifest.provider_id()
    }
}

impl ImageModelProvider for VolcengineProvider {
    type Model = ArkImageModel;

    fn image_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_image_model(model))
    }
}

impl VideoModelProvider for VolcengineProvider {
    type Model = ArkVideoModel;

    fn video_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(ArkVideoModel::new(
            self.native.clone(),
            self.video_scope.clone(),
            model,
        ))
    }
}

impl LanguageModelProvider for VolcengineProvider {
    type Model = VolcengineLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.responses(model.to_string())
    }
}

impl fmt::Debug for VolcengineProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VolcengineProvider")
            .field("provider_id", &PROVIDER_ID)
            .finish()
    }
}

/// Builder for one immutable Volcengine provider runtime.
pub struct VolcengineProviderBuilder {
    credential: VolcengineCredential,
    endpoint: Result<EndpointConfig, EndpointError>,
    provider_selected_endpoint: bool,
    official_replay_domain: &'static str,
    replay_domain: Option<ReplayDomain>,
    http_transport_settings: ProviderHttpTransportSettings,
    chat_defaults: ArkChatOptions,
    responses_defaults: ArkResponsesOptions,
    image_defaults: ArkImageOptions,
}

impl VolcengineProviderBuilder {
    fn new(credential: VolcengineCredential) -> Self {
        let region = VolcengineRegion::default();
        Self {
            credential,
            endpoint: region.official_endpoint(),
            provider_selected_endpoint: true,
            official_replay_domain: region.replay_domain_id(),
            replay_domain: None,
            http_transport_settings: ProviderHttpTransportSettings::default(),
            chat_defaults: ArkChatOptions::default(),
            responses_defaults: ArkResponsesOptions::default(),
            image_defaults: ArkImageOptions::default(),
        }
    }

    /// Select an official Volcengine ARK or BytePlus ModelArk regional endpoint.
    pub fn with_region(mut self, region: VolcengineRegion) -> Self {
        self.endpoint = region.official_endpoint();
        self.provider_selected_endpoint = true;
        self.official_replay_domain = region.replay_domain_id();
        self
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

    /// Bind provider-native replay data to a caller-declared non-secret endpoint audience.
    pub fn with_replay_domain(mut self, replay_domain: ReplayDomain) -> Self {
        self.replay_domain = Some(replay_domain);
        self
    }

    /// Apply the complete provider stateless-HTTP infrastructure settings.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    pub fn with_chat_defaults(mut self, defaults: ArkChatOptions) -> Self {
        self.chat_defaults = defaults;
        self
    }

    pub fn with_responses_defaults(mut self, defaults: ArkResponsesOptions) -> Self {
        self.responses_defaults = defaults;
        self
    }

    pub fn with_image_defaults(mut self, defaults: ArkImageOptions) -> Self {
        self.image_defaults = defaults;
        self
    }

    pub fn build(self) -> Result<VolcengineProvider, VolcengineConfigError> {
        self.chat_defaults.validate()?;
        self.responses_defaults.validate()?;
        ProviderOptions::typed(&self.image_defaults)?;
        let endpoint = self.endpoint?;
        let verified_endpoint = self.provider_selected_endpoint;
        let replay_domain = resolve_replay_domain(
            self.replay_domain,
            verified_endpoint,
            self.official_replay_domain,
            VolcengineConfigError::CustomEndpointRequiresReplayDomain,
            VolcengineConfigError::ReplayAudienceMismatch,
        )?;

        self.credential.0.validate_static()?;
        let auth = self.credential.0.into_auth();
        let profile = profile(endpoint.clone(), replay_domain.clone(), verified_endpoint)?;
        let image_scope = Arc::new(image_provider_scope(replay_domain.clone())?);
        let video_scope = Arc::new(media_scope(
            (PROVIDER_ID, PLATFORM_ID),
            &endpoint,
            replay_domain,
            verified_endpoint,
            "ark-video",
            "video-tasks",
        )?);
        let image_profile = image_support_profile(verified_endpoint)?;
        let native_claims = if verified_endpoint {
            native_media_claims()?
        } else {
            Vec::new()
        };
        let support_manifest = Arc::new(ProviderSupportManifest::new(
            ProviderId::new(PROVIDER_ID)?,
            [profile.provider_profile().clone(), image_profile],
            native_claims,
        )?);
        let instance_id = ProviderInstanceId::new();
        let transport = ProviderTransport::builder(endpoint)
            .with_auth(auth)
            .with_http_transport_settings(self.http_transport_settings)
            .build()?;
        let builder = OpenAiCompatibleProvider::builder_with_transport(profile, transport.clone())
            .with_provider_instance(instance_id.clone());
        let builder = with_chat_and_responses_defaults(
            builder,
            &self.chat_defaults,
            &self.responses_defaults,
            || VolcengineConfigError::InvalidDefaultsShape,
        )?;

        let language = builder.build()?;
        let native = Arc::new(ArkNativeRuntime::new(instance_id, transport));
        let media_registration = ProviderRegistration::from_image(
            image_scope.clone(),
            Arc::new({
                let native = native.clone();
                let image_scope = image_scope.clone();
                let image_defaults = self.image_defaults.clone();
                move |model| {
                    Ok(Arc::new(ArkImageModel::new(
                        native.clone(),
                        image_scope.clone(),
                        model,
                        image_defaults.clone(),
                    )))
                }
            }),
        )
        .bind_video(
            video_scope.clone(),
            Arc::new({
                let native = native.clone();
                let video_scope = video_scope.clone();
                move |model| {
                    Ok(Arc::new(ArkVideoModel::new(
                        native.clone(),
                        video_scope.clone(),
                        model,
                    )))
                }
            }),
        )?;
        let chat_registration = language
            .chat_completions_registration()
            .ok_or(VolcengineConfigError::MissingChatMode)?
            .merge(media_registration.clone())?;
        let responses_registration = language
            .responses_registration()
            .ok_or(VolcengineConfigError::MissingResponsesMode)?
            .merge(media_registration)?;
        Ok(VolcengineProvider {
            language,
            native,
            image_scope,
            video_scope,
            image_defaults: self.image_defaults,
            chat_registration,
            responses_registration,
            support_manifest,
        })
    }
}

/// Concrete ARK language model backed by one shared Volcengine provider runtime.
#[derive(Clone)]
pub struct VolcengineLanguageModel {
    inner: OpenAiCompatibleLanguageModel,
    api: VolcengineLanguageApi,
}

impl VolcengineLanguageModel {
    pub const fn api(&self) -> VolcengineLanguageApi {
        self.api
    }
}

delegate_language_model!(VolcengineLanguageModel, |this| &this.inner);

impl fmt::Debug for VolcengineLanguageModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VolcengineLanguageModel")
            .field("api", &self.api())
            .field("descriptor", self.descriptor())
            .finish()
    }
}

fn image_provider_scope(replay_domain: ReplayDomain) -> Result<ProviderScope, InvalidId> {
    Ok(ProviderScope::new(ProviderId::new(PROVIDER_ID)?)
        .with_platform(PlatformId::new(PLATFORM_ID)?)
        .with_protocol(ProtocolId::new(ARK_IMAGE_PROTOCOL)?)
        .with_api_mode(ApiModeId::new(ARK_IMAGE_API_MODE)?)
        .with_replay_domain(replay_domain))
}

fn image_support_profile(
    verified_endpoint: bool,
) -> Result<ProviderProfile, VolcengineConfigError> {
    let scope = SupportScope::new(
        ProviderId::new(PROVIDER_ID)?,
        PlatformId::new(PLATFORM_ID)?,
        ModelFamily::Image,
        ProtocolId::new(ARK_IMAGE_PROTOCOL)?,
        ApiModeId::new(ARK_IMAGE_API_MODE)?,
    );
    if !verified_endpoint {
        return Ok(ProviderProfile::generic(
            ProfileId::new("volcengine-ark-images-custom")?,
            GenericSupportClaim::new(scope, ApiStability::Experimental),
        ));
    }
    Ok(ProviderProfile::verified(
        ProfileId::new("volcengine-ark-images")?,
        vec![VerifiedSupportClaim::new(
            scope,
            VerifiedFidelity::Native,
            ApiStability::Stable,
            VerificationEvidence::new(
                OfficialSource::new(IMAGE_SOURCE)?,
                verification_date(MEDIA_VERIFIED_ON)?,
                ProtocolContractId::new("ark-image-generations-2026-08")?,
            ),
        )],
        ModelCatalog::default(),
    )?)
}

fn native_media_claims() -> Result<Vec<VerifiedNativeSupportClaim>, VolcengineConfigError> {
    [
        (
            "image-generation",
            NativeSurfaceKind::Resource,
            IMAGE_SOURCE,
        ),
        (
            "video-generation-tasks",
            NativeSurfaceKind::Job,
            VIDEO_SOURCE,
        ),
    ]
    .into_iter()
    .map(|(surface, kind, source)| {
        native_claim(
            (PROVIDER_ID, PLATFORM_ID),
            surface,
            kind,
            ApiStability::Stable,
            source,
            MEDIA_VERIFIED_ON,
        )
    })
    .collect()
}

#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum VolcengineConfigError {
    #[error("ARK_API_KEY must be set to a non-empty API key")]
    MissingApiKey,
    #[error("invalid Volcengine identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid Volcengine endpoint: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("invalid Volcengine profile: {0}")]
    Profile(#[from] VolcengineProfileError),
    #[error("invalid Volcengine credential or compatible runtime: {0}")]
    Compatible(#[from] OpenAiCompatibleConfigError),
    #[error("invalid Volcengine credential: {0}")]
    Credential(#[from] CredentialSourceError),
    #[error("invalid Volcengine native transport: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("invalid Volcengine support profile: {0}")]
    SupportProfile(#[from] ProfileError),
    #[error("invalid Volcengine support verification date: {0}")]
    SupportDate(#[from] jiff::Error),
    #[error("invalid Volcengine support manifest: {0}")]
    SupportManifest(#[from] SupportManifestError),
    #[error("invalid Volcengine registration: {0}")]
    Registration(#[from] ProviderRegistrationError),
    #[error("invalid ARK default options: {0}")]
    Options(#[from] ProviderOptionError),
    #[error("ARK default options could not be serialized: {0}")]
    DefaultOptions(#[from] serde_json::Error),
    #[error("ARK default options must serialize to an object")]
    InvalidDefaultsShape,
    #[error("the Volcengine profile omitted its required Chat Completions mode")]
    MissingChatMode,
    #[error("the Volcengine profile omitted its required Responses mode")]
    MissingResponsesMode,
    #[error("a caller-controlled Volcengine endpoint requires an explicit custom replay domain")]
    CustomEndpointRequiresReplayDomain,
    #[error("replay audience does not match the configured Volcengine endpoint ownership")]
    ReplayAudienceMismatch,
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{ApiModeId, ModelFamily, Provider, ReplayDomainId};
    use siumai_transport::EndpointPolicy;

    #[test]
    fn credentials_are_redacted() {
        let debug = format!("{:?}", VolcengineCredential::api_key("canary-secret"));
        assert!(!debug.contains("canary-secret"));
        assert!(debug.contains("REDACTED"));
    }

    #[test]
    fn builder_accepts_one_http_transport_settings_snapshot() {
        VolcengineProvider::builder(VolcengineCredential::api_key("test-key"))
            .with_http_transport_settings(ProviderHttpTransportSettings::default())
            .build()
            .expect("provider");
    }

    #[test]
    fn configured_provider_image_models_share_one_instance_capability() {
        let first = VolcengineProvider::builder(VolcengineCredential::api_key("first-key"))
            .build()
            .unwrap();
        let second = VolcengineProvider::builder(VolcengineCredential::api_key("second-key"))
            .build()
            .unwrap();

        let first_model = first.image("future-image").unwrap();
        let same_provider = first.image("another-image").unwrap();
        let other_provider = second.image("future-image").unwrap();

        assert_eq!(
            first_model.descriptor().instance_id(),
            same_provider.descriptor().instance_id()
        );
        assert_ne!(
            first_model.descriptor().instance_id(),
            other_provider.descriptor().instance_id()
        );
    }

    #[test]
    fn caller_endpoint_requires_custom_replay_even_when_marked_official() {
        let endpoint = EndpointConfig::official(
            "https://relay.example.test/api/v3",
            OfficialOrigin::new("https://relay.example.test").expect("origin"),
        )
        .expect("endpoint");
        assert!(matches!(endpoint.policy(), EndpointPolicy::Official(_)));

        let missing = VolcengineProvider::builder(VolcengineCredential::unauthenticated())
            .with_endpoint(endpoint.clone())
            .build()
            .expect_err("caller endpoint needs an explicit replay domain");
        assert!(matches!(
            missing,
            VolcengineConfigError::CustomEndpointRequiresReplayDomain
        ));

        let official_audience =
            VolcengineProvider::builder(VolcengineCredential::unauthenticated())
                .with_endpoint(endpoint.clone())
                .with_replay_domain(ReplayDomain::official(
                    ReplayDomainId::new("forged-official").expect("domain"),
                ))
                .build()
                .expect_err("caller endpoint cannot inherit official replay");
        assert!(matches!(
            official_audience,
            VolcengineConfigError::ReplayAudienceMismatch
        ));

        let provider = VolcengineProvider::builder(VolcengineCredential::unauthenticated())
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
    fn official_profile_is_verified_and_future_models_remain_open() {
        let provider = VolcengineProvider::builder(VolcengineCredential::unauthenticated())
            .build()
            .expect("provider");
        let model = provider
            .language("doubao-seed-3-future")
            .expect("future model");

        assert_eq!(provider.provider_id().as_str(), PROVIDER_ID);
        assert!(provider.profile().verified_claims().is_some());
        assert_eq!(model.descriptor().model().as_str(), "doubao-seed-3-future");
        assert_eq!(model.api(), VolcengineLanguageApi::Responses);
        assert_eq!(
            provider
                .registration()
                .api_mode(ModelFamily::Language)
                .map(ApiModeId::as_str),
            Some("responses")
        );
        assert_eq!(
            provider
                .chat_completions("custom-deployment-id")
                .expect("chat model")
                .api(),
            VolcengineLanguageApi::ChatCompletions
        );
    }
}
