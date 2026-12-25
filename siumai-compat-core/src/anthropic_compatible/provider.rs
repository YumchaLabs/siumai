use std::fmt;
use std::sync::Arc;

use siumai_core::{
    CallOptions, Error, InvalidId, LanguageModelProvider, Model, ModelId, ModelListPage,
    ModelListRequest, ModelLookupError, Provider, ProviderInstanceId, ProviderOptionError,
    ProviderRegistration, ProviderScope, RemoteModelCatalog,
};
use siumai_protocol_anthropic::messages::MessagesDecodeMode;
use siumai_transport::experimental::provider_author::ProviderTransportSourceError;
use siumai_transport::{
    AuthApplier, EndpointError, ProviderHttpTransportSettings, ProviderTransport, ReplaySafety,
    TransportConfigError,
};
use thiserror::Error;

use crate::anthropic_compatible::auth::{AnthropicCompatibleCredential, CredentialError};
use crate::anthropic_compatible::model::AnthropicCompatibleLanguageModel;
use crate::anthropic_compatible::options::{MessagesCallOptions, MessagesOptionMerger};
use crate::anthropic_compatible::profile::AnthropicCompatibleProfile;
use crate::catalog::{Models, decode, fetch_page};
use crate::configured::{TransportSource, language_registration};

/// Long-lived, synchronously configured Anthropic Messages-compatible runtime.
#[derive(Clone)]
pub struct AnthropicCompatibleProvider {
    pub(crate) runtime: Arc<ProviderRuntime>,
}

impl AnthropicCompatibleProvider {
    pub fn builder(
        profile: AnthropicCompatibleProfile,
        credential: AnthropicCompatibleCredential,
    ) -> AnthropicCompatibleProviderBuilder {
        AnthropicCompatibleProviderBuilder::new(profile, TransportSource::Credential(credential))
    }

    /// Configure an already implemented authentication source or request signer.
    pub fn builder_with_auth(
        profile: AnthropicCompatibleProfile,
        auth: Arc<dyn AuthApplier>,
    ) -> AnthropicCompatibleProviderBuilder {
        AnthropicCompatibleProviderBuilder::new(profile, TransportSource::Applied(auth))
    }

    /// Build a provider-author integration around an already configured transport.
    ///
    /// The transport must use the exact endpoint owned by `profile`. Its
    /// authentication, settings, retry policy, and admission state remain
    /// immutable and are shared by every model created from the provider.
    #[doc(hidden)]
    pub fn builder_with_transport(
        profile: AnthropicCompatibleProfile,
        transport: ProviderTransport,
    ) -> AnthropicCompatibleProviderBuilder {
        AnthropicCompatibleProviderBuilder::new(profile, TransportSource::Prebuilt(transport))
    }

    pub fn language(
        &self,
        model: impl Into<String>,
    ) -> Result<AnthropicCompatibleLanguageModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        self.create_language_model(model)
    }

    pub fn language_model(
        &self,
        model: ModelId,
    ) -> Result<AnthropicCompatibleLanguageModel, ModelLookupError> {
        self.create_language_model(model)
    }

    pub fn registration(&self) -> ProviderRegistration {
        let provider = self.clone();
        language_registration(self.runtime.scope.clone(), move |model| {
            provider.create_language_model(model)
        })
    }

    pub fn profile(&self) -> &AnthropicCompatibleProfile {
        &self.runtime.profile
    }

    fn create_language_model(
        &self,
        model: ModelId,
    ) -> Result<AnthropicCompatibleLanguageModel, ModelLookupError> {
        Ok(AnthropicCompatibleLanguageModel::new(
            self.runtime.clone(),
            model,
        ))
    }
}

impl Provider for AnthropicCompatibleProvider {
    fn provider_id(&self) -> &siumai_core::ProviderId {
        self.runtime.scope.provider_id()
    }
}

/// Fetch `GET models` with the configured API version and opaque `after_id` pagination.
#[async_trait::async_trait]
impl RemoteModelCatalog for AnthropicCompatibleProvider {
    async fn list_models_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<ModelListPage, Error> {
        request.validate()?;
        let mut target = String::from("models");
        if request.limit.is_some() || request.cursor.is_some() {
            // Use the endpoint's URL encoder for opaque values. The transport
            // merges the original base query when it joins the relative target.
            let mut url = self.profile().endpoint().expose_base_url().clone();
            let mut query = url.query_pairs_mut();
            query.clear();
            if let Some(limit) = request.limit {
                query.append_pair("limit", &limit.to_string());
            }
            if let Some(cursor) = &request.cursor {
                query.append_pair("after_id", cursor);
            }
            target.push('?');
            target.push_str(query.finish().query().unwrap_or_default());
        }
        fetch_page(
            self.provider_id(),
            &self.runtime.transport,
            &target,
            super::projection::version_headers(self.profile().api_version())?,
            options,
            |response, message| {
                super::model::provider_status_error(
                    crate::http::CapturedResponse::from_response(response),
                    message,
                )
            },
            decode_page,
        )
        .await
    }
}

fn decode_page(body: &[u8]) -> Result<ModelListPage, Error> {
    #[derive(serde::Deserialize)]
    struct Envelope {
        data: Models,
        #[serde(default)]
        has_more: bool,
        last_id: Option<String>,
    }
    if body.trim_ascii_start().first() != Some(&b'{') {
        return Err(Error::protocol_violation(
            "expected an Anthropic model list envelope",
        ));
    }
    let envelope: Envelope = decode(body)?;
    let page = envelope.data.into_page(None, false)?;
    if !envelope.has_more {
        return Ok(page);
    }
    let cursor = envelope.last_id.ok_or_else(|| {
        Error::protocol_violation("Anthropic model catalog omitted the continuation cursor")
    })?;
    ModelListRequest::new()
        .with_cursor(&cursor)
        .validate()
        .map_err(|_| {
            Error::protocol_violation(
                "Anthropic model catalog returned an invalid continuation cursor",
            )
        })?;
    Ok(page.with_next_cursor(cursor))
}

impl LanguageModelProvider for AnthropicCompatibleProvider {
    type Model = AnthropicCompatibleLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.create_language_model(model)
    }
}

impl fmt::Debug for AnthropicCompatibleProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AnthropicCompatibleProvider")
            .field("scope", &self.runtime.scope)
            .field("profile", &self.runtime.profile)
            .field("runtime", &"shared")
            .finish()
    }
}

/// Builder for one network-free configured runtime.
pub struct AnthropicCompatibleProviderBuilder {
    profile: AnthropicCompatibleProfile,
    transport_source: TransportSource<AnthropicCompatibleCredential>,
    instance_id: Option<ProviderInstanceId>,
    defaults: MessagesCallOptions,
    replay_safety: ReplaySafety,
    http_transport_settings: Option<ProviderHttpTransportSettings>,
}

impl AnthropicCompatibleProviderBuilder {
    fn new(
        profile: AnthropicCompatibleProfile,
        transport_source: TransportSource<AnthropicCompatibleCredential>,
    ) -> Self {
        let http_transport_settings = transport_source.default_settings();
        Self {
            profile,
            transport_source,
            instance_id: None,
            defaults: MessagesCallOptions::default(),
            replay_safety: ReplaySafety::Never,
            http_transport_settings,
        }
    }

    pub fn with_default_options(mut self, options: MessagesCallOptions) -> Self {
        self.defaults = options;
        self
    }

    /// Select strict or lenient Messages response and SSE decoding.
    pub fn with_decode_mode(mut self, mode: MessagesDecodeMode) -> Self {
        self.profile = self.profile.with_decode_mode(mode);
        self
    }

    /// Reuse the owning branded provider's configured-instance capability.
    #[doc(hidden)]
    pub fn with_provider_instance(mut self, instance_id: ProviderInstanceId) -> Self {
        self.instance_id = Some(instance_id);
        self
    }

    /// Override the conservative default only when the profile proves replay safety.
    pub fn with_replay_safety(mut self, replay_safety: ReplaySafety) -> Self {
        self.replay_safety = replay_safety;
        self
    }

    /// Apply the complete provider stateless-HTTP infrastructure settings.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = Some(settings);
        self
    }

    /// Validate static configuration and build one shared runtime without network I/O.
    pub fn build(self) -> Result<AnthropicCompatibleProvider, AnthropicCompatibleConfigError> {
        self.profile
            .scope()
            .replay_domain()
            .ok_or(AnthropicCompatibleConfigError::MissingReplayDomain)?;
        let option_merger = MessagesOptionMerger::new(self.defaults)?;
        let transport = self.transport_source.resolve(
            self.profile.endpoint(),
            self.http_transport_settings,
            AnthropicCompatibleConfigError::MissingTransportSettings,
            |credential| {
                credential.validate()?;
                Ok(credential.into_auth())
            },
            transport_source_error,
        )?;
        let scope = self.profile.scope_arc();
        let instance_id = self.instance_id.unwrap_or_default();
        Ok(AnthropicCompatibleProvider {
            runtime: Arc::new(ProviderRuntime {
                profile: self.profile,
                scope,
                instance_id,
                transport,
                option_merger,
                replay_safety: self.replay_safety,
            }),
        })
    }
}

fn transport_source_error(source: ProviderTransportSourceError) -> AnthropicCompatibleConfigError {
    match source {
        ProviderTransportSourceError::SettingsConflict => {
            AnthropicCompatibleConfigError::PrebuiltTransportSettingsConflict
        }
        ProviderTransportSourceError::EndpointMismatch => {
            AnthropicCompatibleConfigError::PrebuiltTransportEndpointMismatch
        }
        ProviderTransportSourceError::Transport(error) => {
            AnthropicCompatibleConfigError::Transport(error)
        }
    }
}

pub(crate) struct ProviderRuntime {
    pub(crate) profile: AnthropicCompatibleProfile,
    pub(crate) scope: Arc<ProviderScope>,
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) transport: ProviderTransport,
    option_merger: MessagesOptionMerger,
    pub(crate) replay_safety: ReplaySafety,
}

impl ProviderRuntime {
    pub(crate) fn merge_options_for<M: Model + ?Sized>(
        &self,
        model: &M,
        options: &CallOptions,
    ) -> Result<MessagesCallOptions, ProviderOptionError> {
        let selection = options.provider_options_for(model)?;
        self.option_merger
            .merge_selected(&selection, options.tools_disabled())
    }
}

impl fmt::Debug for ProviderRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderRuntime")
            .field("scope", &self.scope)
            .field("profile_id", self.profile.provider_profile().id())
            .field("transport", &"shared")
            .field("replay_safety", &self.replay_safety)
            .finish()
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AnthropicCompatibleConfigError {
    #[error("invalid compatible identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid compatible endpoint: {0}")]
    Endpoint(EndpointError),
    #[error("invalid Messages request target: {0}")]
    RequestTarget(#[source] siumai_transport::RequestBuildError),
    #[error("invalid provider transport settings: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("configured transport settings are missing")]
    MissingTransportSettings,
    #[error("a prebuilt transport cannot be combined with another settings snapshot")]
    PrebuiltTransportSettingsConflict,
    #[error("prebuilt transport endpoint does not match the compatible profile")]
    PrebuiltTransportEndpointMismatch,
    #[error("invalid static credential: {0}")]
    Credential(#[from] CredentialError),
    #[error("invalid default Messages options: {0}")]
    DefaultOptions(#[from] ProviderOptionError),
    #[error("verified profile requires evidence-backed support claims")]
    ExpectedVerifiedProfile,
    #[error("verified profile requires exactly one Anthropic Messages language claim")]
    MissingMessagesClaim,
    #[error("verified profile contains more than one Anthropic Messages language claim")]
    DuplicateMessagesClaim,
    #[error("verified profile endpoint must use an exact official-origin policy")]
    VerifiedEndpointMustBeOfficial,
    #[error("compatible profile requires an explicit non-secret replay domain")]
    MissingReplayDomain,
    #[error("replay audience does not match compatible profile ownership")]
    ReplayAudienceMismatch,
    #[error("support scope is not the Anthropic Messages language mode")]
    IncompatibleSupportScope,
    #[error("provider profile identity does not match its Messages support scope")]
    ProfileProviderMismatch,
    #[error("API version must be a bounded ASCII identifier")]
    InvalidApiVersion,
    #[error("beta feature must be a bounded ASCII identifier")]
    InvalidBetaFeature,
    #[error("too many beta features; maximum is {maximum}")]
    TooManyBetaFeatures { maximum: usize },
    #[error("combined beta header exceeds {maximum} bytes")]
    BetaHeaderTooLarge { maximum: usize },
}
