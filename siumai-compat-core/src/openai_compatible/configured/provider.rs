use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde_json::{Map, Value};
use siumai_core::{
    CallOptions, EmbeddingModel, EmbeddingModelProvider, Error, ImageModel, ImageModelProvider,
    InvalidId, LanguageModelProvider, Model, ModelId, ModelListPage, ModelListRequest,
    ModelLookupError, ProfileError, Provider, ProviderInstanceId, ProviderOptionError,
    ProviderOptionSelection, ProviderOptions, ProviderRegistration, ProviderScope,
    RemoteModelCatalog, ReplayDomain,
};
use siumai_protocol_openai::chat_completions::{
    CHAT_COMPLETIONS_TARGET, ChatCompletionsDialect,
    is_protected_option_field as is_chat_protected_field,
};
use siumai_protocol_openai::responses::{
    ResponsesWireDialect, is_protected_option_field as is_responses_protected_field,
};
use siumai_transport::experimental::provider_author::ProviderTransportSourceError;
use siumai_transport::{
    AuthApplier, EndpointConfig, EndpointError, ProviderHttpTransportSettings, ProviderTransport,
    ReplaySafety, RequestBuildError, RequestHeaders, RequestTarget, TransportConfigError,
};
use thiserror::Error;

use crate::catalog::{Models, decode, fetch_page};
use crate::configured::{TransportSource, language_registration};
use crate::openai_compatible::instance_profile;

use super::credentials::{CredentialSourceError, OpenAiCompatibleCredential};
use super::media::{
    OpenAiCompatibleEmbeddingModel, OpenAiCompatibleImageModel, embedding_scope, image_scope,
};
use super::mode::OpenAiCompatibleApiMode;
use super::model::OpenAiCompatibleLanguageModel;
use super::profile::OpenAiCompatibleProfile;

/// A synchronously configured OpenAI-compatible provider.
#[derive(Clone)]
pub struct OpenAiCompatibleProvider {
    pub(crate) runtime: Arc<ProviderRuntime>,
}

impl OpenAiCompatibleProvider {
    /// Configure a generic Chat Completions endpoint with an instance-specific replay domain.
    ///
    /// `name` is a non-secret provider identifier. Loopback hosts receive a loopback-only
    /// grant, and other hosts must use public HTTPS. Authentication is optional and defaults
    /// to disabled. Use an explicit [`OpenAiCompatibleProfile`] for durable cross-instance
    /// replay, other endpoint policies, or the Responses API.
    pub fn custom(
        name: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<OpenAiCompatibleProviderBuilder, OpenAiCompatibleConfigError> {
        let endpoint = EndpointConfig::public_or_loopback(base_url.into())?;
        let profile = instance_profile(
            &name.into(),
            endpoint,
            OpenAiCompatibleApiMode::ChatCompletions,
        )?;
        Ok(Self::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        ))
    }

    /// Configure a generic Chat Completions endpoint with an explicit [`EndpointConfig`].
    ///
    /// Use this when connecting to LAN, Docker, Tailscale, or internal HTTPS gateways where
    /// [`Self::custom`]'s `public_or_loopback` policy is too narrow. Authentication defaults to
    /// disabled.
    pub fn custom_endpoint(
        name: impl Into<String>,
        endpoint: EndpointConfig,
    ) -> Result<OpenAiCompatibleProviderBuilder, OpenAiCompatibleConfigError> {
        let profile = instance_profile(
            &name.into(),
            endpoint,
            OpenAiCompatibleApiMode::ChatCompletions,
        )?;
        Ok(Self::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        ))
    }

    pub fn builder(
        profile: OpenAiCompatibleProfile,
        credential: OpenAiCompatibleCredential,
    ) -> OpenAiCompatibleProviderBuilder {
        OpenAiCompatibleProviderBuilder::new(profile, TransportSource::Credential(credential))
    }

    /// Build a branded compatible provider around an already configured auth applier.
    #[doc(hidden)]
    pub fn builder_with_auth(
        profile: OpenAiCompatibleProfile,
        auth: Arc<dyn AuthApplier>,
    ) -> OpenAiCompatibleProviderBuilder {
        OpenAiCompatibleProviderBuilder::new(profile, TransportSource::Applied(auth))
    }

    /// Build a provider-author integration around an already configured transport.
    ///
    /// The transport must use the exact endpoint owned by `profile`. Its
    /// authentication, settings, retry policy, and admission state remain
    /// immutable and are shared by every model created from the provider.
    #[doc(hidden)]
    pub fn builder_with_transport(
        profile: OpenAiCompatibleProfile,
        transport: ProviderTransport,
    ) -> OpenAiCompatibleProviderBuilder {
        OpenAiCompatibleProviderBuilder::new(profile, TransportSource::Prebuilt(transport))
    }

    /// Create a lightweight model in the profile's recommended mode.
    pub fn language(
        &self,
        model: impl Into<String>,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        self.language_for(self.recommended_mode(), model)
    }

    /// Create a lightweight Responses model handle.
    pub fn responses(
        &self,
        model: impl Into<String>,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        self.language_for(OpenAiCompatibleApiMode::Responses, model)
    }

    /// Create a lightweight Chat Completions model handle.
    pub fn chat_completions(
        &self,
        model: impl Into<String>,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        self.language_for(OpenAiCompatibleApiMode::ChatCompletions, model)
    }

    pub fn language_for(
        &self,
        mode: OpenAiCompatibleApiMode,
        model: impl Into<String>,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        let model = parse_model_id(model)?;
        self.create_language_model(mode, model)
    }

    /// Construct the recommended language family handle.
    pub fn language_model(
        &self,
        model: ModelId,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        self.create_language_model(self.recommended_mode(), model)
    }

    /// Create a lightweight OpenAI-compatible text-embedding handle.
    pub fn embedding(
        &self,
        model: impl Into<String>,
    ) -> Result<OpenAiCompatibleEmbeddingModel, ModelLookupError> {
        self.embedding_model(parse_model_id(model)?)
    }

    /// Construct a text-embedding handle using a validated [`ModelId`].
    pub fn embedding_model(
        &self,
        model: ModelId,
    ) -> Result<OpenAiCompatibleEmbeddingModel, ModelLookupError> {
        Ok(OpenAiCompatibleEmbeddingModel::new(
            self.runtime.clone(),
            model,
        ))
    }

    /// Create a lightweight OpenAI-compatible image-generation handle.
    pub fn image(
        &self,
        model: impl Into<String>,
    ) -> Result<OpenAiCompatibleImageModel, ModelLookupError> {
        self.image_model(parse_model_id(model)?)
    }

    /// Construct an image-generation handle using a validated [`ModelId`].
    pub fn image_model(
        &self,
        model: ModelId,
    ) -> Result<OpenAiCompatibleImageModel, ModelLookupError> {
        Ok(OpenAiCompatibleImageModel::new(self.runtime.clone(), model))
    }

    pub fn registration(&self) -> ProviderRegistration {
        self.registration_with_scope(
            self.recommended_mode(),
            self.runtime.profile.recommended_scope().clone(),
        )
    }

    /// Build a dynamic Registry registration for the OpenAI-compatible embedding family.
    pub fn embedding_registration(&self) -> ProviderRegistration {
        let provider = self.clone();
        ProviderRegistration::from_embedding(
            embedding_scope(self.runtime.profile.recommended_scope()),
            Arc::new(move |model| {
                Ok(Arc::new(provider.embedding_model(model)?) as Arc<dyn EmbeddingModel>)
            }),
        )
    }

    /// Build a dynamic Registry registration for the OpenAI-compatible image-generation family.
    pub fn image_registration(&self) -> ProviderRegistration {
        let provider = self.clone();
        ProviderRegistration::from_image(
            image_scope(self.runtime.profile.recommended_scope()),
            Arc::new(
                move |model| Ok(Arc::new(provider.image_model(model)?) as Arc<dyn ImageModel>),
            ),
        )
    }

    pub fn responses_registration(&self) -> Option<ProviderRegistration> {
        self.registration_for(OpenAiCompatibleApiMode::Responses)
    }

    pub fn chat_completions_registration(&self) -> Option<ProviderRegistration> {
        self.registration_for(OpenAiCompatibleApiMode::ChatCompletions)
    }

    pub fn registration_for(&self, mode: OpenAiCompatibleApiMode) -> Option<ProviderRegistration> {
        let scope = self.runtime.scope_arc(mode)?;
        Some(self.registration_with_scope(mode, scope))
    }

    fn registration_with_scope(
        &self,
        mode: OpenAiCompatibleApiMode,
        scope: Arc<ProviderScope>,
    ) -> ProviderRegistration {
        let provider = self.clone();
        language_registration(scope, move |model| {
            provider.create_language_model(mode, model)
        })
    }

    pub fn profile(&self) -> &OpenAiCompatibleProfile {
        &self.runtime.profile
    }

    pub fn recommended_mode(&self) -> OpenAiCompatibleApiMode {
        self.runtime.profile.recommended_mode()
    }

    #[doc(hidden)]
    pub fn transport(&self) -> &ProviderTransport {
        &self.runtime.transport
    }

    #[doc(hidden)]
    pub fn instance_id(&self) -> &ProviderInstanceId {
        &self.runtime.instance_id
    }

    #[doc(hidden)]
    pub fn create_language_model(
        &self,
        mode: OpenAiCompatibleApiMode,
        model: ModelId,
    ) -> Result<OpenAiCompatibleLanguageModel, ModelLookupError> {
        let mode_profile = self
            .runtime
            .profile
            .language_mode(mode)
            .ok_or_else(|| unavailable_mode(self.runtime.provider_id(), mode))?;
        Ok(OpenAiCompatibleLanguageModel::new(
            self.runtime.clone(),
            mode_profile,
            model,
        ))
    }
}

impl Provider for OpenAiCompatibleProvider {
    fn provider_id(&self) -> &siumai_core::ProviderId {
        self.runtime.provider_id()
    }
}

/// Fetch `GET models` relative to the configured base. Limits are local and
/// truncation never invents a cursor. Leave the page size unset for collection.
#[async_trait::async_trait]
impl RemoteModelCatalog for OpenAiCompatibleProvider {
    async fn list_models_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<ModelListPage, Error> {
        request.validate()?;
        if request.cursor.is_some() {
            return Err(Error::unsupported(
                "OpenAI-compatible model listing does not support cursor pagination",
            ));
        }
        fetch_page(
            self.provider_id(),
            self.transport(),
            "models",
            RequestHeaders::new(),
            options,
            crate::http::openai::response_error,
            |body| {
                #[derive(serde::Deserialize)]
                struct Envelope {
                    data: Models,
                    #[serde(default)]
                    has_more: bool,
                }
                // Avoid buffering an untagged enum before applying the model count bound.
                let (models, server_has_more) = match body.trim_ascii_start().first() {
                    Some(b'[') => (decode::<Models>(body)?, false),
                    Some(b'{') => {
                        let envelope = decode::<Envelope>(body)?;
                        (envelope.data, envelope.has_more)
                    }
                    _ => {
                        return Err(Error::protocol_violation(
                            "expected a model array or envelope",
                        ));
                    }
                };
                models.into_page(request.limit, server_has_more)
            },
        )
        .await
    }
}

impl LanguageModelProvider for OpenAiCompatibleProvider {
    type Model = OpenAiCompatibleLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.create_language_model(self.recommended_mode(), model)
    }
}

impl EmbeddingModelProvider for OpenAiCompatibleProvider {
    type Model = OpenAiCompatibleEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        OpenAiCompatibleProvider::embedding_model(self, model)
    }
}

impl ImageModelProvider for OpenAiCompatibleProvider {
    type Model = OpenAiCompatibleImageModel;

    fn image_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        OpenAiCompatibleProvider::image_model(self, model)
    }
}

impl fmt::Debug for OpenAiCompatibleProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiCompatibleProvider")
            .field("provider_id", self.provider_id())
            .field("recommended_mode", &self.recommended_mode())
            .field("profile", &self.runtime.profile)
            .finish()
    }
}

pub struct OpenAiCompatibleProviderBuilder {
    profile: OpenAiCompatibleProfile,
    pending_endpoint: Option<EndpointConfig>,
    pending_replay_domain: Option<ReplayDomain>,
    transport_source: TransportSource<OpenAiCompatibleCredential>,
    auth_conflicts_with_transport: bool,
    instance_id: Option<ProviderInstanceId>,
    http_transport_settings: Option<ProviderHttpTransportSettings>,
    chat_target: &'static str,
    chat_defaults: BTreeMap<String, Value>,
    responses_defaults: BTreeMap<String, Value>,
}

impl OpenAiCompatibleProviderBuilder {
    fn new(
        profile: OpenAiCompatibleProfile,
        transport_source: TransportSource<OpenAiCompatibleCredential>,
    ) -> Self {
        let http_transport_settings = transport_source.default_settings();
        Self {
            profile,
            pending_endpoint: None,
            pending_replay_domain: None,
            transport_source,
            auth_conflicts_with_transport: false,
            instance_id: None,
            http_transport_settings,
            chat_target: CHAT_COMPLETIONS_TARGET,
            chat_defaults: BTreeMap::new(),
            responses_defaults: BTreeMap::new(),
        }
    }

    /// Replace the configured endpoint (for example LAN, Docker, Tailscale, or internal HTTPS).
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.pending_endpoint = Some(endpoint);
        self
    }

    /// Bind provider-native history to an explicit non-secret replay domain.
    pub fn with_replay_domain(mut self, replay_domain: ReplayDomain) -> Self {
        self.pending_replay_domain = Some(replay_domain);
        self
    }

    /// Control whether `CallOptions::with_tools_disabled(true)` is guaranteed to suppress tools.
    pub fn with_tool_suppression(mut self, supported: bool) -> Self {
        self.profile = self.profile.with_tool_suppression(supported);
        self
    }

    /// Select static bearer authentication.
    pub fn with_api_key(self, api_key: impl Into<String>) -> Self {
        self.with_optional_api_key(Some(api_key.into()))
    }

    /// Select static bearer authentication when a key is supplied, or disable authentication.
    /// A prebuilt transport owns its authentication and makes this setting a build error.
    pub fn with_optional_api_key(mut self, api_key: Option<String>) -> Self {
        if matches!(self.transport_source, TransportSource::Prebuilt(_)) {
            self.auth_conflicts_with_transport = true;
            return self;
        }
        let credential = api_key.map_or_else(
            OpenAiCompatibleCredential::unauthenticated,
            OpenAiCompatibleCredential::api_key,
        );
        self.transport_source = TransportSource::Credential(credential);
        self.http_transport_settings
            .get_or_insert_with(ProviderHttpTransportSettings::default);
        self
    }

    /// Override the dialect for an enabled Chat Completions mode.
    pub fn with_chat_dialect(mut self, dialect: ChatCompletionsDialect) -> Self {
        self.profile = self.profile.with_chat_dialect(dialect);
        self
    }

    /// Override the wire dialect for an enabled Responses mode.
    pub fn with_responses_wire_dialect(mut self, wire_dialect: ResponsesWireDialect) -> Self {
        self.profile = self.profile.with_responses_wire_dialect(wire_dialect);
        self
    }

    /// Disable authentication for this configured endpoint.
    pub fn without_auth(self) -> Self {
        self.with_optional_api_key(None)
    }

    #[doc(hidden)]
    pub fn with_chat_target(mut self, target: &'static str) -> Self {
        self.chat_target = target;
        self
    }

    /// Reuse the owning branded provider's configured-instance capability.
    #[doc(hidden)]
    pub fn with_provider_instance(mut self, instance_id: ProviderInstanceId) -> Self {
        self.instance_id = Some(instance_id);
        self
    }

    /// Apply the complete provider stateless-HTTP infrastructure settings.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = Some(settings);
        self
    }

    pub fn with_default_option(
        mut self,
        mode: OpenAiCompatibleApiMode,
        name: impl Into<String>,
        value: Value,
    ) -> Self {
        match mode {
            OpenAiCompatibleApiMode::Responses => {
                self.responses_defaults.insert(name.into(), value);
            }
            OpenAiCompatibleApiMode::ChatCompletions => {
                self.chat_defaults.insert(name.into(), value);
            }
        }
        self
    }

    /// Validate static settings and construct one shared provider runtime.
    pub fn build(mut self) -> Result<OpenAiCompatibleProvider, OpenAiCompatibleConfigError> {
        if self.auth_conflicts_with_transport {
            return Err(OpenAiCompatibleConfigError::PrebuiltTransportAuthConflict);
        }
        if let Some(endpoint) = self.pending_endpoint.take() {
            self.profile = self.profile.with_endpoint(endpoint)?;
        }
        if let Some(replay_domain) = self.pending_replay_domain.take() {
            self.profile = self.profile.with_replay_domain(replay_domain)?;
        }
        let chat_target = RequestTarget::new(self.chat_target)?;
        self.profile
            .recommended_scope()
            .replay_domain()
            .ok_or(OpenAiCompatibleConfigError::MissingReplayDomain)?;
        validate_default_options(
            &self.profile,
            OpenAiCompatibleApiMode::ChatCompletions,
            &self.chat_defaults,
        )?;
        validate_default_options(
            &self.profile,
            OpenAiCompatibleApiMode::Responses,
            &self.responses_defaults,
        )?;

        let transport = self.transport_source.resolve(
            self.profile.endpoint(),
            self.http_transport_settings,
            OpenAiCompatibleConfigError::MissingTransportSettings,
            |credential| {
                credential.validate_static()?;
                Ok(credential.into_auth())
            },
            transport_source_error,
        )?;
        let instance_id = self.instance_id.unwrap_or_default();
        Ok(OpenAiCompatibleProvider {
            runtime: Arc::new(ProviderRuntime {
                instance_id,
                profile: self.profile,
                transport,
                chat_target,
                chat_options: CompatibleOptionMerger::new(
                    OpenAiCompatibleApiMode::ChatCompletions,
                    self.chat_defaults,
                ),
                responses_options: CompatibleOptionMerger::new(
                    OpenAiCompatibleApiMode::Responses,
                    self.responses_defaults,
                ),
                replay_safety: ReplaySafety::Never,
            }),
        })
    }
}

fn transport_source_error(source: ProviderTransportSourceError) -> OpenAiCompatibleConfigError {
    match source {
        ProviderTransportSourceError::SettingsConflict => {
            OpenAiCompatibleConfigError::PrebuiltTransportSettingsConflict
        }
        ProviderTransportSourceError::EndpointMismatch => {
            OpenAiCompatibleConfigError::PrebuiltTransportEndpointMismatch
        }
        ProviderTransportSourceError::Transport(error) => {
            OpenAiCompatibleConfigError::Transport(error)
        }
    }
}

pub(crate) struct ProviderRuntime {
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) profile: OpenAiCompatibleProfile,
    pub(crate) transport: ProviderTransport,
    pub(super) chat_target: RequestTarget,
    chat_options: CompatibleOptionMerger,
    responses_options: CompatibleOptionMerger,
    pub(crate) replay_safety: ReplaySafety,
}

impl ProviderRuntime {
    pub(crate) fn provider_id(&self) -> &siumai_core::ProviderId {
        self.profile.provider_profile().provider_id()
    }

    pub(crate) fn scope(&self, mode: OpenAiCompatibleApiMode) -> Option<&ProviderScope> {
        self.profile.scope(mode)
    }

    pub(crate) fn scope_arc(&self, mode: OpenAiCompatibleApiMode) -> Option<Arc<ProviderScope>> {
        self.profile.scope_arc(mode)
    }

    pub(crate) fn options_for<M: Model + ?Sized>(
        &self,
        model: &M,
        mode: OpenAiCompatibleApiMode,
        options: &siumai_core::CallOptions,
    ) -> Result<CompatibleCallOptions, ProviderOptionError> {
        self.scope(mode)
            .ok_or_else(|| ProviderOptionError::Rejected {
                path: "api_mode".to_string(),
                reason: "the configured profile does not expose this language mode".to_string(),
            })?;
        let selection = options.provider_options_for(model)?;
        let merger = match mode {
            OpenAiCompatibleApiMode::Responses => &self.responses_options,
            OpenAiCompatibleApiMode::ChatCompletions => &self.chat_options,
        };
        merger.merge_selected(&selection, options.tools_disabled())
    }
}

impl fmt::Debug for ProviderRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderRuntime")
            .field("profile_id", self.profile.provider_profile().id())
            .field("recommended_mode", &self.profile.recommended_mode())
            .field(
                "chat_scope",
                &self.profile.scope(OpenAiCompatibleApiMode::ChatCompletions),
            )
            .field(
                "responses_scope",
                &self.profile.scope(OpenAiCompatibleApiMode::Responses),
            )
            .field("transport", &"shared")
            .field(
                "chat_default_option_fields",
                &self.chat_options.defaults.keys().collect::<Vec<_>>(),
            )
            .field(
                "responses_default_option_fields",
                &self.responses_options.defaults.keys().collect::<Vec<_>>(),
            )
            .finish()
    }
}

struct CompatibleOptionMerger {
    mode: OpenAiCompatibleApiMode,
    defaults: BTreeMap<String, Value>,
}

pub(crate) struct CompatibleCallOptions {
    pub(crate) typed: BTreeMap<String, Value>,
    pub(crate) raw: Option<Map<String, Value>>,
}

impl CompatibleOptionMerger {
    fn new(mode: OpenAiCompatibleApiMode, defaults: BTreeMap<String, Value>) -> Self {
        Self { mode, defaults }
    }

    fn merge_selected(
        &self,
        selection: &ProviderOptionSelection<'_>,
        tools_disabled: bool,
    ) -> Result<CompatibleCallOptions, ProviderOptionError> {
        let mut typed = self.defaults.clone();
        for options in selection.typed() {
            self.validate_options(options, tools_disabled)?;
            overlay_options(&mut typed, options);
        }
        let mut raw = selection
            .raw_override()
            .map(|options| options.value().clone());
        if tools_disabled {
            typed.retain(|field, _| !is_tool_option(field));
            if let Some(raw) = &mut raw {
                raw.retain(|field, _| !is_tool_option(field));
            }
            raw = raw.filter(|raw| !raw.is_empty());
        }
        Ok(CompatibleCallOptions { typed, raw })
    }

    fn validate_options(
        &self,
        options: &ProviderOptions,
        tools_disabled: bool,
    ) -> Result<(), ProviderOptionError> {
        validate_option_fields(
            self.mode,
            options
                .value()
                .keys()
                .map(String::as_str)
                .filter(|field| !tools_disabled || !is_tool_option(field)),
        )
        .map_err(|path| ProviderOptionError::Rejected {
            path,
            reason: format!(
                "field is owned by the canonical {} request",
                self.mode.as_str()
            ),
        })
    }
}

pub(super) fn is_tool_option(field: &str) -> bool {
    let name: String = field
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|character| character.to_ascii_lowercase())
        .collect();
    matches!(
        name.as_str(),
        "tools"
            | "toolchoice"
            | "paralleltoolcalls"
            | "toolconfig"
            | "maxtoolcalls"
            | "nativetools"
            | "functiontools"
            | "functiontooloptions"
            | "stricttools"
            | "functions"
            | "functioncall"
            | "websearch"
            | "websearchoptions"
            | "plugins"
            | "enablesearch"
            | "searchoptions"
            | "searchparameters"
            | "browsersearch"
            | "codeexecution"
            | "remotemcptools"
            | "mcpservers"
    )
}

fn overlay_options(merged: &mut BTreeMap<String, Value>, options: &ProviderOptions) {
    merged.extend(
        options
            .value()
            .iter()
            .map(|(name, value)| (name.clone(), value.clone())),
    );
}

fn validate_default_options(
    profile: &OpenAiCompatibleProfile,
    mode: OpenAiCompatibleApiMode,
    options: &BTreeMap<String, Value>,
) -> Result<(), OpenAiCompatibleConfigError> {
    if !options.is_empty() && !profile.supports_mode(mode) {
        return Err(OpenAiCompatibleConfigError::DefaultsForUnavailableMode(
            mode,
        ));
    }
    validate_option_fields(mode, options.keys().map(String::as_str))
        .map_err(OpenAiCompatibleConfigError::InvalidDefaultOption)
}

fn parse_model_id(model: impl Into<String>) -> Result<ModelId, ModelLookupError> {
    ModelId::new(model.into()).map_err(ModelLookupError::from)
}

fn unavailable_mode(
    provider: &siumai_core::ProviderId,
    mode: OpenAiCompatibleApiMode,
) -> ModelLookupError {
    ModelLookupError::Construction {
        source: siumai_core::Error::new(
            siumai_core::ErrorKind::Unsupported,
            match mode {
                OpenAiCompatibleApiMode::Responses => {
                    "configured provider does not expose the Responses API mode"
                }
                OpenAiCompatibleApiMode::ChatCompletions => {
                    "configured provider does not expose Chat Completions"
                }
            },
        )
        .with_context(siumai_core::ErrorContext {
            provider: Some(provider.clone()),
            ..siumai_core::ErrorContext::default()
        }),
    }
}

fn validate_option_fields<'a>(
    mode: OpenAiCompatibleApiMode,
    field_names: impl IntoIterator<Item = &'a str>,
) -> Result<(), String> {
    field_names
        .into_iter()
        .find(|name| match mode {
            OpenAiCompatibleApiMode::Responses => is_responses_protected_field(name),
            OpenAiCompatibleApiMode::ChatCompletions => is_chat_protected_field(name),
        })
        .map_or(Ok(()), |name| Err(name.to_string()))
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum OpenAiCompatibleConfigError {
    #[error("invalid provider identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid provider profile: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid provider endpoint: {0}")]
    Endpoint(EndpointError),
    #[error("could not generate an instance replay identity")]
    ReplayIdentityUnavailable(#[source] rand::rngs::SysError),
    #[error("invalid compatible request target: {0}")]
    RequestTarget(#[from] RequestBuildError),
    #[error("invalid provider transport settings: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("configured transport settings are missing")]
    MissingTransportSettings,
    #[error("a prebuilt transport cannot be combined with another settings snapshot")]
    PrebuiltTransportSettingsConflict,
    #[error("a prebuilt transport already owns authentication")]
    PrebuiltTransportAuthConflict,
    #[error("prebuilt transport endpoint does not match the compatible profile")]
    PrebuiltTransportEndpointMismatch,
    #[error("invalid static credential: {0}")]
    Credential(#[from] CredentialSourceError),
    #[error("verified profile requires evidence-backed support claims")]
    ExpectedVerifiedProfile,
    #[error("OpenAI-compatible profile requires at least one language mode claim")]
    MissingLanguageModeClaim,
    #[error("OpenAI-compatible profile contains a duplicate language mode claim")]
    DuplicateLanguageModeClaim,
    #[error("profile claims do not match the configured Chat/Responses mode slots")]
    LanguageModeClaimMismatch,
    #[error(
        "Chat and Responses claims sharing one endpoint must use the same provider and platform"
    )]
    SharedEndpointScopeMismatch,
    #[error("verified profile endpoint must use an exact official-origin policy")]
    VerifiedEndpointMustBeOfficial,
    #[error("compatible profile requires an explicit non-secret replay domain")]
    MissingReplayDomain,
    #[error("replay audience does not match compatible profile ownership")]
    ReplayAudienceMismatch,
    #[error("support scope is not an OpenAI-family Chat or Responses language mode")]
    IncompatibleSupportScope,
    #[error("default options were configured for unavailable mode {0:?}")]
    DefaultsForUnavailableMode(OpenAiCompatibleApiMode),
    #[error("default option `{0}` attempts to override a canonical request field")]
    InvalidDefaultOption(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use wiremock::matchers::{body_json, body_string_contains, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use futures_util::StreamExt;
    use http::header::{HeaderName, HeaderValue};
    use jiff::civil::Date;
    use serde_json::json;
    use siumai_core::{
        ApiModeId, ApiStability, CallOptions, ContentPart, Error, ErrorKind, LanguageModel,
        LanguageRequest, Message, MessageRole, Model, ModelCatalog, ModelFamily, ModelId,
        ModelLifecycle, ModelOperation, ModelProfile, OfficialSource, PlatformId, ProfileId,
        ProtocolContractId, ProtocolId, ProviderId, ProviderOptions, ProviderProfile, ReplayDomain,
        ReplayDomainId, SupportScope, TypedProviderOptions, VerificationDate, VerificationEvidence,
        VerifiedFidelity, VerifiedSupportClaim,
    };
    use siumai_protocol_openai::chat_completions::{
        API_MODE_ID as CHAT_API_MODE_ID, ChatCompletionsDialect, PROTOCOL_ID as CHAT_PROTOCOL_ID,
    };
    use siumai_protocol_openai::responses::{
        API_MODE_ID as RESPONSES_API_MODE_ID, OPENAI_RESPONSES_PROTOCOL, ResponsesWireDialect,
    };
    use siumai_transport::{EndpointConfig, OfficialOrigin, RequestHeaders, TransportLimits};

    use crate::openai_compatible::configured::codec_policy::{
        ChatCodecPolicy, PreparedChatCall, PreparedResponsesCall, ResponsesCodecPolicy,
    };

    #[test]
    fn custom_azure_named_relay_does_not_inherit_strict_schema_rules() {
        let provider = OpenAiCompatibleProvider::custom("azure-openai", "https://relay.example")
            .unwrap()
            .build()
            .unwrap();
        let model = provider.language("future-model").unwrap();
        assert_eq!(
            model.structured_output_schema_rules(),
            siumai_core::StructuredOutputSchemaRules::generic(),
        );
    }

    #[test]
    fn custom_constructor_selects_endpoint_policy_and_isolates_replay() {
        use siumai_transport::{EndpointPolicy, LocalNetworkGrant};

        for url in [
            "http://127.0.0.1:11434/v1",
            "http://127.0.0.2:11434/v1",
            "http://localhost:11434/v1",
            "http://[::1]:11434/v1",
        ] {
            let first = OpenAiCompatibleProvider::custom("Local-Relay", url)
                .unwrap()
                .build()
                .unwrap();
            let second = OpenAiCompatibleProvider::custom("Local-Relay", url)
                .unwrap()
                .build()
                .unwrap();
            assert_eq!(first.provider_id().as_str(), "local-relay");
            assert_eq!(
                first.profile().endpoint().policy(),
                EndpointPolicy::LocalExplicit(LocalNetworkGrant::Loopback)
            );
            let scope = |provider: &OpenAiCompatibleProvider| {
                provider
                    .profile()
                    .recommended_scope()
                    .replay_domain()
                    .unwrap()
                    .clone()
            };
            assert!(!scope(&first).audience().is_official());
            assert_eq!(scope(&first), scope(&first.clone()));
            assert_ne!(scope(&first), scope(&second));
        }
        let provider =
            OpenAiCompatibleProvider::custom("relay", "https://relay.example/v1?signature=canary")
                .unwrap()
                .with_api_key("auth-canary")
                .build()
                .unwrap();
        assert_eq!(
            provider.profile().endpoint().policy(),
            EndpointPolicy::PublicCustom
        );
        let debug = format!("{provider:?}");
        assert!(!debug.contains("signature=canary"));
        assert!(!debug.contains("auth-canary"));
        assert!(matches!(
            OpenAiCompatibleProvider::custom("relay", "http://relay.example/v1"),
            Err(OpenAiCompatibleConfigError::Endpoint(
                EndpointError::SchemeNotAllowed
            ))
        ));
    }

    #[test]
    fn custom_endpoint_rejects_spoofed_loopback_and_userinfo() {
        for (url, expected) in [
            (
                "http://localhost.evil.test/v1",
                EndpointError::SchemeNotAllowed,
            ),
            (
                "http://user:pass@127.0.0.1:11434/v1",
                EndpointError::UserInfoNotAllowed,
            ),
        ] {
            assert!(matches!(OpenAiCompatibleProvider::custom("relay", url),
                Err(OpenAiCompatibleConfigError::Endpoint(error)) if error == expected));
        }
    }

    #[tokio::test]
    async fn generic_profiles_support_tool_suppression_by_default_and_can_opt_out() {
        let server = MockServer::start().await;
        let local_url = format!("{}/v1", server.uri());
        let mode = OpenAiCompatibleApiMode::ChatCompletions;
        let id = ProviderId::new("relay").unwrap();
        let domain = ReplayDomainId::new("test-relay").unwrap();
        let profiles = [
            OpenAiCompatibleProfile::custom(id.clone(), &local_url, domain.clone(), mode).unwrap(),
            OpenAiCompatibleProfile::local_explicit(id.clone(), &local_url, domain.clone(), mode)
                .unwrap(),
            OpenAiCompatibleProfile::public_custom(
                id,
                "https://relay.example.test/v1",
                domain,
                mode,
            )
            .unwrap(),
        ];
        let relay = OpenAiCompatibleProvider::custom("relay", &local_url)
            .unwrap()
            .build()
            .unwrap();
        for provider in std::iter::once(relay).chain(profiles.into_iter().map(|profile| {
            OpenAiCompatibleProvider::builder(
                profile,
                OpenAiCompatibleCredential::unauthenticated(),
            )
            .build()
            .unwrap()
        })) {
            let model = provider.language("future-model").unwrap();
            assert!(model.supports_tool_suppression());
        }

        let opted_out = OpenAiCompatibleProvider::custom("relay", &local_url)
            .unwrap()
            .with_tool_suppression(false)
            .build()
            .unwrap();
        let model = opted_out.language("future-model").unwrap();
        assert!(!model.supports_tool_suppression());
        let error = model
            .generate(
                LanguageRequest::new(vec![Message::user("hello")]),
                CallOptions::default().with_tools_disabled(true),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    #[tokio::test]
    async fn compatible_chat_omits_tools_after_merging_defaults_and_raw_options() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_json(json!({
                "model": "future-model", "messages": [{"role": "user", "content": "hello"}],
                "stream": false, "store": false
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(r#"{"id":"chat-no-tools","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let mode = OpenAiCompatibleApiMode::ChatCompletions;
        let provider = OpenAiCompatibleProvider::builder(
            dual_mode_profile(&format!("{}/v1", server.uri())),
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .with_default_option(mode, "parallel_tool_calls", json!(true))
        .with_default_option(mode, "plugins", json!([{"id": "web"}]))
        .with_default_option(mode, "web_search_options", json!({}))
        .build()
        .unwrap();
        let model = provider.language_for(mode, "future-model").unwrap();
        assert!(model.supports_tool_suppression());
        let options = CallOptions::default()
            .with_tools_disabled(true)
            .with_raw_provider_options_for(
                &model,
                json!({"tools": [], "tool_choice": "auto", "store": false}),
            )
            .unwrap();
        let request = LanguageRequest::new(vec![Message::user("hello")])
            .with_tools([
                siumai_core::ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap(),
            ])
            .with_tool_choice(siumai_core::ToolChoice::Required);
        let response = model.generate(request, options).await.unwrap();
        assert_eq!(response.output_text().as_deref(), Some("ok"));
        server.verify().await;
    }

    #[derive(Debug)]
    struct ProtocolHeaderPolicy;

    impl ChatCodecPolicy for ProtocolHeaderPolicy {
        fn name(&self) -> &'static str {
            "protocol-header-test"
        }

        fn prepare(
            &self,
            _model: &ModelId,
            request: LanguageRequest,
            dialect: ChatCompletionsDialect,
            extra: BTreeMap<String, Value>,
        ) -> Result<PreparedChatCall, Error> {
            let headers = RequestHeaders::new()
                .try_insert(
                    HeaderName::from_static("x-provider-beta"),
                    HeaderValue::from_static("enabled"),
                )
                .map_err(|source| {
                    Error::new(ErrorKind::InvalidInput, "test protocol header is invalid")
                        .with_source(source)
                })?;
            Ok(PreparedChatCall {
                request,
                dialect,
                extra,
                headers,
                prompt_cache_resolver: None,
                warnings: Vec::new(),
            })
        }
    }

    #[derive(Debug)]
    struct CompatibleResponsesPolicy;

    impl ResponsesCodecPolicy for CompatibleResponsesPolicy {
        fn name(&self) -> &'static str {
            "compatible-responses-test"
        }

        fn prepare(
            &self,
            _model: &ModelId,
            request: LanguageRequest,
            extra: BTreeMap<String, Value>,
        ) -> Result<PreparedResponsesCall, Error> {
            Ok(PreparedResponsesCall {
                request,
                extra,
                headers: RequestHeaders::new(),
                native_tools: Vec::new(),
                function_tools: BTreeMap::new(),
                warnings: Vec::new(),
            })
        }
    }

    fn dual_mode_profile(base_url: &str) -> OpenAiCompatibleProfile {
        dual_mode_profile_with_platforms("public-api", "public-api")
            .unwrap()
            .with_test_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
    }

    fn dual_mode_profile_with_platforms(
        chat_platform: &str,
        responses_platform: &str,
    ) -> Result<OpenAiCompatibleProfile, OpenAiCompatibleConfigError> {
        let provider = ProviderId::new("dual-test").unwrap();
        let chat_scope = SupportScope::new(
            provider.clone(),
            PlatformId::new(chat_platform).unwrap(),
            ModelFamily::Language,
            ProtocolId::new(CHAT_PROTOCOL_ID).unwrap(),
            ApiModeId::new(CHAT_API_MODE_ID).unwrap(),
        );
        let responses_scope = SupportScope::new(
            provider,
            PlatformId::new(responses_platform).unwrap(),
            ModelFamily::Language,
            ProtocolId::new(OPENAI_RESPONSES_PROTOCOL).unwrap(),
            ApiModeId::new(RESPONSES_API_MODE_ID).unwrap(),
        );
        let evidence = VerificationEvidence::new(
            OfficialSource::new("https://api.dual.example/docs").unwrap(),
            VerificationDate::new(Date::new(2026, 8, 5).ok().unwrap()),
            ProtocolContractId::new("dual-openai-family-2026-08").unwrap(),
        );
        let model = ModelId::new("dual-model").unwrap();
        let catalog = ModelCatalog::new([
            ModelProfile::new(
                model.clone(),
                responses_scope.clone(),
                [ModelOperation::Generate, ModelOperation::Stream],
                ModelLifecycle::Retired { replacement: None },
                evidence.clone(),
            )
            .unwrap(),
            ModelProfile::new(
                model,
                chat_scope.clone(),
                [ModelOperation::Generate, ModelOperation::Stream],
                ModelLifecycle::Retired { replacement: None },
                evidence.clone(),
            )
            .unwrap(),
        ])
        .unwrap();
        let profile = ProviderProfile::verified(
            ProfileId::new("dual-test").unwrap(),
            vec![
                VerifiedSupportClaim::new(
                    responses_scope,
                    VerifiedFidelity::Compatible,
                    ApiStability::Stable,
                    evidence.clone(),
                ),
                VerifiedSupportClaim::new(
                    chat_scope,
                    VerifiedFidelity::Compatible,
                    ApiStability::Stable,
                    evidence,
                ),
            ],
            catalog,
        )
        .unwrap();
        let official_endpoint = EndpointConfig::official(
            "https://api.dual.example/v1",
            OfficialOrigin::new("https://api.dual.example").unwrap(),
        )
        .unwrap();

        OpenAiCompatibleProfile::verified_chat_and_responses(
            profile,
            official_endpoint,
            ChatCompletionsDialect::generic(),
        )
    }

    #[test]
    fn dual_mode_profile_rejects_mixed_platforms_on_one_endpoint() {
        assert!(matches!(
            dual_mode_profile_with_platforms("chat-platform", "responses-platform"),
            Err(OpenAiCompatibleConfigError::SharedEndpointScopeMismatch)
        ));
    }

    #[test]
    fn profile_kind_constrains_replay_audience() {
        let verified = dual_mode_profile_with_platforms("public-api", "public-api").unwrap();
        assert!(matches!(
            verified.with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("caller-relay").unwrap(),
            )),
            Err(OpenAiCompatibleConfigError::ReplayAudienceMismatch)
        ));

        let generic = OpenAiCompatibleProfile::public_custom(
            ProviderId::new("custom-test").unwrap(),
            "https://relay.example/v1",
            ReplayDomainId::new("caller-relay").unwrap(),
            OpenAiCompatibleApiMode::Responses,
        )
        .unwrap();
        assert!(matches!(
            generic.with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("official").unwrap(),
            )),
            Err(OpenAiCompatibleConfigError::ReplayAudienceMismatch)
        ));
    }

    #[test]
    fn custom_profiles_build_network_free_with_generic_identity() {
        let cases = [
            (
                "http://relay.example/v1",
                OpenAiCompatibleApiMode::ChatCompletions,
            ),
            (
                "http://8.8.8.8/v1",
                OpenAiCompatibleApiMode::ChatCompletions,
            ),
            (
                "http://192.168.1.20:8000/v1",
                OpenAiCompatibleApiMode::ChatCompletions,
            ),
            (
                "http://127.0.0.1:11434/v1",
                OpenAiCompatibleApiMode::ChatCompletions,
            ),
            (
                "http://[::1]:11434/v1",
                OpenAiCompatibleApiMode::ChatCompletions,
            ),
            (
                "https://api.openai.com/v1",
                OpenAiCompatibleApiMode::Responses,
            ),
        ];

        for (base_url, mode) in cases {
            let provider_id = ProviderId::new("caller-relay").unwrap();
            let replay_domain = ReplayDomainId::new("caller-relay-history").unwrap();
            let profile = OpenAiCompatibleProfile::custom(
                provider_id.clone(),
                base_url,
                replay_domain.clone(),
                mode,
            )
            .unwrap();
            assert!(matches!(
                profile.endpoint().policy(),
                siumai_transport::EndpointPolicy::TrustedCustom
            ));
            let support = profile.provider_profile();
            assert!(support.verified_claims().is_none());
            assert_eq!(
                support.generic_claim().unwrap().stability(),
                ApiStability::Experimental
            );
            let scope = profile.scope(mode).unwrap();
            assert_eq!(scope.provider_id(), &provider_id);
            assert_eq!(scope.platform().unwrap().as_str(), "custom-endpoint");
            assert_eq!(
                scope.replay_domain(),
                Some(&ReplayDomain::custom(replay_domain))
            );

            let provider = OpenAiCompatibleProvider::builder(
                profile,
                OpenAiCompatibleCredential::unauthenticated(),
            )
            .build()
            .unwrap();
            let model = provider.language("future-served-model").unwrap();
            assert_eq!(model.descriptor().api_mode(), Some(mode.as_str()));
            assert_eq!(model.descriptor().platform(), Some("custom-endpoint"));
        }
    }

    #[test]
    fn custom_profiles_reject_invalid_scheme_and_userinfo() {
        for base_url in [
            "ftp://relay.example/v1",
            "https://user:password@relay.example/v1",
        ] {
            assert!(matches!(
                OpenAiCompatibleProfile::custom(
                    ProviderId::new("caller-relay").unwrap(),
                    base_url,
                    ReplayDomainId::new("caller-relay-history").unwrap(),
                    OpenAiCompatibleApiMode::ChatCompletions,
                ),
                Err(OpenAiCompatibleConfigError::Endpoint(_))
            ));
        }
    }

    #[test]
    fn custom_endpoint_preserves_explicit_shared_address_policy() {
        let endpoint =
            EndpointConfig::shared_address_space_explicit("http://100.64.0.42:8080").unwrap();
        let profile = OpenAiCompatibleProfile::custom_endpoint(
            ProviderId::new("caller-relay").unwrap(),
            endpoint,
            ReplayDomain::custom(ReplayDomainId::new("caller-relay").unwrap()),
            OpenAiCompatibleApiMode::Responses,
        )
        .unwrap()
        .with_responses_wire_dialect(ResponsesWireDialect::compatible());

        let scope = profile.scope(OpenAiCompatibleApiMode::Responses).unwrap();
        assert_eq!(scope.platform().unwrap().as_str(), "local");
        assert!(!scope.replay_domain().unwrap().audience().is_official());
        assert!(matches!(
            profile.endpoint().policy(),
            siumai_transport::EndpointPolicy::LocalExplicit(
                siumai_transport::LocalNetworkGrant::SharedAddressSpace
            )
        ));
    }

    #[test]
    fn static_validation_rejects_credentials_and_protected_defaults_synchronously() {
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            "http://127.0.0.1:11434/v1",
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        assert!(
            OpenAiCompatibleProvider::builder(
                profile.clone(),
                OpenAiCompatibleCredential::api_key("")
            )
            .build()
            .is_err()
        );
        assert!(matches!(
            OpenAiCompatibleProvider::builder(
                profile,
                OpenAiCompatibleCredential::unauthenticated()
            )
            .with_default_option(
                OpenAiCompatibleApiMode::ChatCompletions,
                "model",
                Value::String("rewritten".to_string()),
            )
            .build(),
            Err(OpenAiCompatibleConfigError::InvalidDefaultOption(field)) if field == "model"
        ));
    }

    #[derive(serde::Serialize)]
    struct CanonicalChatOption {
        model: &'static str,
    }

    impl TypedProviderOptions for CanonicalChatOption {
        const NAMESPACE: &'static str = "local-test";
        const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
        const API_MODE: Option<&'static str> = Some(CHAT_API_MODE_ID);
    }

    #[test]
    fn typed_options_cannot_override_canonical_request_fields() {
        let options = ProviderOptions::typed(&CanonicalChatOption { model: "rewritten" })
            .expect("test typed options serialize");
        let merger =
            CompatibleOptionMerger::new(OpenAiCompatibleApiMode::ChatCompletions, BTreeMap::new());

        assert!(matches!(
            merger.validate_options(&options, false),
            Err(ProviderOptionError::Rejected { path, .. }) if path == "model"
        ));
    }

    #[test]
    fn provider_applies_one_http_transport_settings_snapshot() {
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-settings-test").unwrap(),
            "http://127.0.0.1:11434/v1",
            ReplayDomainId::new("local-settings-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let settings = siumai_transport::ProviderHttpTransportSettings::default()
            .with_limits(TransportLimits {
                max_response_bytes: 32 * 1024,
                ..TransportLimits::default()
            })
            .unwrap();

        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .with_http_transport_settings(settings)
        .build()
        .unwrap();

        assert_eq!(
            provider.runtime.transport.limits().max_response_bytes,
            32 * 1024
        );
    }

    #[test]
    fn prebuilt_transport_rejects_all_auth_setters() {
        let profile = dual_mode_profile("http://127.0.0.1:11434/v1");
        let transport = ProviderTransport::builder(profile.endpoint().clone())
            .build()
            .unwrap();
        let builder =
            || OpenAiCompatibleProvider::builder_with_transport(profile.clone(), transport.clone());
        assert!(builder().build().is_ok());
        for result in [
            builder().with_api_key("offline-test-key").build(),
            builder()
                .with_optional_api_key(Some("offline-test-key".to_owned()))
                .build(),
            builder().without_auth().build(),
        ] {
            assert!(matches!(
                result,
                Err(OpenAiCompatibleConfigError::PrebuiltTransportAuthConflict)
            ));
        }
    }

    #[test]
    fn prebuilt_transport_requires_the_exact_profile_endpoint() {
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("prebuilt-endpoint-test").unwrap(),
            "http://127.0.0.1:11434/v1",
            ReplayDomainId::new("prebuilt-endpoint-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let transport = ProviderTransport::builder(
            EndpointConfig::local_explicit("http://127.0.0.1:11435/v1").unwrap(),
        )
        .build()
        .unwrap();

        let error = OpenAiCompatibleProvider::builder_with_transport(profile, transport)
            .build()
            .unwrap_err();

        assert!(matches!(
            error,
            OpenAiCompatibleConfigError::PrebuiltTransportEndpointMismatch
        ));
    }

    #[tokio::test]
    async fn chat_codec_can_add_non_credential_protocol_headers() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(header("x-provider-beta", "enabled"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(r#"{"id":"chat-header","model":"dual-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let profile = dual_mode_profile(&format!("{}/v1", server.uri()))
            .with_chat_codec_policy(Arc::new(ProtocolHeaderPolicy));
        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();

        let response = provider
            .chat_completions("dual-model")
            .unwrap()
            .generate(
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                CallOptions::default(),
            )
            .await
            .unwrap();

        assert_eq!(response.id(), Some("chat-header"));
        server.verify().await;
    }

    #[test]
    fn thousands_of_models_share_one_runtime_and_registration_uses_same_scope() {
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            "http://127.0.0.1:11434/v1",
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let runtime = Arc::as_ptr(&provider.runtime);
        for index in 0..10_000 {
            let model = provider.language(format!("future:{index}")).unwrap();
            assert_eq!(Arc::as_ptr(&model.runtime), runtime);
        }

        let direct = provider.language("future:model").unwrap();
        let erased = provider
            .registration()
            .language_model(ModelId::new("future:model").unwrap())
            .unwrap();
        assert_eq!(direct.descriptor(), erased.descriptor());
        assert_eq!(
            direct.descriptor().instance_id(),
            erased.descriptor().instance_id()
        );
    }

    #[test]
    fn cloned_profile_builds_receive_distinct_instance_identities() {
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            "http://127.0.0.1:11434/v1",
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let first = OpenAiCompatibleProvider::builder(
            profile.clone(),
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let second = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();

        let first_model = first.language("future:model").unwrap();
        let second_model = second.language("future:model").unwrap();

        assert_ne!(
            first_model.descriptor().instance_id(),
            second_model.descriptor().instance_id()
        );
    }

    #[test]
    fn exact_raw_options_reach_only_the_selected_compatible_instance() {
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            "http://127.0.0.1:11434/v1",
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let first = OpenAiCompatibleProvider::builder(
            profile.clone(),
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let second = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let first_model = first.language("future:model").unwrap();
        let second_model = second.language("future:model").unwrap();
        let options = CallOptions::default()
            .with_raw_provider_options_for(
                &first_model,
                json!({"future_compatible_field": "enabled"}),
            )
            .unwrap();

        let selected = first
            .runtime
            .options_for(
                &first_model,
                OpenAiCompatibleApiMode::ChatCompletions,
                &options,
            )
            .unwrap();
        assert_eq!(
            selected.raw.as_ref().unwrap()["future_compatible_field"],
            "enabled"
        );
        assert!(!selected.typed.contains_key("future_compatible_field"));
        assert!(matches!(
            second.runtime.options_for(
                &second_model,
                OpenAiCompatibleApiMode::ChatCompletions,
                &options,
            ),
            Err(ProviderOptionError::ExactTargetMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn identity_codec_applies_raw_only_to_the_final_request_body() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_string_contains(r#""future_compatible_field":"enabled""#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(r#"{"id":"chat-raw","model":"future:model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            format!("{}/v1", server.uri()),
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let model = provider.language("future:model").unwrap();
        let options = CallOptions::default()
            .with_raw_provider_options_for(&model, json!({"future_compatible_field": "enabled"}))
            .unwrap();

        let response = model
            .generate(
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                options,
            )
            .await
            .unwrap();

        assert_eq!(response.id(), Some("chat-raw"));
        server.verify().await;
    }

    #[tokio::test]
    async fn unreviewed_branded_codec_rejects_raw_before_transport() {
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            "http://127.0.0.1:9/v1",
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap()
        .with_chat_codec_policy(Arc::new(ProtocolHeaderPolicy));
        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let model = provider.language("future:model").unwrap();
        let options = CallOptions::default()
            .with_raw_provider_options_for(&model, json!({"future_field": true}))
            .unwrap();

        let error = model
            .generate(
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                options,
            )
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            error.message(),
            "provider options are invalid for Chat Completions"
        );
        assert!(
            error
                .sensitive_source()
                .unwrap()
                .expose()
                .to_string()
                .contains("raw provider options")
        );
    }

    #[tokio::test]
    async fn dual_mode_profile_routes_exact_registrations_through_one_runtime() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_string_contains(r#""model":"dual-model""#))
            .and(body_string_contains(r#""input":"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(r#"{"id":"resp-dual","object":"response","created_at":1785811200,"model":"dual-model","status":"completed","output":[{"id":"msg-dual","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"responses-ok","annotations":[]}]}],"usage":{"input_tokens":1,"input_tokens_details":{"cached_tokens":0},"output_tokens":1,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":2},"error":null,"incomplete_details":null,"reasoning":null}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_string_contains(r#""model":"dual-model""#))
            .and(body_string_contains(r#""messages":"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(r#"{"id":"chat-dual","model":"dual-model","choices":[{"index":0,"message":{"role":"assistant","content":"chat-ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::builder(
            dual_mode_profile(&format!("{}/v1", server.uri())),
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();

        assert_eq!(
            provider.recommended_mode(),
            OpenAiCompatibleApiMode::Responses
        );
        let recommended = provider.registration();
        let responses_registration = provider.responses_registration().unwrap();
        let chat_registration = provider.chat_completions_registration().unwrap();
        assert_eq!(
            recommended.scope(ModelFamily::Language),
            responses_registration.scope(ModelFamily::Language)
        );
        assert_eq!(
            responses_registration
                .api_mode(ModelFamily::Language)
                .unwrap()
                .as_str(),
            RESPONSES_API_MODE_ID
        );
        assert_eq!(
            responses_registration
                .protocol(ModelFamily::Language)
                .unwrap()
                .as_str(),
            OPENAI_RESPONSES_PROTOCOL
        );
        assert_eq!(
            chat_registration
                .api_mode(ModelFamily::Language)
                .unwrap()
                .as_str(),
            CHAT_API_MODE_ID
        );
        assert_eq!(
            chat_registration
                .protocol(ModelFamily::Language)
                .unwrap()
                .as_str(),
            CHAT_PROTOCOL_ID
        );
        assert_ne!(
            responses_registration.scope(ModelFamily::Language),
            chat_registration.scope(ModelFamily::Language)
        );
        let retired_profiles = provider
            .profile()
            .provider_profile()
            .catalog()
            .unwrap()
            .iter()
            .filter(|entry| entry.model().as_str() == "dual-model")
            .collect::<Vec<_>>();
        assert_eq!(retired_profiles.len(), 2);
        assert!(
            retired_profiles
                .iter()
                .all(|entry| matches!(entry.lifecycle(), ModelLifecycle::Retired { .. }))
        );

        let responses = provider.responses("dual-model").unwrap();
        let chat = provider.chat_completions("dual-model").unwrap();
        assert!(Arc::ptr_eq(&responses.runtime, &chat.runtime));
        assert_eq!(
            responses.descriptor().scope(),
            responses_registration
                .scope(ModelFamily::Language)
                .expect("responses language scope")
        );
        assert_eq!(
            chat.descriptor().scope(),
            chat_registration
                .scope(ModelFamily::Language)
                .expect("chat language scope")
        );
        assert_eq!(
            provider.language("dual-model").unwrap().api_mode(),
            OpenAiCompatibleApiMode::Responses
        );

        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);
        let responses_result = responses
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        let chat_result = chat
            .generate(request, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(responses_result.id(), Some("resp-dual"));
        assert_eq!(chat_result.id(), Some("chat-dual"));

        let future = ModelId::new("future:model").unwrap();
        for registration in [&responses_registration, &chat_registration] {
            assert!(registration.language_model(future.clone()).is_ok());
        }
        server.verify().await;
    }

    #[tokio::test]
    async fn responses_stream_has_one_terminal_and_incomplete_eof_fails() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_string_contains(r#""model":"dual-model""#))
            .and(body_string_contains(r#""stream":true"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_bytes(concat!(
                "data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp-stream\",\"created_at\":1785811200,\"model\":\"dual-model\",\"status\":\"in_progress\",\"output\":[],\"usage\":null,\"error\":null,\"incomplete_details\":null,\"reasoning\":null}}\n\n",
                "data: {\"type\":\"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"id\":\"msg-compatible\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n",
                "data: {\"type\":\"response.output_item.done\",\"sequence_number\":2,\"output_index\":0,\"item\":{\"id\":\"msg-compatible\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"compatible\",\"annotations\":[]}]}}\n\n",
                "data: {\"type\":\"response.completed\",\"sequence_number\":3,\"response\":{\"id\":\"resp-stream\",\"created_at\":1785811200,\"model\":\"dual-model\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"compatible\",\"annotations\":[]}]}],\"usage\":{\"input_tokens\":0,\"input_tokens_details\":{\"cached_tokens\":0},\"output_tokens\":0,\"output_tokens_details\":{\"reasoning_tokens\":0},\"total_tokens\":0},\"error\":null,\"incomplete_details\":null,\"reasoning\":null}}\n\n",
            )),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_string_contains(r#""model":"future:eof""#))
            .and(body_string_contains(r#""stream":true"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_bytes("data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp-eof\",\"created_at\":1785811200,\"model\":\"future:eof\",\"status\":\"in_progress\",\"output\":[],\"usage\":null,\"error\":null,\"incomplete_details\":null,\"reasoning\":null}}\n\n"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let profile = dual_mode_profile(&format!("{}/v1", server.uri()))
            .with_responses_codec_policy(Arc::new(CompatibleResponsesPolicy))
            .with_responses_wire_dialect(ResponsesWireDialect::compatible());
        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);

        let completed_events = provider
            .responses("dual-model")
            .unwrap()
            .stream(request.clone(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert_eq!(
            completed_events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        assert!(matches!(
            completed_events.last(),
            Some(siumai_core::LanguageStreamEvent::Terminal(
                siumai_core::StreamTerminal::Completed { response }
            )) if response.id() == Some("resp-stream")
                && response.content().iter().any(
                    |part| matches!(part, ContentPart::Text { text } if text == "compatible")
                )
        ));

        let incomplete_events = provider
            .responses("future:eof")
            .unwrap()
            .stream(request, CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert_eq!(
            incomplete_events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        assert!(matches!(
            incomplete_events.last(),
            Some(siumai_core::LanguageStreamEvent::Terminal(
                siumai_core::StreamTerminal::Failed { error, .. }
            )) if error.kind() == siumai_core::ErrorKind::UnexpectedEof
        ));
        server.verify().await;
    }

    #[tokio::test]
    async fn direct_and_erased_models_use_the_same_authenticated_wire_contract() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(header("authorization", "Bearer test-key"))
            .and(header("accept", "application/json"))
            .and(body_string_contains(r#""model":"future:model""#))
            .and(body_string_contains(r#""content":"hello""#))
            .and(body_string_contains(r#""stream":false"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(r#"{"id":"chat-1","model":"future:model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#),
            )
            .expect(2)
            .mount(&server)
            .await;
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            format!("{}/v1", server.uri()),
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::api_key("test-key"),
        )
        .build()
        .unwrap();
        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);

        let direct = provider.language("future:model").unwrap();
        let direct_response = direct
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        let erased = provider
            .registration()
            .language_model(ModelId::new("future:model").unwrap())
            .unwrap();
        let erased_response = erased
            .generate(request, CallOptions::default())
            .await
            .unwrap();

        assert_eq!(direct_response, erased_response);
        assert!(direct_response.warnings().is_empty());
        server.verify().await;
    }

    #[tokio::test]
    async fn stream_has_one_completed_terminal_and_preserves_usage_only_chunk() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_string_contains(r#""stream":true"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_bytes(concat!(
                "data: {\"id\":\"chat-1\",\"model\":\"future:model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":1,\"total_tokens\":1}}\n\n",
                "data: [DONE]\n\n"
            )),
            )
            .expect(1)
            .mount(&server)
            .await;
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            format!("{}/v1", server.uri()),
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let model = provider.language("future:model").unwrap();
        let events = model
            .stream(
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                CallOptions::default(),
            )
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;

        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        assert!(events.iter().any(|event| matches!(
            event,
            siumai_core::LanguageStreamEvent::Usage(usage)
                if usage.usage().input_tokens == siumai_core::UsageValue::Known(0)
        )));
        server.verify().await;
    }

    #[tokio::test]
    async fn provider_error_keeps_remote_canaries_off_default_diagnostics() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .respond_with(
                ResponseTemplate::new(400)
                    .insert_header("x-request-id", "safe-request-id")
                    .insert_header("x-private-canary", "canary-header-secret")
                    .set_body_bytes("canary-body-secret"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let profile = OpenAiCompatibleProfile::local_explicit(
            ProviderId::new("local-test").unwrap(),
            format!("{}/v1", server.uri()),
            ReplayDomainId::new("local-test").unwrap(),
            OpenAiCompatibleApiMode::ChatCompletions,
        )
        .unwrap();
        let provider = OpenAiCompatibleProvider::builder(
            profile,
            OpenAiCompatibleCredential::unauthenticated(),
        )
        .build()
        .unwrap();
        let error = provider
            .language("future:model")
            .unwrap()
            .generate(
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        let debug = format!("{error:?}");
        assert!(!debug.contains("canary-header-secret"));
        assert!(!debug.contains("canary-body-secret"));
        assert_eq!(
            error.diagnostics().and_then(|value| value.status()),
            Some(400)
        );
        assert_eq!(
            error.diagnostics().and_then(|value| value.request_id()),
            Some("safe-request-id")
        );
    }

    #[tokio::test]
    async fn custom_endpoint_supports_lan_embedding_image_and_generation_controls() {
        use siumai_core::{
            EmbeddingModel, EmbeddingRequest, GenerationConfig, ImageModel, ImageRequest, ToolSpec,
        };

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .and(body_json(json!({
                "model": "text-embedding-3-small",
                "input": ["alpha", "beta"],
                "encoding_format": "float",
                "dimensions": 2
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-request-id", "req-embed")
                    .set_body_json(json!({
                        "object": "list",
                        "model": "text-embedding-3-small",
                        "data": [
                            {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
                            {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}
                        ],
                        "usage": {"prompt_tokens": 4, "total_tokens": 4}
                    })),
            )
            .expect(1)
            .mount(&server)
            .await;

        let png_b64 = "iVBORw0KGgo=";
        Mock::given(method("POST"))
            .and(path("/v1/images/generations"))
            .and(body_json(json!({
                "model": "gpt-image-1",
                "prompt": "a lighthouse",
                "n": 1
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-request-id", "req-image")
                    .set_body_json(json!({
                        "created": 1700000000,
                        "data": [{"b64_json": png_b64, "revised_prompt": "bright lighthouse"}]
                    })),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_json(json!({
                "model": "qwen-local",
                "messages": [{"role": "user", "content": "hi"}],
                "top_k": 40,
                "presence_penalty": 0.5,
                "frequency_penalty": 0.25,
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object"},
                        "strict": true
                    }
                }],
                "stream": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chat-gen-controls",
                "model": "qwen-local",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let lan_provider = OpenAiCompatibleProvider::custom_endpoint(
            "lan-relay",
            EndpointConfig::custom("http://192.168.1.25:8000/v1").unwrap(),
        )
        .unwrap()
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("lan-history").unwrap(),
        ))
        .build()
        .unwrap();
        assert_eq!(
            lan_provider.profile().recommended_scope().replay_domain(),
            Some(&ReplayDomain::custom(
                ReplayDomainId::new("lan-history").unwrap(),
            ))
        );

        let provider = OpenAiCompatibleProvider::custom_endpoint(
            "local-gateway",
            EndpointConfig::custom(format!("{}/v1", server.uri())).unwrap(),
        )
        .unwrap()
        .with_chat_dialect(ChatCompletionsDialect::openai_compatible().with_top_k(true))
        .build()
        .unwrap();

        let embedding = provider
            .embedding("text-embedding-3-small")
            .unwrap()
            .embed(
                EmbeddingRequest::new(["alpha", "beta"])
                    .unwrap()
                    .with_dimensions(2)
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(embedding.embeddings, vec![vec![0.1, 0.2], vec![0.3, 0.4]]);
        assert_eq!(embedding.metadata.request_id.as_deref(), Some("req-embed"));

        let image = provider
            .image("gpt-image-1")
            .unwrap()
            .generate_image(
                ImageRequest::new("a lighthouse")
                    .unwrap()
                    .with_count(1)
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(image.images.len(), 1);
        assert_eq!(image.metadata.request_id.as_deref(), Some("req-image"));

        let mut req = LanguageRequest::new(vec![Message::user("hi")]).with_tools([ToolSpec::new(
            "lookup",
            None,
            json!({"type": "object"}),
        )
        .unwrap()
        .with_strict(true)]);
        req.generation = GenerationConfig::default()
            .with_top_k(40)
            .with_presence_penalty(0.5)
            .with_frequency_penalty(0.25);
        let chat = provider
            .language("qwen-local")
            .unwrap()
            .generate(req, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(chat.output_text().as_deref(), Some("ok"));
        server.verify().await;
    }
}
