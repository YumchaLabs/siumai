use std::fmt;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde_json::Value;
use siumai_core::{
    InvalidId, Model, ModelId, ModelLookupError, ProfileError, Provider, ProviderInstanceId,
    ProviderOptionError, ProviderOptionSelection, ProviderRegistration, ProviderRegistrationError,
    ProviderScope, SpeechLimits, SpeechModelProvider, TranscriptionModelProvider,
    TypedProviderOptions,
};
#[cfg(feature = "streaming")]
use siumai_core::{StreamingSpeechModelProvider, StreamingTranscriptionModelProvider};
#[cfg(feature = "streaming")]
use siumai_transport::AuthApplier;
use siumai_transport::{
    EndpointError, ProviderHttpTransportSettings, ProviderTransport, TransportConfigError,
};
use thiserror::Error;

use siumai_compat_core::env;

use super::credentials::{ElevenLabsCredential, ElevenLabsCredentialError};
use super::model::ElevenLabsSpeechModel;
use super::models;
use super::options::ElevenLabsSpeechOptions;
use super::profile::ElevenLabsProfile;
#[cfg(feature = "streaming")]
use super::streaming::{ElevenLabsStreamingSpeechModel, ElevenLabsStreamingTranscriptionModel};
use super::transcription::{ElevenLabsTranscriptionModel, ElevenLabsTranscriptionOptions};

/// A synchronously configured ElevenLabs native provider.
#[derive(Clone)]
pub struct ElevenLabsProvider {
    pub(crate) runtime: Arc<ProviderRuntime>,
    pub(crate) transcription_runtime: Arc<TranscriptionRuntime>,
    registration: ProviderRegistration,
}

impl ElevenLabsProvider {
    /// Construct the default provider using `ELEVENLABS_API_KEY`.
    pub fn from_env() -> Result<Self, ElevenLabsConfigError> {
        let key =
            env::nonblank("ELEVENLABS_API_KEY").ok_or(ElevenLabsConfigError::MissingApiKey)?;
        Self::builder(
            ElevenLabsProfile::official()?,
            ElevenLabsCredential::api_key(key),
        )
        .build()
    }

    pub fn builder(
        profile: ElevenLabsProfile,
        credential: ElevenLabsCredential,
    ) -> ElevenLabsProviderBuilder {
        ElevenLabsProviderBuilder::new(profile, credential)
    }

    /// Create a lightweight speech model from a textual open model ID.
    pub fn speech(
        &self,
        model: impl Into<String>,
    ) -> Result<ElevenLabsSpeechModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_speech_model(model))
    }

    /// Construct the canonical speech family handle.
    pub fn speech_model(&self, model: ModelId) -> Result<ElevenLabsSpeechModel, ModelLookupError> {
        Ok(self.create_speech_model(model))
    }

    pub fn registration(&self) -> ProviderRegistration {
        self.registration.clone()
    }

    pub fn profile(&self) -> &ElevenLabsProfile {
        &self.runtime.profile
    }

    fn create_speech_model(&self, model: ModelId) -> ElevenLabsSpeechModel {
        ElevenLabsSpeechModel::new(self.runtime.clone(), model)
    }

    pub fn transcription(
        &self,
        model: impl Into<String>,
    ) -> Result<ElevenLabsTranscriptionModel, ModelLookupError> {
        self.transcription_model(ModelId::new(model.into())?)
    }

    pub fn transcription_model(
        &self,
        model: ModelId,
    ) -> Result<ElevenLabsTranscriptionModel, ModelLookupError> {
        Ok(ElevenLabsTranscriptionModel::new(
            self.transcription_runtime.clone(),
            model,
        ))
    }

    pub fn default_transcription_model(
        &self,
    ) -> Result<ElevenLabsTranscriptionModel, ModelLookupError> {
        self.transcription(models::DEFAULT_TRANSCRIPTION)
    }

    /// Create a lightweight streaming speech synthesis handle over ElevenLabs WebSocket
    /// `stream-input` (and HTTP `/stream`).
    #[cfg(feature = "streaming")]
    pub fn streaming_speech(
        &self,
        model: impl Into<String>,
    ) -> Result<ElevenLabsStreamingSpeechModel, ModelLookupError> {
        self.streaming_speech_model(ModelId::new(model.into())?)
    }

    /// Construct the canonical streaming speech family handle.
    #[cfg(feature = "streaming")]
    pub fn streaming_speech_model(
        &self,
        model: ModelId,
    ) -> Result<ElevenLabsStreamingSpeechModel, ModelLookupError> {
        Ok(ElevenLabsStreamingSpeechModel::new(
            self.runtime.clone(),
            model,
        ))
    }

    /// Create a lightweight streaming transcription handle over ElevenLabs Scribe Realtime
    /// WebSockets (`/v1/speech-to-text/realtime`).
    #[cfg(feature = "streaming")]
    pub fn streaming_transcription(
        &self,
        model: impl Into<String>,
    ) -> Result<ElevenLabsStreamingTranscriptionModel, ModelLookupError> {
        self.streaming_transcription_model(ModelId::new(model.into())?)
    }

    /// Construct the canonical streaming transcription family handle.
    #[cfg(feature = "streaming")]
    pub fn streaming_transcription_model(
        &self,
        model: ModelId,
    ) -> Result<ElevenLabsStreamingTranscriptionModel, ModelLookupError> {
        Ok(ElevenLabsStreamingTranscriptionModel::new(
            self.transcription_runtime.clone(),
            model,
        ))
    }
}

impl Provider for ElevenLabsProvider {
    fn provider_id(&self) -> &siumai_core::ProviderId {
        self.runtime.scope.provider_id()
    }
}

impl SpeechModelProvider for ElevenLabsProvider {
    type Model = ElevenLabsSpeechModel;

    fn speech_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_speech_model(model))
    }
}

impl TranscriptionModelProvider for ElevenLabsProvider {
    type Model = ElevenLabsTranscriptionModel;

    fn transcription_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        ElevenLabsProvider::transcription_model(self, model)
    }
}

#[cfg(feature = "streaming")]
impl StreamingSpeechModelProvider for ElevenLabsProvider {
    type Model = ElevenLabsStreamingSpeechModel;

    fn streaming_speech_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        ElevenLabsProvider::streaming_speech_model(self, model)
    }
}

#[cfg(feature = "streaming")]
impl StreamingTranscriptionModelProvider for ElevenLabsProvider {
    type Model = ElevenLabsStreamingTranscriptionModel;

    fn streaming_transcription_model(
        &self,
        model: ModelId,
    ) -> Result<Self::Model, ModelLookupError> {
        ElevenLabsProvider::streaming_transcription_model(self, model)
    }
}

impl fmt::Debug for ElevenLabsProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ElevenLabsProvider")
            .field("scope", &self.runtime.scope)
            .field("transcription_scope", &self.transcription_runtime.scope)
            .field("profile", &self.runtime.profile)
            .finish()
    }
}

pub struct ElevenLabsProviderBuilder {
    profile: ElevenLabsProfile,
    credential: ElevenLabsCredential,
    http_transport_settings: ProviderHttpTransportSettings,
    default_voice: String,
    default_options: ElevenLabsSpeechOptions,
    default_transcription_options: ElevenLabsTranscriptionOptions,
    speech_limits: Option<SpeechLimits>,
}

impl ElevenLabsProviderBuilder {
    fn new(profile: ElevenLabsProfile, credential: ElevenLabsCredential) -> Self {
        Self {
            profile,
            credential,
            http_transport_settings: ProviderHttpTransportSettings::default(),
            default_voice: models::DEFAULT_VOICE.to_string(),
            default_options: ElevenLabsSpeechOptions::default(),
            default_transcription_options: ElevenLabsTranscriptionOptions::default(),
            speech_limits: None,
        }
    }

    /// Apply the complete provider stateless-HTTP infrastructure settings.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    pub fn with_default_voice(mut self, voice: impl Into<String>) -> Self {
        self.default_voice = voice.into();
        self
    }

    pub fn with_default_options(mut self, options: ElevenLabsSpeechOptions) -> Self {
        self.default_options = options;
        self
    }

    pub fn with_default_transcription_options(
        mut self,
        options: ElevenLabsTranscriptionOptions,
    ) -> Self {
        self.default_transcription_options = options;
        self
    }

    /// Override the model-profile speech budget for a deployment or route.
    pub fn with_speech_limits(mut self, limits: SpeechLimits) -> Self {
        self.speech_limits = Some(limits);
        self
    }

    /// Validate static settings and construct one shared provider runtime.
    pub fn build(self) -> Result<ElevenLabsProvider, ElevenLabsConfigError> {
        self.credential.validate()?;
        let default_voice = normalized_voice_id(&self.default_voice)
            .ok_or(ElevenLabsConfigError::InvalidDefaultVoice)?;
        self.default_options
            .validate()
            .map_err(ElevenLabsConfigError::InvalidDefaultOptions)?;
        self.default_transcription_options
            .validate()
            .map_err(ElevenLabsConfigError::InvalidDefaultTranscriptionOptions)?;
        if self.speech_limits.is_some_and(|limits| {
            limits.max_text_bytes == Some(0) || limits.max_text_chars == Some(0)
        }) {
            return Err(ElevenLabsConfigError::ZeroSpeechLimit);
        }

        let auth = self.credential.into_auth();
        let transport = ProviderTransport::builder(self.profile.endpoint().clone())
            .with_auth(auth.clone())
            .with_http_transport_settings(self.http_transport_settings)
            .build()?;
        let instance_id = ProviderInstanceId::new();
        let transcription_scope = self.profile.transcription_scope_arc();
        #[cfg(feature = "streaming")]
        let streaming_speech_scope = self.profile.streaming_speech_scope_arc()?;
        #[cfg(feature = "streaming")]
        let streaming_transcription_scope = self.profile.streaming_transcription_scope_arc()?;
        let runtime = Arc::new(ProviderRuntime {
            scope: self.profile.scope_arc(),
            #[cfg(feature = "streaming")]
            streaming_speech_scope,
            instance_id: instance_id.clone(),
            profile: self.profile,
            transport: transport.clone(),
            #[cfg(feature = "streaming")]
            auth: auth.clone(),
            default_voice,
            default_options: self.default_options,
            speech_limits: self.speech_limits,
        });
        let transcription_runtime = Arc::new(TranscriptionRuntime {
            scope: transcription_scope,
            #[cfg(feature = "streaming")]
            streaming_transcription_scope,
            instance_id,
            transport,
            #[cfg(feature = "streaming")]
            auth,
            default_options: self.default_transcription_options,
        });
        let speech = runtime.clone();
        let transcription = transcription_runtime.clone();
        let registration = ProviderRegistration::from_speech(
            runtime.scope.clone(),
            Arc::new(move |model| Ok(Arc::new(ElevenLabsSpeechModel::new(speech.clone(), model)))),
        )
        .bind_transcription(
            transcription_runtime.scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(ElevenLabsTranscriptionModel::new(
                    transcription.clone(),
                    model,
                )))
            }),
        )?;
        Ok(ElevenLabsProvider {
            runtime,
            transcription_runtime,
            registration,
        })
    }
}

pub(crate) struct ProviderRuntime {
    pub(crate) scope: Arc<ProviderScope>,
    #[cfg(feature = "streaming")]
    pub(crate) streaming_speech_scope: Arc<ProviderScope>,
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) profile: ElevenLabsProfile,
    pub(crate) transport: ProviderTransport,
    #[cfg(feature = "streaming")]
    pub(crate) auth: Arc<dyn AuthApplier>,
    pub(crate) default_voice: String,
    default_options: ElevenLabsSpeechOptions,
    speech_limits: Option<SpeechLimits>,
}

pub(crate) struct TranscriptionRuntime {
    pub(crate) scope: Arc<ProviderScope>,
    #[cfg(feature = "streaming")]
    pub(crate) streaming_transcription_scope: Arc<ProviderScope>,
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) transport: ProviderTransport,
    #[cfg(feature = "streaming")]
    pub(crate) auth: Arc<dyn AuthApplier>,
    default_options: ElevenLabsTranscriptionOptions,
}

impl TranscriptionRuntime {
    pub(crate) fn merge_options<M: Model + ?Sized>(
        &self,
        model: &M,
        options: &siumai_core::CallOptions,
    ) -> Result<ElevenLabsTranscriptionOptions, ProviderOptionError> {
        let selection = options.provider_options_for(model)?;
        merge_options(
            &self.default_options,
            &selection,
            "transcription",
            ElevenLabsTranscriptionOptions::merge_from,
        )
    }
}

impl ProviderRuntime {
    pub(crate) fn merge_options<M: Model + ?Sized>(
        &self,
        model: &M,
        options: &siumai_core::CallOptions,
    ) -> Result<ElevenLabsSpeechOptions, ProviderOptionError> {
        let selection = options.provider_options_for(model)?;
        merge_options(
            &self.default_options,
            &selection,
            "speech",
            ElevenLabsSpeechOptions::merge_from,
        )
    }

    pub(crate) fn speech_limits(&self, model: &ModelId) -> SpeechLimits {
        self.speech_limits
            .unwrap_or_else(|| self.profile.limits_for(model))
    }
}

impl fmt::Debug for ProviderRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderRuntime")
            .field("scope", &self.scope)
            .field("profile_id", self.profile.provider_profile().id())
            .field("transport", &"shared")
            .field("default_voice", &self.default_voice)
            .field("speech_limits", &self.speech_limits)
            .finish()
    }
}

fn merge_options<T>(
    defaults: &T,
    selection: &ProviderOptionSelection<'_>,
    mode: &str,
    merge_patch: fn(&mut T, T),
) -> Result<T, ProviderOptionError>
where
    T: Clone + DeserializeOwned + TypedProviderOptions,
{
    let mut merged = defaults.clone();
    for options in selection.typed() {
        let patch = serde_json::from_value::<T>(Value::Object(options.value().clone())).map_err(
            |error| ProviderOptionError::Rejected {
                path: "$".to_string(),
                reason: format!("options do not match the ElevenLabs {mode} schema: {error}"),
            },
        )?;
        patch.validate()?;
        merge_patch(&mut merged, patch);
    }
    if selection.raw_override().is_some() {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: format!("ElevenLabs {mode} only accepts typed provider options"),
        });
    }
    merged.validate()?;
    Ok(merged)
}

pub(crate) fn normalized_voice_id(value: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()
        && value.len() <= 256
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')))
    .then(|| value.to_string())
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ElevenLabsConfigError {
    #[error("ELEVENLABS_API_KEY must be set to a non-empty API key")]
    MissingApiKey,
    #[error("invalid ElevenLabs identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid ElevenLabs support profile: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid ElevenLabs model catalog: {0}")]
    Catalog(#[from] siumai_core::CatalogError),
    #[error("invalid ElevenLabs support verification date: {0}")]
    SupportDate(#[from] jiff::Error),
    #[error("invalid ElevenLabs endpoint: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("invalid ElevenLabs transport settings: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("invalid ElevenLabs credential: {0}")]
    Credential(#[from] ElevenLabsCredentialError),
    #[error("ElevenLabs default voice ID is invalid")]
    InvalidDefaultVoice,
    #[error("ElevenLabs default speech options are invalid: {0}")]
    InvalidDefaultOptions(ProviderOptionError),
    #[error("ElevenLabs default transcription options are invalid: {0}")]
    InvalidDefaultTranscriptionOptions(ProviderOptionError),
    #[error("ElevenLabs speech byte limit must be greater than zero")]
    ZeroSpeechLimit,
    #[error("support scope is not ElevenLabs native Text-to-Speech")]
    IncompatibleSupportScope,
    #[error("invalid ElevenLabs provider registration: {0}")]
    Registration(#[from] ProviderRegistrationError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{CallOptions, Model, ModelFamily, ProviderId, SpeechModel};
    use siumai_transport::TransportLimits;

    use crate::elevenlabs::ElevenLabsVoiceSettings;

    #[test]
    fn builder_applies_http_settings_to_speech_and_transcription() {
        let profile = ElevenLabsProfile::local_explicit("http://127.0.0.1:9876").unwrap();
        let limits = TransportLimits {
            max_response_bytes: 96 * 1024,
            ..TransportLimits::default()
        };
        let settings = ProviderHttpTransportSettings::default()
            .with_limits(limits)
            .expect("valid settings");
        let provider =
            ElevenLabsProvider::builder(profile, ElevenLabsCredential::api_key("test-key"))
                .with_http_transport_settings(settings)
                .build()
                .expect("provider");

        assert_eq!(
            provider.runtime.transport.limits().max_response_bytes,
            96 * 1024
        );
        assert_eq!(
            provider
                .transcription_runtime
                .transport
                .limits()
                .max_response_bytes,
            96 * 1024
        );
    }

    #[test]
    fn speech_options_replace_nested_defaults_and_preserve_other_defaults() {
        let defaults = ElevenLabsSpeechOptions::new()
            .with_voice_settings(ElevenLabsVoiceSettings::new().with_stability(0.4))
            .with_logging(true)
            .with_seed(7);
        let provider = ElevenLabsProvider::builder(
            ElevenLabsProfile::official().unwrap(),
            ElevenLabsCredential::api_key("test-key"),
        )
        .with_default_options(defaults)
        .build()
        .unwrap();
        let model = provider.speech(models::DEFAULT).unwrap();
        let patch = ElevenLabsSpeechOptions::new()
            .with_voice_settings(ElevenLabsVoiceSettings::new().with_style(0.5))
            .with_logging(false);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &patch)
            .unwrap();
        let merged = provider.runtime.merge_options(&model, &call).unwrap();
        assert_eq!(
            serde_json::to_value(merged).unwrap(),
            serde_json::json!({
                "voice_settings": {"style": 0.5},
                "enable_logging": false,
                "seed": 7,
            })
        );
    }

    #[test]
    fn builder_rejects_static_configuration_and_registration_matches_direct_model() {
        let profile = ElevenLabsProfile::local_explicit("http://127.0.0.1:9876").unwrap();
        let invalid =
            ElevenLabsProvider::builder(profile.clone(), ElevenLabsCredential::api_key("test-key"))
                .with_default_voice("../voice")
                .build();
        assert!(matches!(
            invalid,
            Err(ElevenLabsConfigError::InvalidDefaultVoice)
        ));

        let provider =
            ElevenLabsProvider::builder(profile.clone(), ElevenLabsCredential::api_key("test-key"))
                .build()
                .unwrap();
        let separately_built =
            ElevenLabsProvider::builder(profile, ElevenLabsCredential::api_key("test-key"))
                .build()
                .unwrap();
        let direct = provider.speech(models::DEFAULT).unwrap();
        let transcription = provider.default_transcription_model().unwrap();
        let separate = separately_built.speech(models::DEFAULT).unwrap();
        let erased = provider
            .registration()
            .speech_model(ModelId::new(models::DEFAULT).unwrap())
            .unwrap();
        assert_eq!(direct.descriptor(), erased.descriptor());
        assert_eq!(
            direct.descriptor().instance_id(),
            transcription.descriptor().instance_id()
        );
        assert_eq!(
            direct.descriptor().instance_id(),
            erased.descriptor().instance_id()
        );
        assert_ne!(
            direct.descriptor().instance_id(),
            separate.descriptor().instance_id()
        );
        assert_eq!(direct.limits(), erased.limits());
        assert_eq!(direct.family(), ModelFamily::Speech);
        assert_eq!(
            direct.provider_id(),
            &ProviderId::new("elevenlabs").unwrap()
        );
    }
}
