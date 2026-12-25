use std::fmt;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use siumai_core::{
    InvalidId, Model, ModelId, ModelLookupError, Provider, ProviderInstanceId, ProviderOptionError,
    ProviderOptionSelection, ProviderOptions, ProviderRegistration, ProviderRegistrationError,
    ProviderScope, SpeechModelProvider, TranscriptionModelProvider, TypedProviderOptions,
};
#[cfg(feature = "streaming")]
use siumai_core::{StreamingSpeechModelProvider, StreamingTranscriptionModelProvider};
#[cfg(feature = "streaming")]
use siumai_transport::AuthApplier;
use siumai_transport::{
    EndpointConfig, EndpointError, EndpointPolicy, OfficialOrigin, ProviderHttpTransportSettings,
    ProviderTransport, TransportConfigError,
};
use thiserror::Error;

use crate::deepgram::credential::{DeepgramCredential, DeepgramCredentialError};
use crate::deepgram::model::DeepgramTranscriptionModel;
use crate::deepgram::options::DeepgramTranscriptionOptions;
use crate::deepgram::profile::{DeepgramProfile, DeepgramProfileError};
use crate::deepgram::speech::DeepgramSpeechModel;
#[cfg(feature = "streaming")]
use crate::deepgram::streaming::{
    DeepgramStreamingSpeechModel, DeepgramStreamingTranscriptionModel,
};
use siumai_compat_core::media::MediaRuntime;

const DEEPGRAM_ORIGIN: &str = "https://api.deepgram.com";

/// Long-lived configured Deepgram provider sharing transport and auth state.
#[derive(Clone)]
pub struct DeepgramProvider {
    pub(crate) runtime: Arc<ProviderRuntime>,
    pub(crate) speech_runtime: Arc<MediaRuntime>,
    registration: ProviderRegistration,
    profile: DeepgramProfile,
}

impl DeepgramProvider {
    /// Construct the default provider using `DEEPGRAM_API_KEY`.
    pub fn from_env() -> Result<Self, DeepgramConfigError> {
        Self::builder(DeepgramCredential::from_env()?).build()
    }

    pub fn builder(credential: DeepgramCredential) -> DeepgramProviderBuilder {
        DeepgramProviderBuilder::new(credential)
    }

    pub fn from_api_key(api_key: impl Into<String>) -> Result<Self, DeepgramConfigError> {
        Self::builder(DeepgramCredential::api_key(api_key)).build()
    }

    /// Create a lightweight transcription model from a textual open model ID.
    pub fn transcription(
        &self,
        model: impl Into<String>,
    ) -> Result<DeepgramTranscriptionModel, ModelLookupError> {
        let model = ModelId::new(model.into())?;
        Ok(self.create_transcription_model(model))
    }

    /// Construct the canonical transcription family handle.
    pub fn transcription_model(
        &self,
        model: ModelId,
    ) -> Result<DeepgramTranscriptionModel, ModelLookupError> {
        Ok(self.create_transcription_model(model))
    }

    pub fn default_transcription_model(
        &self,
    ) -> Result<DeepgramTranscriptionModel, ModelLookupError> {
        self.transcription(crate::deepgram::models::DEFAULT_TRANSCRIPTION)
    }

    /// Create a lightweight buffered Aura speech model from an open model ID.
    pub fn speech(
        &self,
        model: impl Into<String>,
    ) -> Result<DeepgramSpeechModel, ModelLookupError> {
        self.speech_model(ModelId::new(model.into())?)
    }

    pub fn speech_model(&self, model: ModelId) -> Result<DeepgramSpeechModel, ModelLookupError> {
        Ok(DeepgramSpeechModel::new(self.speech_runtime.clone(), model))
    }

    pub fn default_speech_model(&self) -> Result<DeepgramSpeechModel, ModelLookupError> {
        self.speech(crate::deepgram::models::DEFAULT_SPEECH)
    }

    /// Create a lightweight streaming transcription handle over Deepgram Live (`/v1/listen`)
    /// or Flux (`/v2/listen`) WebSockets.
    #[cfg(feature = "streaming")]
    pub fn streaming_transcription(
        &self,
        model: impl Into<String>,
    ) -> Result<DeepgramStreamingTranscriptionModel, ModelLookupError> {
        self.streaming_transcription_model(ModelId::new(model.into())?)
    }

    /// Construct the canonical streaming transcription family handle.
    #[cfg(feature = "streaming")]
    pub fn streaming_transcription_model(
        &self,
        model: ModelId,
    ) -> Result<DeepgramStreamingTranscriptionModel, ModelLookupError> {
        Ok(DeepgramStreamingTranscriptionModel::new(
            self.runtime.clone(),
            model,
        ))
    }

    /// Create a lightweight streaming speech synthesis handle over Deepgram Aura WebSocket TTS
    /// (`/v1/speak`).
    #[cfg(feature = "streaming")]
    pub fn streaming_speech(
        &self,
        model: impl Into<String>,
    ) -> Result<DeepgramStreamingSpeechModel, ModelLookupError> {
        self.streaming_speech_model(ModelId::new(model.into())?)
    }

    /// Construct the canonical streaming speech family handle.
    #[cfg(feature = "streaming")]
    pub fn streaming_speech_model(
        &self,
        model: ModelId,
    ) -> Result<DeepgramStreamingSpeechModel, ModelLookupError> {
        Ok(DeepgramStreamingSpeechModel::new(
            self.runtime.clone(),
            model,
        ))
    }

    pub fn registration(&self) -> ProviderRegistration {
        self.registration.clone()
    }

    pub fn profile(&self) -> &DeepgramProfile {
        &self.profile
    }

    fn create_transcription_model(&self, model: ModelId) -> DeepgramTranscriptionModel {
        DeepgramTranscriptionModel::new(self.runtime.clone(), model)
    }
}

impl Provider for DeepgramProvider {
    fn provider_id(&self) -> &siumai_core::ProviderId {
        self.runtime.scope.provider_id()
    }
}

impl TranscriptionModelProvider for DeepgramProvider {
    type Model = DeepgramTranscriptionModel;

    fn transcription_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(self.create_transcription_model(model))
    }
}

impl SpeechModelProvider for DeepgramProvider {
    type Model = DeepgramSpeechModel;

    fn speech_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        DeepgramProvider::speech_model(self, model)
    }
}

#[cfg(feature = "streaming")]
impl StreamingTranscriptionModelProvider for DeepgramProvider {
    type Model = DeepgramStreamingTranscriptionModel;

    fn streaming_transcription_model(
        &self,
        model: ModelId,
    ) -> Result<Self::Model, ModelLookupError> {
        DeepgramProvider::streaming_transcription_model(self, model)
    }
}

#[cfg(feature = "streaming")]
impl StreamingSpeechModelProvider for DeepgramProvider {
    type Model = DeepgramStreamingSpeechModel;

    fn streaming_speech_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        DeepgramProvider::streaming_speech_model(self, model)
    }
}

impl fmt::Debug for DeepgramProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeepgramProvider")
            .field("scope", &self.runtime.scope)
            .field("speech_scope", &self.speech_runtime.scope)
            .field("transport", &"shared")
            .finish()
    }
}

pub struct DeepgramProviderBuilder {
    credential: DeepgramCredential,
    endpoint: Option<EndpointConfig>,
    http_transport_settings: ProviderHttpTransportSettings,
    default_options: DeepgramTranscriptionOptions,
}

impl DeepgramProviderBuilder {
    fn new(credential: DeepgramCredential) -> Self {
        Self {
            credential,
            endpoint: None,
            http_transport_settings: ProviderHttpTransportSettings::default(),
            default_options: DeepgramTranscriptionOptions::new(),
        }
    }

    /// Select a statically validated endpoint, including an explicit local grant for tests.
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.endpoint = Some(endpoint);
        self
    }

    /// Apply the complete provider stateless-HTTP infrastructure settings.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    pub fn with_default_options(mut self, options: DeepgramTranscriptionOptions) -> Self {
        self.default_options = options;
        self
    }

    /// Validate static settings and create one shared provider runtime without I/O.
    pub fn build(self) -> Result<DeepgramProvider, DeepgramConfigError> {
        self.credential.validate()?;
        let default_options = ProviderOptions::typed(&self.default_options)?;
        let verified_endpoint = self.endpoint.is_none();
        let endpoint = match self.endpoint {
            Some(endpoint) => endpoint,
            None => official_endpoint()?,
        };
        if self.credential.is_unauthenticated()
            && matches!(endpoint.policy(), EndpointPolicy::Official(_))
        {
            return Err(DeepgramConfigError::OfficialEndpointRequiresCredential);
        }
        let profile = if verified_endpoint {
            DeepgramProfile::current()?
        } else {
            DeepgramProfile::custom()?
        };

        let auth = self.credential.into_auth();
        let transport = ProviderTransport::builder(endpoint)
            .with_auth(auth.clone())
            .with_http_transport_settings(self.http_transport_settings)
            .build()?;
        let instance_id = ProviderInstanceId::new();
        #[cfg(feature = "streaming")]
        let streaming_transcription_scope = profile.streaming_transcription_scope()?;
        #[cfg(feature = "streaming")]
        let streaming_speech_scope = profile.streaming_speech_scope()?;
        let runtime = Arc::new(ProviderRuntime {
            scope: profile.scope(),
            #[cfg(feature = "streaming")]
            streaming_transcription_scope,
            #[cfg(feature = "streaming")]
            streaming_speech_scope,
            instance_id: instance_id.clone(),
            transport: transport.clone(),
            #[cfg(feature = "streaming")]
            auth,
            default_options,
        });
        let speech_runtime = Arc::new(MediaRuntime {
            scope: profile.speech_scope(),
            instance_id,
            transport,
        });
        let transcription = runtime.clone();
        let speech = speech_runtime.clone();
        let registration = ProviderRegistration::from_transcription(
            runtime.scope.clone(),
            Arc::new(move |model| {
                Ok(Arc::new(DeepgramTranscriptionModel::new(
                    transcription.clone(),
                    model,
                )))
            }),
        )
        .bind_speech(
            speech_runtime.scope.clone(),
            Arc::new(move |model| Ok(Arc::new(DeepgramSpeechModel::new(speech.clone(), model)))),
        )?;
        Ok(DeepgramProvider {
            runtime,
            speech_runtime,
            registration,
            profile,
        })
    }
}

impl fmt::Debug for DeepgramProviderBuilder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeepgramProviderBuilder")
            .field("credential", &self.credential)
            .field("endpoint", &self.endpoint)
            .field("provider_selected_endpoint", &self.endpoint.is_none())
            .field("http_transport_settings", &self.http_transport_settings)
            .field("default_options", &self.default_options)
            .finish()
    }
}

pub(crate) struct ProviderRuntime {
    pub(crate) scope: Arc<ProviderScope>,
    #[cfg(feature = "streaming")]
    pub(crate) streaming_transcription_scope: Arc<ProviderScope>,
    #[cfg(feature = "streaming")]
    pub(crate) streaming_speech_scope: Arc<ProviderScope>,
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) transport: ProviderTransport,
    #[cfg(feature = "streaming")]
    pub(crate) auth: Arc<dyn AuthApplier>,
    default_options: ProviderOptions,
}

impl ProviderRuntime {
    pub(crate) fn options<M: Model + ?Sized>(
        &self,
        model: &M,
        call: &siumai_core::CallOptions,
    ) -> Result<DeepgramTranscriptionOptions, ProviderOptionError> {
        let selection = call.provider_options_for(model)?;
        merge_options(
            self.default_options.value().clone(),
            &selection,
            "prerecorded transcription",
        )
    }
}

impl fmt::Debug for ProviderRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderRuntime")
            .field("scope", &self.scope)
            .field("transport", &"shared")
            .field("default_options", &self.default_options)
            .finish()
    }
}

pub(super) fn merge_options<T: DeserializeOwned + TypedProviderOptions>(
    mut merged: Map<String, Value>,
    selection: &ProviderOptionSelection<'_>,
    mode: &str,
) -> Result<T, ProviderOptionError> {
    for options in selection.typed() {
        decode_options::<T>(options.value().clone())?.validate()?;
        merged.extend(options.value().clone());
    }
    if selection.raw_override().is_some() {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: format!("Deepgram {mode} only accepts typed provider options"),
        });
    }
    let options = decode_options::<T>(merged)?;
    options.validate()?;
    Ok(options)
}

fn decode_options<T: DeserializeOwned>(
    options: Map<String, Value>,
) -> Result<T, ProviderOptionError> {
    serde_json::from_value(Value::Object(options)).map_err(|error| ProviderOptionError::Rejected {
        path: "$".to_string(),
        reason: error.to_string(),
    })
}

fn official_endpoint() -> Result<EndpointConfig, EndpointError> {
    let origin = OfficialOrigin::new(DEEPGRAM_ORIGIN)?;
    EndpointConfig::official(DEEPGRAM_ORIGIN, origin)
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DeepgramConfigError {
    #[error("invalid Deepgram identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid Deepgram support profile: {0}")]
    Profile(#[from] DeepgramProfileError),
    #[error("invalid Deepgram endpoint: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("invalid Deepgram transport settings: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("invalid Deepgram credential: {0}")]
    Credential(#[from] DeepgramCredentialError),
    #[error("invalid Deepgram default options: {0}")]
    Options(#[from] ProviderOptionError),
    #[error("invalid Deepgram provider registration: {0}")]
    Registration(#[from] ProviderRegistrationError),
    #[error("the official Deepgram endpoint requires an API key")]
    OfficialEndpointRequiresCredential,
}

#[cfg(test)]
mod tests {
    use siumai_core::{ApiStability, CallOptions, Model, ModelFamily, VerifiedFidelity};
    use siumai_transport::TransportLimits;

    use super::*;

    #[test]
    fn builder_applies_http_settings_to_both_native_families() {
        let limits = TransportLimits {
            max_response_bytes: 96 * 1024,
            ..TransportLimits::default()
        };
        let settings = ProviderHttpTransportSettings::default()
            .with_limits(limits)
            .expect("valid settings");
        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .with_http_transport_settings(settings)
            .build()
            .expect("provider");

        assert_eq!(
            provider.runtime.transport.limits().max_response_bytes,
            96 * 1024
        );
        assert_eq!(
            provider
                .speech_runtime
                .transport
                .limits()
                .max_response_bytes,
            96 * 1024
        );
    }

    #[test]
    fn build_is_static_and_models_share_one_runtime() {
        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .build()
            .unwrap();
        let runtime = Arc::as_ptr(&provider.runtime);
        for index in 0..1_000 {
            let model = provider
                .transcription(format!("future-model-{index}"))
                .unwrap();
            assert_eq!(Arc::as_ptr(&model.runtime), runtime);
            assert_eq!(model.family(), ModelFamily::Transcription);
        }
    }

    #[test]
    fn direct_and_registered_models_have_identical_identity() {
        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .build()
            .unwrap();
        let direct = provider.transcription("nova-3").unwrap();
        let erased = provider
            .registration()
            .transcription_model(ModelId::new("nova-3").unwrap())
            .unwrap();

        assert_eq!(direct.descriptor(), erased.descriptor());
        assert_eq!(
            direct.descriptor().instance_id(),
            erased.descriptor().instance_id()
        );
        assert_eq!(direct.descriptor().protocol(), Some("deepgram-prerecorded"));
        assert_eq!(direct.descriptor().api_mode(), Some("prerecorded"));
    }

    #[test]
    fn configured_instance_identity_spans_families_and_is_fresh_per_build() {
        let first = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .build()
            .unwrap();
        let second = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .build()
            .unwrap();

        let transcription = first.transcription("nova-3").unwrap();
        let speech = first.default_speech_model().unwrap();
        let separate = second.transcription("nova-3").unwrap();

        assert_eq!(
            transcription.descriptor().instance_id(),
            speech.descriptor().instance_id()
        );
        assert_ne!(
            transcription.descriptor().instance_id(),
            separate.descriptor().instance_id()
        );
    }

    #[test]
    fn official_profile_exposes_current_prerecorded_and_aura_models() {
        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .build()
            .unwrap();
        let profile = provider.profile().provider_profile();
        let claims = profile.verified_claims().unwrap();
        assert_eq!(claims.len(), 2);
        assert!(claims.iter().all(|claim| {
            claim.fidelity() == VerifiedFidelity::Native
                && claim.stability() == ApiStability::Stable
        }));
        assert_eq!(
            profile.catalog().unwrap().iter().count(),
            crate::deepgram::models::CURRENT_TRANSCRIPTION_MODELS.len()
                + crate::deepgram::models::CURRENT_SPEECH_MODELS.len()
        );
    }

    #[test]
    fn model_advisories_distinguish_rest_models_from_flux_and_accept_unknown_ids() {
        use crate::deepgram::models;
        use siumai_core::ModelLifecycle;

        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .build()
            .unwrap();
        let catalog = provider.profile().provider_profile().catalog().unwrap();
        for id in [
            models::transcription::NOVA_3,
            models::transcription::NOVA_3_GENERAL,
            models::transcription::NOVA_3_MEDICAL,
            models::speech::AURA_2_THALIA_EN,
        ] {
            let row = catalog
                .iter()
                .find(|row| row.model().as_str() == id)
                .unwrap();
            assert_eq!(row.lifecycle(), &ModelLifecycle::Active);
            assert_eq!(
                row.evidence().verified_at().value().to_string(),
                "2026-12-10"
            );
        }
        assert_eq!(models::speech::AURA_2, "aura-2");
        assert_eq!(models::realtime::FLUX, "flux");
        assert_eq!(
            models::realtime::CURRENT,
            ["flux-general-en", "flux-general-multi"]
        );
        assert!(
            catalog
                .iter()
                .all(|row| !models::realtime::CURRENT.contains(&row.model().as_str()))
        );
        assert_eq!(
            provider
                .transcription("unlisted-stt")
                .unwrap()
                .model_id()
                .as_str(),
            "unlisted-stt"
        );
        assert_eq!(
            provider.speech("unlisted-tts").unwrap().model_id().as_str(),
            "unlisted-tts"
        );
    }

    #[test]
    fn invalid_default_options_fail_synchronously() {
        let error = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .with_default_options(DeepgramTranscriptionOptions::new().with_utt_split(f64::NAN))
            .build()
            .unwrap_err();
        assert!(matches!(error, DeepgramConfigError::Options(_)));
    }

    #[test]
    fn official_endpoint_rejects_unauthenticated_configuration() {
        assert!(matches!(
            DeepgramProvider::builder(DeepgramCredential::unauthenticated()).build(),
            Err(DeepgramConfigError::OfficialEndpointRequiresCredential)
        ));
    }

    #[test]
    fn call_options_override_defaults_and_unknown_raw_fields_are_rejected() {
        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .build()
            .unwrap();
        let model = provider.transcription("nova-3").unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(
                &model,
                &DeepgramTranscriptionOptions::new()
                    .with_diarize_model(crate::deepgram::DeepgramDiarizeModel::V1),
            )
            .unwrap();
        assert_eq!(
            provider
                .runtime
                .options(&model, &call)
                .unwrap()
                .diarize_model(),
            Some(crate::deepgram::DeepgramDiarizeModel::V1)
        );

        let raw = CallOptions::default()
            .with_raw_provider_options_for(&model, serde_json::json!({"unknownFutureField": true}))
            .unwrap();
        let error = provider.runtime.options(&model, &raw).unwrap_err();
        assert!(matches!(
            error,
            ProviderOptionError::Rejected { path, reason }
                if path == "$" && reason.contains("typed provider options")
        ));
    }
}
