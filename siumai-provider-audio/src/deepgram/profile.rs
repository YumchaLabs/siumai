use std::sync::Arc;

use siumai_core::{
    ApiStability, GenericSupportClaim, ModelCatalog, ModelFamily, ModelOperation, PlatformId,
    ProfileError, ProfileId, ProviderId, ProviderProfile, ProviderScope, VerificationEvidence,
    VerifiedFidelity,
};
use thiserror::Error;

use siumai_compat_core::support::{
    self, active_models, protocol_evidence, provider_scope, verification_date,
    verified_profile as build_verified_profile,
};

pub const PROVIDER_ID: &str = "deepgram";
pub const PLATFORM_ID: &str = "public-api";
pub const PROTOCOL_ID: &str = "deepgram-prerecorded";
pub const API_MODE_ID: &str = "prerecorded";
pub const SPEECH_PROTOCOL_ID: &str = "deepgram-aura-tts";
pub const SPEECH_API_MODE_ID: &str = "tts";
#[cfg(feature = "streaming")]
pub const STREAMING_TRANSCRIPTION_PROTOCOL_ID: &str = "deepgram-streaming";
#[cfg(feature = "streaming")]
pub const STREAMING_TRANSCRIPTION_API_MODE_ID: &str = "streaming";
#[cfg(feature = "streaming")]
pub const STREAMING_SPEECH_PROTOCOL_ID: &str = "deepgram-aura-ws-tts";
#[cfg(feature = "streaming")]
pub const STREAMING_SPEECH_API_MODE_ID: &str = "ws-tts";
pub const VERIFIED_ON: &str = "2026-12-10";
pub const API_SOURCE: &str =
    "https://developers.deepgram.com/reference/speech-to-text/listen-pre-recorded";
pub const MODEL_SOURCE: &str = "https://developers.deepgram.com/docs/models-languages-overview";
pub const SPEECH_SOURCE: &str =
    "https://developers.deepgram.com/reference/text-to-speech/speak-request";
pub const SPEECH_MODEL_SOURCE: &str = "https://developers.deepgram.com/docs/tts-models";

/// Evidence-backed Deepgram prerecorded transcription profile.
#[derive(Debug, Clone)]
pub struct DeepgramProfile {
    profile: Arc<ProviderProfile>,
    scope: Arc<ProviderScope>,
    speech_scope: Arc<ProviderScope>,
}

impl DeepgramProfile {
    pub fn current() -> Result<Self, DeepgramProfileError> {
        let provider = ProviderId::new(PROVIDER_ID)?;
        let platform = PlatformId::new(PLATFORM_ID)?;
        let support_scope = support::scope(
            provider.clone(),
            platform.clone(),
            ModelFamily::Transcription,
            PROTOCOL_ID,
            API_MODE_ID,
        )?;
        let api_evidence = evidence(API_SOURCE, "deepgram-prerecorded-2026-12")?;
        let model_evidence = evidence(MODEL_SOURCE, "deepgram-model-catalog-2026-12")?;
        let speech_scope = support::scope(
            provider.clone(),
            platform.clone(),
            ModelFamily::Speech,
            SPEECH_PROTOCOL_ID,
            SPEECH_API_MODE_ID,
        )?;
        let speech_evidence = evidence(SPEECH_SOURCE, "deepgram-aura-tts-2026-12")?;
        let speech_model_evidence =
            evidence(SPEECH_MODEL_SOURCE, "deepgram-aura-model-catalog-2026-12")?;
        let catalog = ModelCatalog::new(
            active_models::<DeepgramProfileError>(
                crate::deepgram::models::CURRENT_TRANSCRIPTION_MODELS,
                &support_scope,
                ModelOperation::Transcribe,
                &model_evidence,
            )
            .chain(active_models(
                crate::deepgram::models::CURRENT_SPEECH_MODELS,
                &speech_scope,
                ModelOperation::SynthesizeSpeech,
                &speech_model_evidence,
            ))
            .collect::<Result<Vec<_>, _>>()?,
        )?;
        let profile = build_verified_profile(
            ProfileId::new(PROVIDER_ID)?,
            VerifiedFidelity::Native,
            ApiStability::Stable,
            [
                (support_scope.clone(), api_evidence),
                (speech_scope.clone(), speech_evidence),
            ],
            catalog,
        )?;
        let scope = provider_scope(&support_scope);
        let speech_scope = provider_scope(&speech_scope);
        Ok(Self {
            profile: Arc::new(profile),
            scope,
            speech_scope,
        })
    }

    pub fn custom() -> Result<Self, DeepgramProfileError> {
        let provider = ProviderId::new(PROVIDER_ID)?;
        let platform = PlatformId::new("custom-deepgram")?;
        let support_scope = support::scope(
            provider.clone(),
            platform.clone(),
            ModelFamily::Transcription,
            PROTOCOL_ID,
            API_MODE_ID,
        )?;
        let speech_scope = support::scope(
            provider.clone(),
            platform.clone(),
            ModelFamily::Speech,
            SPEECH_PROTOCOL_ID,
            SPEECH_API_MODE_ID,
        )?;
        let profile = ProviderProfile::generic_many(
            ProfileId::new("deepgram-custom")?,
            vec![
                GenericSupportClaim::new(support_scope.clone(), ApiStability::Experimental),
                GenericSupportClaim::new(speech_scope.clone(), ApiStability::Experimental),
            ],
        )?;
        let scope = provider_scope(&support_scope);
        let speech_scope = provider_scope(&speech_scope);
        Ok(Self {
            profile: Arc::new(profile),
            scope,
            speech_scope,
        })
    }

    pub fn provider_profile(&self) -> &ProviderProfile {
        &self.profile
    }

    pub(crate) fn scope(&self) -> Arc<ProviderScope> {
        self.scope.clone()
    }

    pub(crate) fn speech_scope(&self) -> Arc<ProviderScope> {
        self.speech_scope.clone()
    }

    #[cfg(feature = "streaming")]
    pub(crate) fn streaming_transcription_scope(
        &self,
    ) -> Result<Arc<ProviderScope>, DeepgramProfileError> {
        let mut scope = ProviderScope::new(self.scope.provider_id().clone())
            .with_protocol(siumai_core::ProtocolId::new(
                STREAMING_TRANSCRIPTION_PROTOCOL_ID,
            )?)
            .with_api_mode(siumai_core::ApiModeId::new(
                STREAMING_TRANSCRIPTION_API_MODE_ID,
            )?);
        if let Some(platform) = self.scope.platform() {
            scope = scope.with_platform(platform.clone());
        }
        Ok(Arc::new(scope))
    }

    #[cfg(feature = "streaming")]
    pub(crate) fn streaming_speech_scope(
        &self,
    ) -> Result<Arc<ProviderScope>, DeepgramProfileError> {
        let mut scope = ProviderScope::new(self.speech_scope.provider_id().clone())
            .with_protocol(siumai_core::ProtocolId::new(STREAMING_SPEECH_PROTOCOL_ID)?)
            .with_api_mode(siumai_core::ApiModeId::new(STREAMING_SPEECH_API_MODE_ID)?);
        if let Some(platform) = self.speech_scope.platform() {
            scope = scope.with_platform(platform.clone());
        }
        Ok(Arc::new(scope))
    }
}

fn evidence(source: &str, contract: &str) -> Result<VerificationEvidence, DeepgramProfileError> {
    let verified_at = verification_date(VERIFIED_ON)
        .map_err(|_| DeepgramProfileError::InvalidVerificationDate)?;
    protocol_evidence::<DeepgramProfileError>(source, verified_at, contract)
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DeepgramProfileError {
    #[error("invalid Deepgram profile identifier: {0}")]
    Identifier(#[from] siumai_core::InvalidId),
    #[error("invalid Deepgram support profile: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid Deepgram model catalog: {0}")]
    Catalog(#[from] siumai_core::CatalogError),
    #[error("Deepgram verification date is invalid")]
    InvalidVerificationDate,
}
