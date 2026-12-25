use std::fmt;
use std::sync::Arc;

use siumai_core::{
    ApiStability, GenericSupportClaim, ModelCatalog, ModelFamily, ModelId, ModelLifecycle,
    ModelOperation, PlatformId, ProfileId, ProviderId, ProviderProfile, ProviderScope,
    SpeechLimits, SupportScope, VerificationEvidence, VerifiedFidelity,
};
use siumai_transport::{EndpointConfig, OfficialOrigin};

use siumai_compat_core::support::{
    self, active_models, model_profile, protocol_evidence, provider_scope, verification_date,
    verified_profile as build_verified_profile,
};

use super::models;
use super::provider::ElevenLabsConfigError;

pub const PROVIDER_ID: &str = "elevenlabs";
pub const PROTOCOL_ID: &str = "elevenlabs-native";
pub const API_MODE_ID: &str = "text-to-speech";
pub const TRANSCRIPTION_PROTOCOL_ID: &str = "elevenlabs-speech-to-text";
pub const TRANSCRIPTION_API_MODE_ID: &str = "batch-transcription";
#[cfg(feature = "streaming")]
pub const STREAMING_SPEECH_PROTOCOL_ID: &str = "elevenlabs-stream-input";
#[cfg(feature = "streaming")]
pub const STREAMING_SPEECH_API_MODE_ID: &str = "stream-speech";
#[cfg(feature = "streaming")]
pub const STREAMING_TRANSCRIPTION_PROTOCOL_ID: &str = "elevenlabs-scribe-realtime";
#[cfg(feature = "streaming")]
pub const STREAMING_TRANSCRIPTION_API_MODE_ID: &str = "realtime-transcription";
pub const VERIFIED_ON: &str = "2026-12-10";
pub const OFFICIAL_SOURCE: &str = "https://elevenlabs.io/docs/api-reference/text-to-speech/convert";
pub const MODEL_SOURCE: &str = "https://elevenlabs.io/docs/overview/models";
const V4_SOURCE: &str =
    "https://elevenlabs.io/docs/eleven-api/guides/how-to/text-to-speech/migrate-from-openai";
pub const TRANSCRIPTION_SOURCE: &str =
    "https://elevenlabs.io/docs/api-reference/speech-to-text/convert";

/// Immutable endpoint and evidence profile for one ElevenLabs runtime.
#[derive(Clone)]
pub struct ElevenLabsProfile {
    profile: Arc<ProviderProfile>,
    scope: Arc<ProviderScope>,
    transcription_scope: Arc<ProviderScope>,
    endpoint: EndpointConfig,
}

impl ElevenLabsProfile {
    pub fn official() -> Result<Self, ElevenLabsConfigError> {
        let support_scope = support::scope(
            ProviderId::new(PROVIDER_ID)?,
            PlatformId::new("public-api")?,
            ModelFamily::Speech,
            PROTOCOL_ID,
            API_MODE_ID,
        )?;
        let transcription_support_scope = support::scope(
            support_scope.provider().clone(),
            support_scope.platform().clone(),
            ModelFamily::Transcription,
            TRANSCRIPTION_PROTOCOL_ID,
            TRANSCRIPTION_API_MODE_ID,
        )?;
        let endpoint_evidence = evidence(OFFICIAL_SOURCE, "elevenlabs-text-to-speech-2026-12")?;
        let model_evidence = evidence(MODEL_SOURCE, "elevenlabs-speech-models-2026-12")?;
        let transcription_evidence = evidence(
            TRANSCRIPTION_SOURCE,
            "elevenlabs-batch-transcription-2026-12",
        )?;
        let v4_evidence = evidence(V4_SOURCE, "elevenlabs-v4-single-voice-2026-12")?;
        let v4 = active_models(
            &[models::ELEVEN_V4],
            &support_scope,
            ModelOperation::SynthesizeSpeech,
            &v4_evidence,
        );
        let catalog = ModelCatalog::new(
            models::VERIFIED
                .iter()
                .copied()
                .filter(|id| *id != models::ELEVEN_V4)
                .map(|id| {
                    let lifecycle = match id {
                        models::ELEVEN_TURBO_V2_5 => ModelLifecycle::Deprecated {
                            replacement: Some(ModelId::new(models::ELEVEN_FLASH_V2_5)?),
                        },
                        models::ELEVEN_TURBO_V2 => ModelLifecycle::Deprecated {
                            replacement: Some(ModelId::new(models::ELEVEN_FLASH_V2)?),
                        },
                        _ => ModelLifecycle::Active,
                    };
                    model_profile(
                        id,
                        &support_scope,
                        [ModelOperation::SynthesizeSpeech],
                        lifecycle,
                        model_evidence.clone(),
                    )
                })
                .chain(v4)
                .chain(models::VERIFIED_TRANSCRIPTION.iter().map(|&id| {
                    let lifecycle = if id == models::SCRIBE_V1 {
                        ModelLifecycle::Deprecated {
                            replacement: Some(ModelId::new(models::SCRIBE_V2)?),
                        }
                    } else {
                        ModelLifecycle::Active
                    };
                    model_profile(
                        id,
                        &transcription_support_scope,
                        [ModelOperation::Transcribe],
                        lifecycle,
                        model_evidence.clone(),
                    )
                }))
                .collect::<Result<Vec<_>, ElevenLabsConfigError>>()?,
        )?;
        let profile = build_verified_profile(
            ProfileId::new(PROVIDER_ID)?,
            VerifiedFidelity::Native,
            ApiStability::Stable,
            [
                (support_scope.clone(), endpoint_evidence),
                (transcription_support_scope.clone(), transcription_evidence),
            ],
            catalog,
        )?;
        let endpoint = EndpointConfig::official(
            "https://api.elevenlabs.io",
            OfficialOrigin::new("https://api.elevenlabs.io")?,
        )?;
        Self::from_parts(
            profile,
            support_scope,
            transcription_support_scope,
            endpoint,
        )
    }

    pub fn public_custom(base_url: impl AsRef<str>) -> Result<Self, ElevenLabsConfigError> {
        Self::generic(base_url, false)
    }

    pub fn local_explicit(base_url: impl AsRef<str>) -> Result<Self, ElevenLabsConfigError> {
        Self::generic(base_url, true)
    }

    fn generic(base_url: impl AsRef<str>, local: bool) -> Result<Self, ElevenLabsConfigError> {
        let provider = ProviderId::new(PROVIDER_ID)?;
        let platform = PlatformId::new(if local { "local" } else { "custom-endpoint" })?;
        let support_scope = support::scope(
            provider.clone(),
            platform.clone(),
            ModelFamily::Speech,
            PROTOCOL_ID,
            API_MODE_ID,
        )?;
        let transcription_support_scope = support::scope(
            provider,
            platform,
            ModelFamily::Transcription,
            TRANSCRIPTION_PROTOCOL_ID,
            TRANSCRIPTION_API_MODE_ID,
        )?;
        let profile = ProviderProfile::generic_many(
            ProfileId::new(if local {
                "elevenlabs-local"
            } else {
                "elevenlabs-custom"
            })?,
            vec![
                GenericSupportClaim::new(support_scope.clone(), ApiStability::Experimental),
                GenericSupportClaim::new(
                    transcription_support_scope.clone(),
                    ApiStability::Experimental,
                ),
            ],
        )?;
        let endpoint = if local {
            EndpointConfig::local_explicit(base_url)
        } else {
            EndpointConfig::public_custom(base_url)
        }?;
        Self::from_parts(
            profile,
            support_scope,
            transcription_support_scope,
            endpoint,
        )
    }

    fn from_parts(
        profile: ProviderProfile,
        support_scope: SupportScope,
        transcription_support_scope: SupportScope,
        endpoint: EndpointConfig,
    ) -> Result<Self, ElevenLabsConfigError> {
        if support_scope.family() != ModelFamily::Speech
            || support_scope.protocol().as_str() != PROTOCOL_ID
            || support_scope.api_mode().as_str() != API_MODE_ID
        {
            return Err(ElevenLabsConfigError::IncompatibleSupportScope);
        }
        if transcription_support_scope.family() != ModelFamily::Transcription
            || transcription_support_scope.protocol().as_str() != TRANSCRIPTION_PROTOCOL_ID
            || transcription_support_scope.api_mode().as_str() != TRANSCRIPTION_API_MODE_ID
        {
            return Err(ElevenLabsConfigError::IncompatibleSupportScope);
        }
        Ok(Self {
            profile: Arc::new(profile),
            scope: provider_scope(&support_scope),
            transcription_scope: provider_scope(&transcription_support_scope),
            endpoint,
        })
    }

    pub fn provider_profile(&self) -> &ProviderProfile {
        &self.profile
    }

    pub fn scope(&self) -> &ProviderScope {
        self.scope.as_ref()
    }

    pub(crate) fn scope_arc(&self) -> Arc<ProviderScope> {
        self.scope.clone()
    }

    pub(crate) fn transcription_scope_arc(&self) -> Arc<ProviderScope> {
        self.transcription_scope.clone()
    }

    #[cfg(feature = "streaming")]
    pub(crate) fn streaming_speech_scope_arc(
        &self,
    ) -> Result<Arc<ProviderScope>, ElevenLabsConfigError> {
        let mut scope = ProviderScope::new(self.scope.provider_id().clone())
            .with_protocol(siumai_core::ProtocolId::new(STREAMING_SPEECH_PROTOCOL_ID)?)
            .with_api_mode(siumai_core::ApiModeId::new(STREAMING_SPEECH_API_MODE_ID)?);
        if let Some(platform) = self.scope.platform() {
            scope = scope.with_platform(platform.clone());
        }
        Ok(Arc::new(scope))
    }

    #[cfg(feature = "streaming")]
    pub(crate) fn streaming_transcription_scope_arc(
        &self,
    ) -> Result<Arc<ProviderScope>, ElevenLabsConfigError> {
        let mut scope = ProviderScope::new(self.transcription_scope.provider_id().clone())
            .with_protocol(siumai_core::ProtocolId::new(
                STREAMING_TRANSCRIPTION_PROTOCOL_ID,
            )?)
            .with_api_mode(siumai_core::ApiModeId::new(
                STREAMING_TRANSCRIPTION_API_MODE_ID,
            )?);
        if let Some(platform) = self.transcription_scope.platform() {
            scope = scope.with_platform(platform.clone());
        }
        Ok(Arc::new(scope))
    }

    pub fn limits_for(&self, model: &ModelId) -> SpeechLimits {
        SpeechLimits {
            max_text_bytes: None,
            max_text_chars: models::max_text_chars(model.as_str()),
        }
    }

    pub(crate) fn endpoint(&self) -> &EndpointConfig {
        &self.endpoint
    }
}

impl fmt::Debug for ElevenLabsProfile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ElevenLabsProfile")
            .field("profile_id", self.profile.id())
            .field("scope", &self.scope)
            .field("transcription_scope", &self.transcription_scope)
            .field("endpoint", &self.endpoint)
            .finish()
    }
}

fn evidence(source: &str, contract: &str) -> Result<VerificationEvidence, ElevenLabsConfigError> {
    protocol_evidence(source, verification_date(VERIFIED_ON)?, contract)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_advisories_follow_the_supported_audio_api_modes() {
        use crate::elevenlabs::{ElevenLabsCredential, ElevenLabsProvider};
        use siumai_core::Model;

        let profile = ElevenLabsProfile::official().unwrap();
        let catalog = profile.provider_profile().catalog().unwrap();
        for (id, family) in [
            (models::ELEVEN_V4, ModelFamily::Speech),
            (models::ELEVEN_V3, ModelFamily::Speech),
            (models::ELEVEN_MULTILINGUAL_V2, ModelFamily::Speech),
            (models::ELEVEN_FLASH_V2_5, ModelFamily::Speech),
            (models::SCRIBE_V2, ModelFamily::Transcription),
        ] {
            let row = catalog
                .iter()
                .find(|row| row.model().as_str() == id)
                .unwrap();
            assert_eq!(row.scope().family(), family);
            assert_eq!(
                row.evidence().verified_at().value().to_string(),
                "2026-12-10"
            );
            assert_eq!(row.lifecycle(), &ModelLifecycle::Active);
        }
        for id in [
            models::ELEVEN_V4_TURBO,
            models::ELEVEN_V3_CONVERSATIONAL,
            models::SCRIBE_V2_REALTIME,
            models::MUSIC_V2_5,
            models::ELEVEN_TEXT_TO_SOUND_V3,
        ] {
            assert!(catalog.iter().all(|row| row.model().as_str() != id));
        }
        let provider =
            ElevenLabsProvider::builder(profile, ElevenLabsCredential::api_key("test-key"))
                .build()
                .unwrap();
        assert_eq!(
            provider
                .speech("future-speech")
                .unwrap()
                .model_id()
                .as_str(),
            "future-speech"
        );
        assert_eq!(
            provider
                .transcription("future-batch")
                .unwrap()
                .model_id()
                .as_str(),
            "future-batch"
        );
    }

    #[test]
    fn official_profile_is_native_verified_and_future_models_stay_open() {
        let profile = ElevenLabsProfile::official().unwrap();
        let claims = profile
            .provider_profile()
            .verified_claims()
            .expect("official profile is verified");
        assert_eq!(claims.len(), 2);
        assert_eq!(claims[0].fidelity(), VerifiedFidelity::Native);
        assert_eq!(claims[0].evidence().source().as_str(), OFFICIAL_SOURCE);
        assert_eq!(
            profile
                .limits_for(&ModelId::new(models::ELEVEN_V3).unwrap())
                .max_text_chars,
            Some(5_000)
        );
        assert_eq!(
            profile
                .limits_for(&ModelId::new("eleven-future").unwrap())
                .max_text_chars,
            None
        );
    }
}
