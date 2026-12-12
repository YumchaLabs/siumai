use std::collections::BTreeMap;
use std::sync::Arc;

use jiff::civil::Date;
use siumai_core::{
    ApiModeId, ApiStability, GenericSupportClaim, ModelCatalog, ModelFamily, ModelId,
    ModelLifecycle, ModelOperation, ModelProfile, OfficialSource, PlatformId, ProfileId,
    ProtocolContractId, ProtocolId, ProviderId, ProviderProfile, ProviderScope, ReplayDomain,
    ReplayDomainId, SupportScope, VerificationDate, VerificationEvidence, VerifiedFidelity,
    VerifiedSupportClaim,
};
use siumai_protocol_openai::chat_completions::PROTOCOL_ID as CHAT_COMPLETIONS_PROTOCOL;
use siumai_protocol_openai::embedding::{
    API_MODE_ID as EMBEDDING_MODE, PROTOCOL_ID as EMBEDDING_PROTOCOL,
};
use siumai_protocol_openai::image::{API_MODE_ID as IMAGE_MODE, PROTOCOL_ID as IMAGE_PROTOCOL};
use siumai_protocol_openai::responses::OPENAI_RESPONSES_PROTOCOL;
use siumai_protocol_openai::speech::{API_MODE_ID as SPEECH_MODE, PROTOCOL_ID as SPEECH_PROTOCOL};
use siumai_protocol_openai::transcription::{
    API_MODE_ID as TRANSCRIPTION_MODE, PROTOCOL_ID as TRANSCRIPTION_PROTOCOL,
};

use super::catalog::{
    GPT_5_1, GPT_5_2, GPT_5_2_PRO, GPT_5_4, GPT_5_4_MINI, GPT_5_4_NANO, GPT_5_4_PRO, GPT_5_5,
    GPT_5_5_PRO, GPT_5_6, GPT_5_6_LUNA, GPT_5_6_SOL, GPT_5_6_TERRA, GPT_6_1_SOL, GPT_6_1_TERRA,
    GPT_6_2_ASTRA, GPT_6_2_SOL, GPT_6_3_ASTRA, GPT_6_ASTRA, GPT_6_LUNA, GPT_6_SOL,
    OpenAiModelClass, classify_model, model_shutdown_advisory,
};
use super::embedding::{TEXT_EMBEDDING_3_LARGE, TEXT_EMBEDDING_3_SMALL, TEXT_EMBEDDING_ADA_002};
use super::image::{
    CHATGPT_IMAGE_LATEST, DALL_E_2, DALL_E_3, GPT_IMAGE_1, GPT_IMAGE_1_5, GPT_IMAGE_1_5_2025_12_16,
    GPT_IMAGE_1_MINI, GPT_IMAGE_2, GPT_IMAGE_2_5_FLARE, GPT_IMAGE_2_5_FLARE_2026_09_08,
    GPT_IMAGE_2_5_SUNBURST, GPT_IMAGE_2_5_SUNBURST_2026_09_08, GPT_IMAGE_2_6_FLARE,
    GPT_IMAGE_2_6_SUNBURST, GPT_IMAGE_2_2026_04_21,
};
use super::image_edit::API_MODE_ID as IMAGE_EDIT_API_MODE;
use super::mode::OpenAiApiMode;
use super::options::OpenAiReasoningEffort;
use super::provider::OpenAiConfigError;
use super::speech::{
    GPT_4O_MINI_TTS, GPT_4O_MINI_TTS_2025_03_20, GPT_4O_MINI_TTS_2025_12_15, TTS_1, TTS_1_1106,
    TTS_1_HD, TTS_1_HD_1106,
};
use super::transcription::{
    GPT_4O_MINI_TRANSCRIBE, GPT_4O_MINI_TRANSCRIBE_2025_03_20, GPT_4O_MINI_TRANSCRIBE_2025_12_15,
    GPT_4O_TRANSCRIBE, GPT_4O_TRANSCRIBE_DIARIZE, GPT_TRANSCRIBE, WHISPER_1,
};

pub(crate) const PROVIDER_ID: &str = "openai";
pub(crate) const PLATFORM_ID: &str = "openai-api";
const CUSTOM_PLATFORM_ID: &str = "custom-openai-api";

const MODEL_SOURCE: &str = "https://developers.openai.com/api/docs/models";
const ASTRA_SOURCE: &str = "https://developers.openai.com/api/docs/models/gpt-6.3-astra";
const DEPRECATIONS_SOURCE: &str = "https://developers.openai.com/api/docs/deprecations";
const RESPONSES_SOURCE: &str =
    "https://developers.openai.com/api/reference/resources/responses/methods/create";
const CHAT_COMPLETIONS_SOURCE: &str = "https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create";
const EMBEDDING_SOURCE: &str =
    "https://developers.openai.com/api/reference/resources/embeddings/methods/create";
const IMAGE_SOURCE: &str =
    "https://developers.openai.com/api/reference/resources/images/methods/generate";
const IMAGE_EDIT_SOURCE: &str =
    "https://developers.openai.com/api/reference/resources/images/methods/edit";
const SPEECH_SOURCE: &str = "https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create";
const TRANSCRIPTION_SOURCE: &str = "https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create";

const MODEL_CONTRACT: &str = "openai-model-hints-2026-12-12";
const RESPONSES_CONTRACT: &str = "openai-responses-2026-12-07";
const CHAT_COMPLETIONS_CONTRACT: &str = "openai-chat-completions-2026-12-07";
const EMBEDDING_CONTRACT: &str = "openai-embeddings-2026-12-07";
const IMAGE_CONTRACT: &str = "openai-image-generations-2026-12-07";
const SPEECH_CONTRACT: &str = "openai-audio-speech-2026-12-07";
const TRANSCRIPTION_CONTRACT: &str = "openai-audio-transcriptions-2026-12-07";

/// Documented model controls for an exact model ID on one OpenAI API mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct OpenAiLanguageCapabilities {
    pub reasoning_efforts: &'static [OpenAiReasoningEffort],
    pub fast: bool,
    pub pro: bool,
    pub ultrafast: bool,
    pub input_audio: bool,
    pub video_read: bool,
    pub persistent_reasoning: bool,
}

/// Evidence-backed OpenAI profile for the stable portable families and explicit language modes.
#[derive(Debug, Clone)]
pub struct OpenAiProfile {
    profile: Arc<ProviderProfile>,
    responses_provider_scope: Arc<ProviderScope>,
    chat_completions_provider_scope: Arc<ProviderScope>,
    family_provider_scopes: BTreeMap<ModelFamily, Arc<ProviderScope>>,
}

impl OpenAiProfile {
    /// Build the current provider-owned profile from dated official evidence.
    pub fn current() -> Result<Self, OpenAiConfigError> {
        let provider = ProviderId::new(PROVIDER_ID)?;
        let platform = PlatformId::new(PLATFORM_ID)?;
        let replay_domain = ReplayDomain::official(ReplayDomainId::new("official")?);

        let responses_protocol = ProtocolId::new(OPENAI_RESPONSES_PROTOCOL)?;
        let chat_completions_protocol = ProtocolId::new(CHAT_COMPLETIONS_PROTOCOL)?;
        let responses_mode = OpenAiApiMode::Responses.id()?;
        let chat_mode = OpenAiApiMode::ChatCompletions.id()?;
        let responses_scope = SupportScope::new(
            provider.clone(),
            platform.clone(),
            ModelFamily::Language,
            responses_protocol.clone(),
            responses_mode.clone(),
        );
        let chat_completions_scope = SupportScope::new(
            provider.clone(),
            platform.clone(),
            ModelFamily::Language,
            chat_completions_protocol.clone(),
            chat_mode.clone(),
        );
        let responses_provider_scope = Arc::new(
            ProviderScope::new(provider.clone())
                .with_platform(platform.clone())
                .with_protocol(responses_protocol)
                .with_api_mode(responses_mode)
                .with_replay_domain(replay_domain.clone()),
        );
        let chat_completions_provider_scope = Arc::new(
            ProviderScope::new(provider.clone())
                .with_platform(platform.clone())
                .with_protocol(chat_completions_protocol)
                .with_api_mode(chat_mode)
                .with_replay_domain(replay_domain.clone()),
        );

        let (embedding_scope, embedding_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::Embedding,
            EMBEDDING_PROTOCOL,
            EMBEDDING_MODE,
            &replay_domain,
        )?;
        let (image_scope, image_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::Image,
            IMAGE_PROTOCOL,
            IMAGE_MODE,
            &replay_domain,
        )?;
        let (image_edit_scope, image_edit_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::ImageEdit,
            IMAGE_PROTOCOL,
            IMAGE_EDIT_API_MODE,
            &replay_domain,
        )?;
        let (speech_scope, speech_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::Speech,
            SPEECH_PROTOCOL,
            SPEECH_MODE,
            &replay_domain,
        )?;
        let (transcription_scope, transcription_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::Transcription,
            TRANSCRIPTION_PROTOCOL,
            TRANSCRIPTION_MODE,
            &replay_domain,
        )?;

        let model_evidence = evidence(MODEL_SOURCE, MODEL_CONTRACT, 2026, 12, 12)?;
        let astra_evidence = evidence(ASTRA_SOURCE, MODEL_CONTRACT, 2026, 12, 12)?;
        // The current catalog lists the named GPT-5.6 tiers. Keep the existing
        // rolling alias under its original verification evidence.
        let legacy_alias_evidence = evidence(
            "https://developers.openai.com/api/docs/guides/latest-model",
            "openai-model-guidance-2026-08-04",
            2026,
            8,
            4,
        )?;
        let retirement_evidence = evidence(
            DEPRECATIONS_SOURCE,
            "openai-model-shutdowns-2026-12-12",
            2026,
            12,
            12,
        )?;
        let responses_evidence = evidence(RESPONSES_SOURCE, RESPONSES_CONTRACT, 2026, 12, 7)?;
        let chat_evidence = evidence(
            CHAT_COMPLETIONS_SOURCE,
            CHAT_COMPLETIONS_CONTRACT,
            2026,
            12,
            7,
        )?;
        let embedding_evidence = evidence(EMBEDDING_SOURCE, EMBEDDING_CONTRACT, 2026, 12, 7)?;
        let image_evidence = evidence(IMAGE_SOURCE, IMAGE_CONTRACT, 2026, 12, 7)?;
        let image_edit_evidence = evidence(
            IMAGE_EDIT_SOURCE,
            "openai-image-edits-2026-12-10",
            2026,
            12,
            10,
        )?;
        let speech_evidence = evidence(SPEECH_SOURCE, SPEECH_CONTRACT, 2026, 12, 7)?;
        let transcription_evidence =
            evidence(TRANSCRIPTION_SOURCE, TRANSCRIPTION_CONTRACT, 2026, 12, 7)?;
        let claims = vec![
            verified_claim(responses_scope.clone(), responses_evidence),
            verified_claim(chat_completions_scope.clone(), chat_evidence),
            verified_claim(embedding_scope.clone(), embedding_evidence.clone()),
            verified_claim(image_scope.clone(), image_evidence.clone()),
            verified_claim(image_edit_scope.clone(), image_edit_evidence.clone()),
            verified_claim(speech_scope.clone(), speech_evidence),
            verified_claim(transcription_scope.clone(), transcription_evidence.clone()),
        ];
        let mut models = Vec::new();
        for scope in [&responses_scope, &chat_completions_scope] {
            extend_models(
                &mut models,
                scope,
                &astra_evidence,
                [ModelOperation::Generate, ModelOperation::Stream],
                [(GPT_6_3_ASTRA, ModelLifecycle::Active)],
            )?;
            extend_models(
                &mut models,
                scope,
                &model_evidence,
                [ModelOperation::Generate, ModelOperation::Stream],
                language_models(),
            )?;
            extend_models(
                &mut models,
                scope,
                &legacy_alias_evidence,
                [ModelOperation::Generate, ModelOperation::Stream],
                [(GPT_5_6, ModelLifecycle::RollingAlias)],
            )?;
            extend_shutdown_models(
                &mut models,
                scope,
                &retirement_evidence,
                [ModelOperation::Generate, ModelOperation::Stream],
                [
                    "gpt-5",
                    "gpt-5-2025-08-07",
                    "gpt-5-mini",
                    "gpt-5-mini-2025-08-07",
                    "gpt-5-nano",
                    "gpt-5-nano-2025-08-07",
                    "o3",
                    "o3-2025-04-16",
                ],
            )?;
        }
        extend_models(
            &mut models,
            &responses_scope,
            &model_evidence,
            [ModelOperation::Generate],
            [GPT_5_2_PRO, GPT_5_4_PRO, GPT_5_5_PRO].map(|id| (id, ModelLifecycle::Active)),
        )?;
        extend_shutdown_models(
            &mut models,
            &responses_scope,
            &retirement_evidence,
            [ModelOperation::Generate, ModelOperation::Stream],
            ["gpt-5-pro", "gpt-5-pro-2025-10-06"],
        )?;
        extend_shutdown_models(
            &mut models,
            &responses_scope,
            &retirement_evidence,
            [ModelOperation::Generate],
            ["o3-pro", "o3-pro-2025-06-10"],
        )?;
        extend_models(
            &mut models,
            &embedding_scope,
            &embedding_evidence,
            [ModelOperation::Embed],
            embedding_models(),
        )?;
        extend_models(
            &mut models,
            &image_scope,
            &image_evidence,
            [ModelOperation::GenerateImage],
            [
                GPT_IMAGE_2_5_SUNBURST,
                GPT_IMAGE_2_5_SUNBURST_2026_09_08,
                GPT_IMAGE_2_5_FLARE,
                GPT_IMAGE_2_5_FLARE_2026_09_08,
                GPT_IMAGE_2_6_SUNBURST,
                GPT_IMAGE_2_6_FLARE,
            ]
            .map(|id| (id, ModelLifecycle::Active)),
        )?;
        extend_shutdown_models(
            &mut models,
            &image_scope,
            &retirement_evidence,
            [ModelOperation::GenerateImage],
            [
                GPT_IMAGE_1,
                GPT_IMAGE_1_MINI,
                GPT_IMAGE_1_5,
                GPT_IMAGE_1_5_2025_12_16,
                CHATGPT_IMAGE_LATEST,
                GPT_IMAGE_2,
                GPT_IMAGE_2_2026_04_21,
                DALL_E_2,
                DALL_E_3,
            ],
        )?;
        extend_models(
            &mut models,
            &image_edit_scope,
            &image_edit_evidence,
            [ModelOperation::EditImage],
            [
                GPT_IMAGE_2_5_SUNBURST,
                GPT_IMAGE_2_5_FLARE,
                GPT_IMAGE_2_6_SUNBURST,
                GPT_IMAGE_2_6_FLARE,
            ]
            .map(|id| (id, ModelLifecycle::Active)),
        )?;
        extend_shutdown_models(
            &mut models,
            &image_edit_scope,
            &retirement_evidence,
            [ModelOperation::EditImage],
            [
                GPT_IMAGE_1,
                GPT_IMAGE_1_MINI,
                GPT_IMAGE_1_5,
                GPT_IMAGE_2,
                DALL_E_2,
            ],
        )?;
        extend_shutdown_models(
            &mut models,
            &speech_scope,
            &retirement_evidence,
            [ModelOperation::SynthesizeSpeech],
            [
                GPT_4O_MINI_TTS,
                GPT_4O_MINI_TTS_2025_03_20,
                GPT_4O_MINI_TTS_2025_12_15,
                TTS_1,
                TTS_1_HD,
            ],
        )?;
        // The current shutdown notice does not independently name these legacy snapshots.
        let legacy_speech_evidence = evidence(
            "https://developers.openai.com/api/docs/guides/text-to-speech",
            "openai-audio-speech-2026-08-15",
            2026,
            8,
            15,
        )?;
        extend_models(
            &mut models,
            &speech_scope,
            &legacy_speech_evidence,
            [ModelOperation::SynthesizeSpeech],
            [TTS_1_1106, TTS_1_HD_1106].map(|id| (id, ModelLifecycle::Active)),
        )?;
        extend_models(
            &mut models,
            &transcription_scope,
            &transcription_evidence,
            [ModelOperation::Transcribe],
            [(GPT_TRANSCRIBE, ModelLifecycle::Active)],
        )?;
        extend_shutdown_models(
            &mut models,
            &transcription_scope,
            &retirement_evidence,
            [ModelOperation::Transcribe],
            [
                WHISPER_1,
                GPT_4O_MINI_TRANSCRIBE,
                GPT_4O_MINI_TRANSCRIBE_2025_03_20,
                GPT_4O_MINI_TRANSCRIBE_2025_12_15,
                GPT_4O_TRANSCRIBE,
                GPT_4O_TRANSCRIBE_DIARIZE,
            ],
        )?;
        let profile = ProviderProfile::verified(
            ProfileId::new(PROVIDER_ID)?,
            claims,
            ModelCatalog::new(models)?,
        )?;

        Ok(Self {
            profile: Arc::new(profile),
            responses_provider_scope,
            chat_completions_provider_scope,
            family_provider_scopes: BTreeMap::from([
                (ModelFamily::Embedding, embedding_provider_scope),
                (ModelFamily::Image, image_provider_scope),
                (ModelFamily::ImageEdit, image_edit_provider_scope),
                (ModelFamily::Speech, speech_provider_scope),
                (ModelFamily::Transcription, transcription_provider_scope),
            ]),
        })
    }

    /// Build an unverified profile for a caller-supplied OpenAI-compatible endpoint.
    pub fn custom(replay_domain: ReplayDomain) -> Result<Self, OpenAiConfigError> {
        let provider = ProviderId::new(PROVIDER_ID)?;
        let platform = PlatformId::new(CUSTOM_PLATFORM_ID)?;
        let responses_protocol = ProtocolId::new(OPENAI_RESPONSES_PROTOCOL)?;
        let chat_completions_protocol = ProtocolId::new(CHAT_COMPLETIONS_PROTOCOL)?;
        let responses_mode = OpenAiApiMode::Responses.id()?;
        let chat_mode = OpenAiApiMode::ChatCompletions.id()?;
        let responses_scope = SupportScope::new(
            provider.clone(),
            platform.clone(),
            ModelFamily::Language,
            responses_protocol.clone(),
            responses_mode.clone(),
        );
        let chat_completions_scope = SupportScope::new(
            provider.clone(),
            platform.clone(),
            ModelFamily::Language,
            chat_completions_protocol.clone(),
            chat_mode.clone(),
        );
        let responses_provider_scope = Arc::new(
            ProviderScope::new(provider.clone())
                .with_platform(platform.clone())
                .with_protocol(responses_protocol)
                .with_api_mode(responses_mode)
                .with_replay_domain(replay_domain.clone()),
        );
        let chat_completions_provider_scope = Arc::new(
            ProviderScope::new(provider.clone())
                .with_platform(platform.clone())
                .with_protocol(chat_completions_protocol)
                .with_api_mode(chat_mode)
                .with_replay_domain(replay_domain.clone()),
        );

        let (embedding_scope, embedding_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::Embedding,
            EMBEDDING_PROTOCOL,
            EMBEDDING_MODE,
            &replay_domain,
        )?;
        let (image_scope, image_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::Image,
            IMAGE_PROTOCOL,
            IMAGE_MODE,
            &replay_domain,
        )?;
        let (image_edit_scope, image_edit_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::ImageEdit,
            IMAGE_PROTOCOL,
            IMAGE_EDIT_API_MODE,
            &replay_domain,
        )?;
        let (speech_scope, speech_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::Speech,
            SPEECH_PROTOCOL,
            SPEECH_MODE,
            &replay_domain,
        )?;
        let (transcription_scope, transcription_provider_scope) = family_scope_pair(
            &provider,
            &platform,
            ModelFamily::Transcription,
            TRANSCRIPTION_PROTOCOL,
            TRANSCRIPTION_MODE,
            &replay_domain,
        )?;
        let mut claims = vec![
            GenericSupportClaim::new(responses_scope.clone(), ApiStability::Experimental),
            GenericSupportClaim::new(chat_completions_scope.clone(), ApiStability::Experimental),
        ];
        claims.extend(
            [
                embedding_scope,
                image_scope,
                image_edit_scope,
                speech_scope,
                transcription_scope,
            ]
            .into_iter()
            .map(|scope| GenericSupportClaim::new(scope, ApiStability::Experimental)),
        );
        let profile = ProviderProfile::generic_many(ProfileId::new("openai-custom")?, claims)?;

        Ok(Self {
            profile: Arc::new(profile),
            responses_provider_scope,
            chat_completions_provider_scope,
            family_provider_scopes: BTreeMap::from([
                (ModelFamily::Embedding, embedding_provider_scope),
                (ModelFamily::Image, image_provider_scope),
                (ModelFamily::ImageEdit, image_edit_provider_scope),
                (ModelFamily::Speech, speech_provider_scope),
                (ModelFamily::Transcription, transcription_provider_scope),
            ]),
        })
    }

    pub fn provider_profile(&self) -> &ProviderProfile {
        &self.profile
    }

    /// Capabilities covered by the provider's model-specific evidence for this API mode.
    /// OpenAI documents native direct audio, `video_read`, and Persistent Reasoning on Responses.
    /// This release exposes direct audio input through the configured Responses model.
    pub fn language_capabilities(
        &self,
        mode: OpenAiApiMode,
        model: &str,
    ) -> Option<OpenAiLanguageCapabilities> {
        let official = self.provider_scope(mode).platform()?.as_str() == PLATFORM_ID;
        if !official || classify_model(model) != OpenAiModelClass::Gpt63Astra {
            return None;
        }
        let responses = mode == OpenAiApiMode::Responses;
        use OpenAiReasoningEffort::{High, Low, Max, Medium, Xhigh};
        Some(OpenAiLanguageCapabilities {
            reasoning_efforts: &[Low, Medium, High, Xhigh, Max],
            fast: true,
            pro: false,
            ultrafast: false,
            input_audio: responses,
            video_read: responses,
            persistent_reasoning: responses,
        })
    }

    pub(crate) fn with_replay_domain(mut self, replay_domain: ReplayDomain) -> Self {
        self.responses_provider_scope = Arc::new(
            self.responses_provider_scope
                .as_ref()
                .clone()
                .with_replay_domain(replay_domain.clone()),
        );
        self.chat_completions_provider_scope = Arc::new(
            self.chat_completions_provider_scope
                .as_ref()
                .clone()
                .with_replay_domain(replay_domain.clone()),
        );
        for scope in self.family_provider_scopes.values_mut() {
            *scope = Arc::new(
                scope
                    .as_ref()
                    .clone()
                    .with_replay_domain(replay_domain.clone()),
            );
        }
        self
    }

    pub(crate) fn provider_scope(&self, mode: OpenAiApiMode) -> &Arc<ProviderScope> {
        match mode {
            OpenAiApiMode::Responses => &self.responses_provider_scope,
            OpenAiApiMode::ChatCompletions => &self.chat_completions_provider_scope,
        }
    }

    pub(crate) fn family_provider_scope(&self, family: ModelFamily) -> Option<&Arc<ProviderScope>> {
        self.family_provider_scopes.get(&family)
    }
}

fn family_scope_pair(
    provider: &ProviderId,
    platform: &PlatformId,
    family: ModelFamily,
    protocol: &str,
    api_mode: &str,
    replay_domain: &ReplayDomain,
) -> Result<(SupportScope, Arc<ProviderScope>), OpenAiConfigError> {
    let protocol = ProtocolId::new(protocol)?;
    let api_mode = ApiModeId::new(api_mode)?;
    Ok((
        SupportScope::new(
            provider.clone(),
            platform.clone(),
            family,
            protocol.clone(),
            api_mode.clone(),
        ),
        Arc::new(
            ProviderScope::new(provider.clone())
                .with_platform(platform.clone())
                .with_protocol(protocol)
                .with_api_mode(api_mode)
                .with_replay_domain(replay_domain.clone()),
        ),
    ))
}

fn evidence(
    source: &str,
    contract: &str,
    year: i16,
    month: i8,
    day: i8,
) -> Result<VerificationEvidence, OpenAiConfigError> {
    let verified_at = Date::new(year, month, day)
        .ok()
        .map(VerificationDate::new)
        .ok_or(OpenAiConfigError::InvalidVerificationDate)?;
    Ok(VerificationEvidence::new(
        OfficialSource::new(source)?,
        verified_at,
        ProtocolContractId::new(contract)?,
    ))
}

fn verified_claim(scope: SupportScope, evidence: VerificationEvidence) -> VerifiedSupportClaim {
    VerifiedSupportClaim::new(
        scope,
        VerifiedFidelity::Native,
        ApiStability::Stable,
        evidence,
    )
}

fn extend_models<const N: usize>(
    models: &mut Vec<ModelProfile>,
    scope: &SupportScope,
    evidence: &VerificationEvidence,
    operations: [ModelOperation; N],
    hints: impl IntoIterator<Item = (&'static str, ModelLifecycle)>,
) -> Result<(), OpenAiConfigError> {
    for (model, lifecycle) in hints {
        models.push(ModelProfile::new(
            ModelId::new(model)?,
            scope.clone(),
            operations,
            lifecycle,
            evidence.clone(),
        )?);
    }
    Ok(())
}

fn extend_shutdown_models<const N: usize>(
    models: &mut Vec<ModelProfile>,
    scope: &SupportScope,
    evidence: &VerificationEvidence,
    operations: [ModelOperation; N],
    ids: impl IntoIterator<Item = &'static str>,
) -> Result<(), OpenAiConfigError> {
    for id in ids {
        let advice =
            model_shutdown_advisory(id).ok_or(OpenAiConfigError::InvalidVerificationDate)?;
        // The core catalog requires replacements in the same API mode. Speech
        // migrations use Realtime and are available via model_shutdown_advisory.
        let replacement = if scope.family() == ModelFamily::Speech {
            None
        } else {
            advice
                .replacements
                .first()
                .copied()
                .map(ModelId::new)
                .transpose()?
        };
        let lifecycle = if advice.shutdown_date <= evidence.verified_at().value() {
            ModelLifecycle::Retired { replacement }
        } else {
            ModelLifecycle::Deprecated { replacement }
        };
        extend_models(models, scope, evidence, operations, [(id, lifecycle)])?;
    }
    Ok(())
}

fn language_models() -> impl IntoIterator<Item = (&'static str, ModelLifecycle)> {
    [
        (GPT_6_2_ASTRA, ModelLifecycle::Active),
        (GPT_6_2_SOL, ModelLifecycle::Active),
        (GPT_6_ASTRA, ModelLifecycle::Active),
        (GPT_6_1_SOL, ModelLifecycle::Active),
        (GPT_6_1_TERRA, ModelLifecycle::Active),
        (GPT_6_SOL, ModelLifecycle::Active),
        (GPT_6_LUNA, ModelLifecycle::Active),
        (GPT_5_1, ModelLifecycle::Active),
        (GPT_5_2, ModelLifecycle::Active),
        (GPT_5_4, ModelLifecycle::Active),
        (GPT_5_4_MINI, ModelLifecycle::Active),
        (GPT_5_4_NANO, ModelLifecycle::Active),
        (GPT_5_5, ModelLifecycle::Active),
        (GPT_5_6_SOL, ModelLifecycle::Active),
        (GPT_5_6_TERRA, ModelLifecycle::Active),
        (GPT_5_6_LUNA, ModelLifecycle::Active),
    ]
}

fn embedding_models() -> impl IntoIterator<Item = (&'static str, ModelLifecycle)> {
    [
        (TEXT_EMBEDDING_3_SMALL, ModelLifecycle::Active),
        (TEXT_EMBEDDING_3_LARGE, ModelLifecycle::Active),
        (TEXT_EMBEDDING_ADA_002, ModelLifecycle::Active),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_has_all_portable_claims_and_open_catalog_rows() {
        let profile = OpenAiProfile::current().unwrap();
        let claims = profile.provider_profile().verified_claims().unwrap();

        assert_eq!(claims.len(), 7);
        assert!(claims.iter().all(|claim| {
            claim.fidelity() == VerifiedFidelity::Native
                && claim.stability() == ApiStability::Stable
        }));
        let catalog = profile.provider_profile().catalog().unwrap();
        for claim in claims
            .iter()
            .filter(|claim| claim.scope().family() == ModelFamily::Language)
        {
            for id in [
                GPT_6_2_ASTRA,
                GPT_6_2_SOL,
                GPT_6_1_TERRA,
                GPT_6_SOL,
                GPT_5_6_SOL,
            ] {
                let row = catalog
                    .get(claim.scope(), &ModelId::new(id).unwrap())
                    .unwrap();
                assert_eq!(
                    row.evidence().verified_at().value(),
                    Date::new(2026, 12, 12).ok().unwrap()
                );
                assert!(row.operations().contains(&ModelOperation::Stream));
            }
            assert!(
                catalog
                    .get(claim.scope(), &ModelId::new("gpt-6.3-future").unwrap())
                    .is_none()
            );
        }
    }

    #[test]
    fn astra_capabilities_and_retirements_follow_api_mode_and_evidence() {
        let profile = OpenAiProfile::current().unwrap();
        let catalog = profile.provider_profile().catalog().unwrap();
        let mut astra = 0;
        for row in catalog
            .iter()
            .filter(|row| row.model().as_str() == GPT_6_3_ASTRA)
        {
            astra += 1;
            assert_eq!(row.scope().platform().as_str(), PLATFORM_ID);
            assert_eq!(
                row.evidence().verified_at().value(),
                Date::new(2026, 12, 12).unwrap()
            );
            assert_eq!(*row.lifecycle(), ModelLifecycle::Active);
            assert_eq!(
                *row.operations(),
                [ModelOperation::Generate, ModelOperation::Stream]
                    .into_iter()
                    .collect()
            );
        }
        assert_eq!(astra, 2);
        assert!(model_shutdown_advisory(GPT_6_3_ASTRA).is_none());

        for mode in [OpenAiApiMode::Responses, OpenAiApiMode::ChatCompletions] {
            let capabilities = profile.language_capabilities(mode, GPT_6_3_ASTRA).unwrap();
            assert_eq!(
                capabilities.reasoning_efforts,
                &[
                    OpenAiReasoningEffort::Low,
                    OpenAiReasoningEffort::Medium,
                    OpenAiReasoningEffort::High,
                    OpenAiReasoningEffort::Xhigh,
                    OpenAiReasoningEffort::Max,
                ]
            );
            assert!(capabilities.fast && !capabilities.pro && !capabilities.ultrafast);
            let responses = mode == OpenAiApiMode::Responses;
            assert_eq!(capabilities.input_audio, responses);
            assert_eq!(capabilities.video_read, responses);
            assert_eq!(capabilities.persistent_reasoning, responses);
            assert!(
                profile
                    .language_capabilities(mode, "gpt-6.3-astra-future")
                    .is_none()
            );
        }

        for (id, replacement) in [
            ("gpt-5", GPT_6_2_SOL),
            ("gpt-5-pro", GPT_6_2_SOL),
            ("gpt-5-mini", GPT_6_1_TERRA),
            ("gpt-5-nano", GPT_6_LUNA),
            ("o3", GPT_6_2_SOL),
            ("o3-pro", GPT_6_2_SOL),
        ] {
            let advisory = model_shutdown_advisory(id).unwrap();
            assert_eq!(advisory.shutdown_date, Date::new(2026, 12, 11).unwrap());
            assert_eq!(advisory.replacements, &[replacement]);
            let rows = catalog
                .iter()
                .filter(|row| row.model().as_str() == id)
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), if id.ends_with("-pro") { 1 } else { 2 });
            for row in rows {
                assert_eq!(
                    *row.lifecycle(),
                    ModelLifecycle::Retired {
                        replacement: Some(ModelId::new(replacement).unwrap())
                    }
                );
            }
        }
    }

    #[test]
    fn custom_profile_has_generic_family_claims_without_a_catalog() {
        let profile = OpenAiProfile::custom(ReplayDomain::custom(
            ReplayDomainId::new("test-relay").unwrap(),
        ))
        .unwrap();

        assert!(profile.provider_profile().verified_claims().is_none());
        assert_eq!(
            profile.provider_profile().generic_claims().unwrap().len(),
            7
        );
        assert!(profile.provider_profile().catalog().is_none());
    }

    #[test]
    fn image_lifecycle_advisories_use_current_shutdowns_and_replacements() {
        let profile = OpenAiProfile::current().unwrap();
        let scope = profile
            .provider_profile()
            .verified_claims()
            .unwrap()
            .iter()
            .find(|claim| claim.scope().family() == ModelFamily::Image)
            .unwrap()
            .scope();
        let catalog = profile.provider_profile().catalog().unwrap();
        for model in [
            GPT_IMAGE_1_MINI,
            GPT_IMAGE_1_5,
            GPT_IMAGE_1_5_2025_12_16,
            CHATGPT_IMAGE_LATEST,
        ] {
            let row = catalog.get(scope, &ModelId::new(model).unwrap()).unwrap();
            assert_eq!(
                row.lifecycle(),
                &ModelLifecycle::Retired {
                    replacement: Some(ModelId::new(GPT_IMAGE_2_6_SUNBURST).unwrap()),
                }
            );
            assert_eq!(
                model_shutdown_advisory(model).unwrap().shutdown_date,
                Date::new(2026, 12, 1).ok().unwrap()
            );
        }
        for model in [GPT_IMAGE_2, GPT_IMAGE_2_2026_04_21] {
            assert_eq!(
                catalog
                    .get(scope, &ModelId::new(model).unwrap())
                    .unwrap()
                    .lifecycle(),
                &ModelLifecycle::Deprecated {
                    replacement: Some(ModelId::new(GPT_IMAGE_2_6_SUNBURST).unwrap())
                }
            );
            assert_eq!(
                model_shutdown_advisory(model).unwrap().shutdown_date,
                Date::new(2027, 2, 10).ok().unwrap()
            );
        }
        assert_eq!(
            catalog
                .get(scope, &ModelId::new(GPT_IMAGE_1).unwrap())
                .unwrap()
                .lifecycle(),
            &ModelLifecycle::Retired {
                replacement: Some(ModelId::new(GPT_IMAGE_2_5_SUNBURST).unwrap())
            }
        );
    }

    #[test]
    fn speech_migration_advice_preserves_the_endpoint_boundary() {
        let advice = model_shutdown_advisory(GPT_4O_MINI_TTS).unwrap();
        assert_eq!(advice.shutdown_date, Date::new(2027, 1, 6).ok().unwrap());
        assert_eq!(
            advice.replacements,
            &[super::super::catalog::GPT_REALTIME_2_1_MINI]
        );
        let profile = OpenAiProfile::current().unwrap();
        let scope = profile
            .provider_profile()
            .verified_claims()
            .unwrap()
            .iter()
            .find(|claim| claim.scope().family() == ModelFamily::Speech)
            .unwrap()
            .scope();
        assert_eq!(
            profile
                .provider_profile()
                .catalog()
                .unwrap()
                .get(scope, &ModelId::new(GPT_4O_MINI_TTS).unwrap())
                .unwrap()
                .lifecycle(),
            &ModelLifecycle::Deprecated { replacement: None }
        );
    }
}
