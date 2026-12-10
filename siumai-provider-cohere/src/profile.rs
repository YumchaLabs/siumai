use std::sync::Arc;

use siumai_core::{
    ApiStability, GenericSupportClaim, ModelCatalog, ModelFamily, ModelId, ModelLifecycle,
    ModelOperation, PlatformId, ProfileError, ProfileId, ProviderId, ProviderProfile,
    ProviderScope, SupportScope, VerificationEvidence, VerifiedFidelity,
};
use thiserror::Error;

use siumai_compat_core::support::{
    active_models, model_profile, protocol_evidence, provider_scope, scope as support_scope,
    verification_date, verified_profile as build_verified_profile,
};

pub const PROVIDER_ID: &str = "cohere";
pub const PLATFORM_ID: &str = "public-api";
pub const PROTOCOL_ID: &str = "cohere-native";
pub const API_MODE_ID: &str = "v2";
pub const TRANSCRIPTION_API_MODE_ID: &str = "v2-transcription";
pub const TRANSCRIPTION_SOURCE: &str =
    "https://docs.cohere.com/v2/reference/create-audio-transcription";
pub const CHAT_API_MODE_ID: &str = "v2-chat";
pub const VERIFIED_ON: &str = "2026-12-10";
pub const CHAT_SOURCE: &str = "https://docs.cohere.com/v2/reference/chat";
pub const DEPRECATIONS_SOURCE: &str = "https://docs.cohere.com/docs/deprecations";
pub const EMBED_SOURCE: &str = "https://docs.cohere.com/v2/reference/embed";
pub const RERANK_SOURCE: &str = "https://docs.cohere.com/v2/reference/rerank";
pub const MODEL_SOURCE: &str = "https://docs.cohere.com/docs/models";

/// Evidence-backed Cohere native v2 profile.
#[derive(Debug, Clone)]
pub struct CohereProfile {
    profile: Arc<ProviderProfile>,
    scope: Arc<ProviderScope>,
    language_scope: Arc<ProviderScope>,
    transcription_scope: Arc<ProviderScope>,
}

impl CohereProfile {
    pub fn current() -> Result<Self, CohereProfileError> {
        let (chat_scope, embedding_scope, rerank_scope, audio_scope) = family_scopes(PLATFORM_ID)?;
        let chat_evidence = evidence(CHAT_SOURCE, "cohere-chat-v2-2026-12")?;
        let deprecations_evidence =
            evidence(DEPRECATIONS_SOURCE, "cohere-model-deprecations-2026-12")?;
        let embedding_evidence = evidence(EMBED_SOURCE, "cohere-embed-v2-2026-12")?;
        let rerank_evidence = evidence(RERANK_SOURCE, "cohere-rerank-v2-2026-12")?;
        let audio_evidence = evidence(TRANSCRIPTION_SOURCE, "cohere-transcription-v2-2026-12")?;
        let model_evidence = evidence(MODEL_SOURCE, "cohere-model-catalog-2026-12")?;
        let catalog =
            ModelCatalog::new(
                crate::models::language::CURRENT
                    .iter()
                    .map(|model| {
                        model_profile::<CohereProfileError>(
                            model,
                            &chat_scope,
                            [ModelOperation::Generate, ModelOperation::Stream],
                            ModelLifecycle::Active,
                            model_evidence.clone(),
                        )
                    })
                    .chain(crate::models::language::DEPRECATED.iter().map(
                        |(model, replacement)| {
                            model_profile::<CohereProfileError>(
                                model,
                                &chat_scope,
                                [ModelOperation::Generate, ModelOperation::Stream],
                                ModelLifecycle::Deprecated {
                                    replacement: Some(ModelId::new(*replacement)?),
                                },
                                deprecations_evidence.clone(),
                            )
                        },
                    ))
                    .chain(
                        crate::models::language::RETIRED
                            .iter()
                            .map(|(model, replacement)| {
                                model_profile::<CohereProfileError>(
                                    model,
                                    &chat_scope,
                                    [ModelOperation::Generate, ModelOperation::Stream],
                                    ModelLifecycle::Retired {
                                        replacement: Some(ModelId::new(*replacement)?),
                                    },
                                    deprecations_evidence.clone(),
                                )
                            }),
                    )
                    .chain(active_models::<CohereProfileError>(
                        crate::models::CURRENT_TRANSCRIPTION_MODELS,
                        &audio_scope,
                        ModelOperation::Transcribe,
                        &audio_evidence,
                    ))
                    .chain(active_models::<CohereProfileError>(
                        crate::models::CURRENT_EMBEDDING_MODELS,
                        &embedding_scope,
                        ModelOperation::Embed,
                        &model_evidence,
                    ))
                    .chain(active_models(
                        crate::models::CURRENT_RERANK_MODELS,
                        &rerank_scope,
                        ModelOperation::Rerank,
                        &model_evidence,
                    ))
                    .collect::<Result<Vec<_>, _>>()?,
            )?;
        let scope = provider_scope(&embedding_scope);
        let language_scope = provider_scope(&chat_scope);
        let transcription_scope = provider_scope(&audio_scope);
        let profile = build_verified_profile(
            ProfileId::new(PROVIDER_ID)?,
            VerifiedFidelity::Native,
            ApiStability::Stable,
            [
                (chat_scope, chat_evidence),
                (embedding_scope, embedding_evidence),
                (rerank_scope, rerank_evidence),
                (audio_scope, audio_evidence),
            ],
            catalog,
        )?;
        Ok(Self {
            profile: Arc::new(profile),
            scope,
            language_scope,
            transcription_scope,
        })
    }

    pub fn custom() -> Result<Self, CohereProfileError> {
        let (chat_scope, embedding_scope, rerank_scope, audio_scope) =
            family_scopes("custom-cohere-v2")?;
        let scope = provider_scope(&embedding_scope);
        let language_scope = provider_scope(&chat_scope);
        let transcription_scope = provider_scope(&audio_scope);
        let claims = [chat_scope, embedding_scope, rerank_scope, audio_scope]
            .into_iter()
            .map(|scope| GenericSupportClaim::new(scope, ApiStability::Experimental))
            .collect();
        let profile = ProviderProfile::generic_many(ProfileId::new("cohere-custom")?, claims)?;
        Ok(Self {
            profile: Arc::new(profile),
            scope,
            language_scope,
            transcription_scope,
        })
    }

    pub fn provider_profile(&self) -> &ProviderProfile {
        &self.profile
    }

    pub(crate) fn scope(&self) -> Arc<ProviderScope> {
        self.scope.clone()
    }

    pub(crate) fn transcription_scope(&self) -> Arc<ProviderScope> {
        self.transcription_scope.clone()
    }

    pub(crate) fn language_scope(&self) -> Arc<ProviderScope> {
        self.language_scope.clone()
    }
}

fn evidence(source: &str, contract: &str) -> Result<VerificationEvidence, CohereProfileError> {
    let verified_at =
        verification_date(VERIFIED_ON).map_err(|_| CohereProfileError::InvalidVerificationDate)?;
    protocol_evidence::<CohereProfileError>(source, verified_at, contract)
}

fn family_scopes(
    platform: &str,
) -> Result<(SupportScope, SupportScope, SupportScope, SupportScope), CohereProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let platform = PlatformId::new(platform)?;
    let scope = |family, mode| {
        support_scope(
            provider.clone(),
            platform.clone(),
            family,
            PROTOCOL_ID,
            mode,
        )
    };
    Ok((
        scope(ModelFamily::Language, CHAT_API_MODE_ID)?,
        scope(ModelFamily::Embedding, API_MODE_ID)?,
        scope(ModelFamily::Rerank, API_MODE_ID)?,
        scope(ModelFamily::Transcription, TRANSCRIPTION_API_MODE_ID)?,
    ))
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CohereProfileError {
    #[error("invalid Cohere profile identifier: {0}")]
    Identifier(#[from] siumai_core::InvalidId),
    #[error("invalid Cohere support profile: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid Cohere model catalog: {0}")]
    Catalog(#[from] siumai_core::CatalogError),
    #[error("Cohere verification date is invalid")]
    InvalidVerificationDate,
}
