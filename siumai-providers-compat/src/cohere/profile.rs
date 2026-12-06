use std::sync::Arc;

use siumai_core::{
    ApiStability, GenericSupportClaim, ModelCatalog, ModelFamily, ModelOperation, PlatformId,
    ProfileError, ProfileId, ProviderId, ProviderProfile, ProviderScope, SupportScope,
    VerificationEvidence, VerifiedFidelity,
};
use thiserror::Error;

use crate::internal::support::{
    active_models, protocol_evidence, provider_scope, scope as support_scope, verification_date,
    verified_profile as build_verified_profile,
};

pub const PROVIDER_ID: &str = "cohere";
pub const PLATFORM_ID: &str = "public-api";
pub const PROTOCOL_ID: &str = "cohere-native";
pub const API_MODE_ID: &str = "v2";
pub const VERIFIED_ON: &str = "2026-08-06";
pub const EMBED_SOURCE: &str = "https://docs.cohere.com/v2/reference/embed";
pub const RERANK_SOURCE: &str = "https://docs.cohere.com/v2/reference/rerank";
pub const MODEL_SOURCE: &str = "https://docs.cohere.com/docs/models";

/// Evidence-backed Cohere v2 embedding and rerank profile.
#[derive(Debug, Clone)]
pub struct CohereProfile {
    profile: Arc<ProviderProfile>,
    scope: Arc<ProviderScope>,
}

impl CohereProfile {
    pub fn current() -> Result<Self, CohereProfileError> {
        let (embedding_scope, rerank_scope) = family_scopes(PLATFORM_ID)?;
        let embedding_evidence = evidence(EMBED_SOURCE, "cohere-embed-v2-2026-08")?;
        let rerank_evidence = evidence(RERANK_SOURCE, "cohere-rerank-v2-2026-08")?;
        let model_evidence = evidence(MODEL_SOURCE, "cohere-model-catalog-2026-08")?;
        let catalog = ModelCatalog::new(
            active_models::<CohereProfileError>(
                crate::cohere::models::CURRENT_EMBEDDING_MODELS,
                &embedding_scope,
                ModelOperation::Embed,
                &model_evidence,
            )
            .chain(active_models(
                crate::cohere::models::CURRENT_RERANK_MODELS,
                &rerank_scope,
                ModelOperation::Rerank,
                &model_evidence,
            ))
            .collect::<Result<Vec<_>, _>>()?,
        )?;
        let scope = provider_scope(&embedding_scope);
        let profile = build_verified_profile(
            ProfileId::new(PROVIDER_ID)?,
            VerifiedFidelity::Native,
            ApiStability::Stable,
            [
                (embedding_scope, embedding_evidence),
                (rerank_scope, rerank_evidence),
            ],
            catalog,
        )?;
        Ok(Self {
            profile: Arc::new(profile),
            scope,
        })
    }

    pub fn custom() -> Result<Self, CohereProfileError> {
        let (embedding_scope, rerank_scope) = family_scopes("custom-cohere-v2")?;
        let scope = provider_scope(&embedding_scope);
        let claims = [embedding_scope, rerank_scope]
            .into_iter()
            .map(|scope| GenericSupportClaim::new(scope, ApiStability::Experimental))
            .collect();
        let profile = ProviderProfile::generic_many(ProfileId::new("cohere-custom")?, claims)?;
        Ok(Self {
            profile: Arc::new(profile),
            scope,
        })
    }

    pub fn provider_profile(&self) -> &ProviderProfile {
        &self.profile
    }

    pub(crate) fn scope(&self) -> Arc<ProviderScope> {
        self.scope.clone()
    }
}

fn evidence(source: &str, contract: &str) -> Result<VerificationEvidence, CohereProfileError> {
    let verified_at =
        verification_date(VERIFIED_ON).map_err(|_| CohereProfileError::InvalidVerificationDate)?;
    protocol_evidence::<CohereProfileError>(source, verified_at, contract)
}

fn family_scopes(platform: &str) -> Result<(SupportScope, SupportScope), CohereProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let platform = PlatformId::new(platform)?;
    let scope = |family| {
        support_scope(
            provider.clone(),
            platform.clone(),
            family,
            PROTOCOL_ID,
            API_MODE_ID,
        )
    };
    Ok((scope(ModelFamily::Embedding)?, scope(ModelFamily::Rerank)?))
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
