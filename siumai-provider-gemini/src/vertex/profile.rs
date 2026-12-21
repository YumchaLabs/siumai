use std::sync::Arc;

use jiff::civil::Date;
use siumai_core::{
    ApiModeId, ApiStability, GenericSupportClaim, InvalidId, ModelCatalog, ModelFamily, ModelId,
    ModelLifecycle, ModelOperation, ModelProfile, OfficialSource, PlatformId, ProfileError,
    ProfileId, ProtocolContractId, ProtocolId, ProviderId, ProviderProfile, ProviderScope,
    ReplayDomain, SupportScope, UpstreamLifecycle, UpstreamMaturity, UpstreamSupportStatus,
    VerificationDate, VerificationEvidence, VerifiedFidelity, VerifiedSupportClaim,
};
use thiserror::Error;

use crate::models::{
    GEMINI_3_5_FLASH, GEMINI_3_5_FLASH_LITE, GEMINI_3_6_FLASH, GEMINI_3_7_FLASH, GEMINI_3_8_FLASH,
    GEMINI_4_ARGON, GEMINI_4_CARBON, GEMINI_4_HYDROGEN, GEMINI_4_NEON, GEMINI_HELIUM,
};
use crate::profile::{GENERATE_CONTENT_API_MODE_ID, GENERATE_CONTENT_PROTOCOL_ID};

/// Provider and typed option namespace for Gemini on Vertex AI.
pub const VERTEX_GEMINI_PROVIDER_ID: &str = "google-vertex-gemini";
const PLATFORM_ID: &str = "vertex-ai";
pub(super) const EXPRESS_PROFILE_ID: &str = "google-vertex-gemini-express";
const CUSTOM_PROFILE_ID: &str = "google-vertex-gemini-custom";
const PREDICT_PROTOCOL_ID: &str = "vertex-predict";
const LANGUAGE_SOURCE: &str = "https://docs.cloud.google.com/vertex-ai/docs/reference/rest/v1/projects.locations.publishers.models/generateContent";
const EXPRESS_SOURCE: &str = "https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/express-mode/api-reference";
const EMBEDDING_SOURCE: &str = "https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/text-embeddings-api";
const IMAGE_LIFECYCLE_SOURCE: &str =
    "https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EndpointMode {
    Standard,
    Express,
    Custom,
}

pub(super) struct VertexGeminiProfile {
    pub(super) support: ProviderProfile,
    pub(super) language: Arc<ProviderScope>,
    pub(super) predict: Option<PredictScopes>,
}

pub(super) struct PredictScopes {
    pub(super) video: Arc<ProviderScope>,
    pub(super) embedding: Arc<ProviderScope>,
    pub(super) image: Arc<ProviderScope>,
}

impl VertexGeminiProfile {
    pub(super) fn new(
        mode: EndpointMode,
        replay_domain: ReplayDomain,
    ) -> Result<Self, VertexGeminiProfileError> {
        let provider = ProviderId::new(VERTEX_GEMINI_PROVIDER_ID)?;
        let platform = PlatformId::new(PLATFORM_ID)?;
        let profile_id = ProfileId::new(match mode {
            EndpointMode::Standard => VERTEX_GEMINI_PROVIDER_ID,
            EndpointMode::Express => EXPRESS_PROFILE_ID,
            EndpointMode::Custom => CUSTOM_PROFILE_ID,
        })?;
        let mut scopes = Vec::new();
        let mut add_family =
            |family, protocol, api_mode, contract, source| -> Result<_, InvalidId> {
                let protocol = ProtocolId::new(protocol)?;
                let api_mode = ApiModeId::new(api_mode)?;
                scopes.push((
                    SupportScope::new(
                        provider.clone(),
                        platform.clone(),
                        family,
                        protocol.clone(),
                        api_mode.clone(),
                    ),
                    contract,
                    source,
                ));
                Ok(Arc::new(
                    ProviderScope::new(provider.clone())
                        .with_platform(platform.clone())
                        .with_protocol(protocol)
                        .with_api_mode(api_mode)
                        .with_replay_domain(replay_domain.clone()),
                ))
            };
        let (language_contract, language_source) = if mode == EndpointMode::Express {
            ("vertex-express-generate-content-v1", EXPRESS_SOURCE)
        } else {
            ("vertex-generate-content-v1", LANGUAGE_SOURCE)
        };
        let language = add_family(
            ModelFamily::Language,
            GENERATE_CONTENT_PROTOCOL_ID,
            GENERATE_CONTENT_API_MODE_ID,
            language_contract,
            language_source,
        )?;
        let predict = if mode == EndpointMode::Express {
            None
        } else {
            Some(PredictScopes {
                embedding: add_family(
                    ModelFamily::Embedding,
                    PREDICT_PROTOCOL_ID,
                    "text-embedding-predict",
                    "vertex-text-embedding-predict-v1",
                    EMBEDDING_SOURCE,
                )?,
                video: add_family(
                    ModelFamily::Video,
                    crate::veo::VEO_PROTOCOL_ID,
                    crate::veo::VERTEX_VEO_API_MODE_ID,
                    "vertex-veo-predict-long-running-v1",
                    "https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/veo/3-1-generate",
                )?,
                image: add_family(
                    ModelFamily::Image,
                    PREDICT_PROTOCOL_ID,
                    "imagen-predict",
                    "vertex-imagen-predict-v1",
                    IMAGE_LIFECYCLE_SOURCE,
                )?,
            })
        };
        let support = if mode == EndpointMode::Custom {
            ProviderProfile::generic_many(
                profile_id,
                scopes
                    .into_iter()
                    .map(|(scope, _, _)| GenericSupportClaim::new(scope, ApiStability::Stable))
                    .collect(),
            )?
        } else {
            let verified_at = VerificationDate::new(
                Date::new(2026, 12, 21)
                    .ok()
                    .ok_or(VertexGeminiProfileError::VerificationDate)?,
            );
            let maturity = if mode == EndpointMode::Express {
                UpstreamMaturity::Preview
            } else {
                UpstreamMaturity::Stable
            };
            let claims = scopes
                .into_iter()
                .map(|(scope, contract, source)| {
                    let status = if scope.family() == ModelFamily::Image {
                        UpstreamSupportStatus::Retired
                    } else {
                        UpstreamSupportStatus::Active
                    };
                    let evidence = VerificationEvidence::new(
                        OfficialSource::new(source)?,
                        verified_at,
                        ProtocolContractId::new(contract)?,
                    )
                    .with_upstream(UpstreamLifecycle::new(
                        Some(maturity),
                        Some(status),
                        Some("v1".to_owned()),
                    ));
                    Ok(VerifiedSupportClaim::new(
                        scope,
                        VerifiedFidelity::Native,
                        ApiStability::Stable,
                        evidence,
                    ))
                })
                .collect::<Result<Vec<_>, VertexGeminiProfileError>>()?;
            let catalog = if mode == EndpointMode::Standard {
                let video = claims
                    .iter()
                    .find(|claim| claim.scope().family() == ModelFamily::Video)
                    .expect("standard Vertex Gemini has a video scope");
                let mut models = language_catalog(claims[0].scope(), language_contract)?;
                models.push(ModelProfile::new(
                    ModelId::new(crate::VEO_3_1_GENERATE_001)?,
                    video.scope().clone(),
                    [ModelOperation::SubmitVideo, ModelOperation::GetVideoStatus],
                    ModelLifecycle::Active,
                    video.evidence().clone(),
                )?);
                ModelCatalog::new(models)?
            } else {
                ModelCatalog::default()
            };
            ProviderProfile::verified(profile_id, claims, catalog)?
        };
        Ok(Self {
            support,
            language,
            predict,
        })
    }
}

fn language_catalog(
    scope: &SupportScope,
    contract: &str,
) -> Result<Vec<ModelProfile>, VertexGeminiProfileError> {
    let date = VerificationDate::new(
        Date::new(2026, 12, 21)
            .ok()
            .ok_or(VertexGeminiProfileError::VerificationDate)?,
    );
    let evidence = VerificationEvidence::new(
        OfficialSource::new(IMAGE_LIFECYCLE_SOURCE)?,
        date,
        ProtocolContractId::new(contract)?,
    );
    let entries = [
        (GEMINI_HELIUM, None),
        (GEMINI_4_NEON, None),
        (GEMINI_4_HYDROGEN, None),
        (GEMINI_4_CARBON, None),
        (GEMINI_4_ARGON, Some(GEMINI_4_CARBON)),
        (GEMINI_3_8_FLASH, None),
        (GEMINI_3_7_FLASH, Some(GEMINI_4_HYDROGEN)),
        (GEMINI_3_6_FLASH, Some(GEMINI_4_HYDROGEN)),
        (GEMINI_3_5_FLASH, None),
        (GEMINI_3_5_FLASH_LITE, None),
    ]
    .into_iter()
    .map(|(model, replacement)| {
        let lifecycle = match replacement {
            Some(replacement) => ModelLifecycle::Deprecated {
                replacement: Some(ModelId::new(replacement)?),
            },
            None => ModelLifecycle::Active,
        };
        Ok(ModelProfile::new(
            ModelId::new(model)?,
            scope.clone(),
            [ModelOperation::Generate, ModelOperation::Stream],
            lifecycle,
            evidence.clone(),
        )?)
    })
    .collect::<Result<Vec<_>, VertexGeminiProfileError>>()?;
    Ok(entries)
}

/// Failure to assemble the Vertex Gemini support profile.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VertexGeminiProfileError {
    #[error("invalid Vertex Gemini profile identifier: {0}")]
    Identifier(#[from] InvalidId),
    #[error("invalid Vertex Gemini support evidence: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid Vertex Gemini model catalog: {0}")]
    Catalog(#[from] siumai_core::CatalogError),
    #[error("invalid Vertex Gemini verification date")]
    VerificationDate,
}
