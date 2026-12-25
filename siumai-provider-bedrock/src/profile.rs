use std::sync::Arc;

use jiff::civil::Date;
use siumai_core::{
    ApiModeId, ApiStability, GenericSupportClaim, ModelCatalog, ModelFamily, ModelId,
    ModelLifecycle, ModelOperation, ModelProfile, OfficialSource, PlatformId, ProfileId,
    ProtocolContractId, ProtocolId, ProviderId, ProviderProfile, ProviderScope, ReplayDomain,
    SupportScope, VerificationDate, VerificationEvidence, VerifiedFidelity, VerifiedSupportClaim,
};

use crate::BedrockConfigError;
use crate::models::{
    AMAZON_NOVA_CANVAS, AMAZON_RERANK_1_0, AMAZON_TITAN_IMAGE_GENERATOR_V2, CLAUDE_FABLE_5_2,
    CLAUDE_HAIKU_5_5, CLAUDE_MYTHOS_5_2, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_7, CLAUDE_OPUS_4_8,
    CLAUDE_OPUS_5, CLAUDE_OPUS_5_5, CLAUDE_OPUS_5_6, CLAUDE_SONNET_4_6, CLAUDE_SONNET_5,
    CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6, COHERE_RERANK_3_5,
};

/// Canonical Siumai identity for Amazon Bedrock.
pub const BEDROCK_PROVIDER_ID: &str = "amazon-bedrock";
pub const BEDROCK_CONVERSE_API_MODE_ID: &str = "converse";
pub const BEDROCK_INVOKE_API_MODE_ID: &str = "invoke";
pub const BEDROCK_RERANK_API_MODE_ID: &str = "rerank";

const RERANK_SOURCE: &str =
    "https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html";
const RERANK_MODELS_SOURCE: &str =
    "https://docs.aws.amazon.com/bedrock/latest/userguide/rerank-supported.html";
const MODEL_SOURCE: &str = "https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html";
const IMAGE_EDIT_SOURCE: &str =
    "https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-image.html";
const NOVA_CANVAS_SOURCE: &str =
    "https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-canvas.html";
const TITAN_IMAGE_LIFECYCLE_SOURCE: &str = "https://github.com/aws/agent-toolkit-for-aws/blob/main/plugins/aws-startup-advisor/skills/bedrock-migration-assessment/references/vendored/ai/ai-model-lifecycle.md#L123-L127";

pub(crate) struct BedrockProfile {
    pub(crate) support: ProviderProfile,
    pub(crate) language: Arc<ProviderScope>,
    pub(crate) invoke: Arc<ProviderScope>,
    pub(crate) rerank: Arc<ProviderScope>,
}

impl BedrockProfile {
    pub(crate) fn new(
        replay: ReplayDomain,
        supports_rerank: bool,
    ) -> Result<Self, BedrockConfigError> {
        let provider = ProviderId::new(BEDROCK_PROVIDER_ID)?;
        let platform = PlatformId::new("aws")?;
        let converse = ProtocolId::new("bedrock-converse")?;
        let invoke = ProtocolId::new("bedrock-invoke")?;
        let converse_mode = ApiModeId::new(BEDROCK_CONVERSE_API_MODE_ID)?;
        let invoke_mode = ApiModeId::new(BEDROCK_INVOKE_API_MODE_ID)?;
        let rerank_protocol = ProtocolId::new("bedrock-agent-runtime-rerank")?;
        let rerank_mode = ApiModeId::new(BEDROCK_RERANK_API_MODE_ID)?;
        let execution_scope = |protocol: &ProtocolId, mode: &ApiModeId| {
            Arc::new(
                ProviderScope::new(provider.clone())
                    .with_platform(platform.clone())
                    .with_protocol(protocol.clone())
                    .with_api_mode(mode.clone())
                    .with_replay_domain(replay.clone()),
            )
        };
        let language = execution_scope(&converse, &converse_mode);
        let invoke_scope = execution_scope(&invoke, &invoke_mode);
        let rerank = execution_scope(&rerank_protocol, &rerank_mode);
        let rerank_scope = SupportScope::new(
            provider.clone(),
            platform.clone(),
            ModelFamily::Rerank,
            rerank_protocol,
            rerank_mode,
        );
        let language_scope = SupportScope::new(
            provider.clone(),
            platform.clone(),
            ModelFamily::Language,
            converse,
            converse_mode,
        );
        let image_scope = SupportScope::new(
            provider.clone(),
            platform.clone(),
            ModelFamily::Image,
            invoke.clone(),
            invoke_mode.clone(),
        );
        let edit_scope = SupportScope::new(
            provider.clone(),
            platform.clone(),
            ModelFamily::ImageEdit,
            invoke.clone(),
            invoke_mode.clone(),
        );
        let scopes = [
            language_scope.clone(),
            SupportScope::new(
                provider.clone(),
                platform.clone(),
                ModelFamily::Embedding,
                invoke.clone(),
                invoke_mode.clone(),
            ),
            image_scope.clone(),
        ];
        let support = if replay.audience().is_official() {
            let date = VerificationDate::new(
                Date::new(2026, 12, 6)
                    .ok()
                    .ok_or(BedrockConfigError::InvalidVerificationDate)?,
            );
            let mut claims = scopes.into_iter().zip([
                ("bedrock-converse-v1", "https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html"),
                ("bedrock-invoke-text-embedding-v1", "https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters.html"),
                ("bedrock-invoke-text-image-v1", "https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html"),
            ]).map(|(scope, (contract, source))| {
                let evidence = VerificationEvidence::new(OfficialSource::new(source)?, date, ProtocolContractId::new(contract)?);
                Ok(VerifiedSupportClaim::new(scope, VerifiedFidelity::Native, ApiStability::Stable, evidence))
            }).collect::<Result<Vec<_>, BedrockConfigError>>()?;
            let refresh_date = verification_date(10)?;
            claims.push(VerifiedSupportClaim::new(
                edit_scope.clone(),
                VerifiedFidelity::Native,
                ApiStability::Stable,
                VerificationEvidence::new(
                    OfficialSource::new(IMAGE_EDIT_SOURCE)?,
                    refresh_date,
                    ProtocolContractId::new("bedrock-invoke-image-edit-v1")?,
                ),
            ));
            let claude_evidence = VerificationEvidence::new(
                OfficialSource::new(MODEL_SOURCE)?,
                refresh_date,
                ProtocolContractId::new("bedrock-converse-v1")?,
            );
            let claude_5_6_evidence = VerificationEvidence::new(
                OfficialSource::new(MODEL_SOURCE)?,
                verification_date(24)?,
                ProtocolContractId::new("bedrock-converse-v1")?,
            );
            let mut models = Vec::new();
            for model in [CLAUDE_OPUS_5_6, CLAUDE_SONNET_5_6] {
                models.push(ModelProfile::new(
                    ModelId::new(model)?,
                    language_scope.clone(),
                    [ModelOperation::Generate, ModelOperation::Stream],
                    ModelLifecycle::Active,
                    claude_5_6_evidence.clone(),
                )?);
            }
            for model in [
                CLAUDE_OPUS_5_5,
                CLAUDE_SONNET_5_5,
                CLAUDE_HAIKU_5_5,
                CLAUDE_FABLE_5_2,
                CLAUDE_MYTHOS_5_2,
                CLAUDE_OPUS_5,
                CLAUDE_SONNET_5,
                CLAUDE_OPUS_4_8,
                CLAUDE_OPUS_4_7,
                CLAUDE_OPUS_4_6,
                CLAUDE_SONNET_4_6,
            ] {
                models.push(ModelProfile::new(
                    ModelId::new(model)?,
                    language_scope.clone(),
                    [ModelOperation::Generate, ModelOperation::Stream],
                    ModelLifecycle::Active,
                    claude_evidence.clone(),
                )?);
            }
            for (model, source) in [
                (AMAZON_NOVA_CANVAS, NOVA_CANVAS_SOURCE),
                (
                    AMAZON_TITAN_IMAGE_GENERATOR_V2,
                    TITAN_IMAGE_LIFECYCLE_SOURCE,
                ),
            ] {
                let evidence = VerificationEvidence::new(
                    OfficialSource::new(source)?,
                    refresh_date,
                    ProtocolContractId::new("bedrock-image-model-lifecycle-2026-12-10")?,
                );
                for (scope, operation) in [
                    (&image_scope, ModelOperation::GenerateImage),
                    (&edit_scope, ModelOperation::EditImage),
                ] {
                    models.push(ModelProfile::new(
                        ModelId::new(model)?,
                        scope.clone(),
                        [operation],
                        ModelLifecycle::Retired { replacement: None },
                        evidence.clone(),
                    )?);
                }
            }
            if supports_rerank {
                let verified = verification_date(7)?;
                let contract = ProtocolContractId::new("bedrock-agent-runtime-rerank-v1")?;
                claims.push(VerifiedSupportClaim::new(
                    rerank_scope.clone(),
                    VerifiedFidelity::Native,
                    ApiStability::Stable,
                    VerificationEvidence::new(
                        OfficialSource::new(RERANK_SOURCE)?,
                        verified,
                        contract.clone(),
                    ),
                ));
                let evidence = VerificationEvidence::new(
                    OfficialSource::new(RERANK_MODELS_SOURCE)?,
                    verified,
                    contract,
                );
                for model in [AMAZON_RERANK_1_0, COHERE_RERANK_3_5] {
                    models.push(ModelProfile::new(
                        ModelId::new(model)?,
                        rerank_scope.clone(),
                        [ModelOperation::Rerank],
                        ModelLifecycle::Active,
                        evidence.clone(),
                    )?);
                }
            }
            ProviderProfile::verified(
                ProfileId::new(BEDROCK_PROVIDER_ID)?,
                claims,
                ModelCatalog::new(models)?,
            )?
        } else {
            ProviderProfile::generic_many(
                ProfileId::new("amazon-bedrock-custom")?,
                scopes
                    .into_iter()
                    .chain([edit_scope])
                    .chain(supports_rerank.then_some(rerank_scope))
                    .map(|scope| GenericSupportClaim::new(scope, ApiStability::Stable))
                    .collect(),
            )?
        };
        Ok(Self {
            support,
            language,
            invoke: invoke_scope,
            rerank,
        })
    }
}

fn verification_date(day: i8) -> Result<VerificationDate, BedrockConfigError> {
    let date = Date::new(2026, 12, day).map_err(|_| BedrockConfigError::InvalidVerificationDate)?;
    Ok(VerificationDate::new(date))
}
