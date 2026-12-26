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
    AMAZON_RERANK_1_0, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_5_5, CLAUDE_MYTHOS_5_2, CLAUDE_OPUS_4_6,
    CLAUDE_OPUS_4_7, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5, CLAUDE_OPUS_5_5, CLAUDE_OPUS_5_6,
    CLAUDE_SONNET_4_6, CLAUDE_SONNET_5, CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6, COHERE_RERANK_3_5,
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
        let scopes = [
            language_scope.clone(),
            SupportScope::new(
                provider,
                platform,
                ModelFamily::Embedding,
                invoke,
                invoke_mode,
            ),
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
            ]).map(|(scope, (contract, source))| {
                let evidence = VerificationEvidence::new(OfficialSource::new(source)?, date, ProtocolContractId::new(contract)?);
                Ok(VerifiedSupportClaim::new(scope, VerifiedFidelity::Native, ApiStability::Stable, evidence))
            }).collect::<Result<Vec<_>, BedrockConfigError>>()?;
            let refresh_date = verification_date(10)?;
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
