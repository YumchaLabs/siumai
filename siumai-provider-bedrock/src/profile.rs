use std::sync::Arc;

use jiff::civil::Date;
use siumai_core::{
    ApiModeId, ApiStability, GenericSupportClaim, ModelCatalog, ModelFamily, ModelId,
    ModelLifecycle, ModelOperation, ModelProfile, OfficialSource, PlatformId, ProfileId,
    ProtocolContractId, ProtocolId, ProviderId, ProviderProfile, ProviderScope, ReplayDomain,
    SupportScope, VerificationDate, VerificationEvidence, VerifiedFidelity, VerifiedSupportClaim,
};

use crate::BedrockConfigError;
use crate::models::{AMAZON_RERANK_1_0, COHERE_RERANK_3_5};

/// Canonical Siumai identity for Amazon Bedrock.
pub const BEDROCK_PROVIDER_ID: &str = "amazon-bedrock";
pub const BEDROCK_CONVERSE_API_MODE_ID: &str = "converse";
pub const BEDROCK_INVOKE_API_MODE_ID: &str = "invoke";
pub const BEDROCK_RERANK_API_MODE_ID: &str = "rerank";

const RERANK_SOURCE: &str =
    "https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html";
const RERANK_MODELS_SOURCE: &str =
    "https://docs.aws.amazon.com/bedrock/latest/userguide/rerank-supported.html";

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
        let scopes = [
            SupportScope::new(
                provider.clone(),
                platform.clone(),
                ModelFamily::Language,
                converse,
                converse_mode,
            ),
            SupportScope::new(
                provider.clone(),
                platform.clone(),
                ModelFamily::Embedding,
                invoke.clone(),
                invoke_mode.clone(),
            ),
            SupportScope::new(provider, platform, ModelFamily::Image, invoke, invoke_mode),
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
            let mut models = Vec::new();
            if supports_rerank {
                let verified = VerificationDate::new(
                    Date::new(2026, 12, 7)
                        .ok()
                        .ok_or(BedrockConfigError::InvalidVerificationDate)?,
                );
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
