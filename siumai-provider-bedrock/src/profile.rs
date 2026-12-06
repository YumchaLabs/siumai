use std::sync::Arc;

use chrono::NaiveDate;
use siumai_core::{
    ApiModeId, ApiStability, GenericSupportClaim, ModelCatalog, ModelFamily, OfficialSource,
    PlatformId, ProfileId, ProtocolContractId, ProtocolId, ProviderId, ProviderProfile,
    ProviderScope, ReplayDomain, SupportScope, VerificationDate, VerificationEvidence,
    VerifiedFidelity, VerifiedSupportClaim,
};

use crate::BedrockConfigError;

/// Canonical Siumai identity for Amazon Bedrock.
pub const BEDROCK_PROVIDER_ID: &str = "amazon-bedrock";
pub const BEDROCK_CONVERSE_API_MODE_ID: &str = "converse";
pub const BEDROCK_INVOKE_API_MODE_ID: &str = "invoke";

pub(crate) struct BedrockProfile {
    pub(crate) support: ProviderProfile,
    pub(crate) language: Arc<ProviderScope>,
    pub(crate) invoke: Arc<ProviderScope>,
}

impl BedrockProfile {
    pub(crate) fn new(replay: ReplayDomain) -> Result<Self, BedrockConfigError> {
        let provider = ProviderId::new(BEDROCK_PROVIDER_ID)?;
        let platform = PlatformId::new("aws")?;
        let converse = ProtocolId::new("bedrock-converse")?;
        let invoke = ProtocolId::new("bedrock-invoke")?;
        let converse_mode = ApiModeId::new(BEDROCK_CONVERSE_API_MODE_ID)?;
        let invoke_mode = ApiModeId::new(BEDROCK_INVOKE_API_MODE_ID)?;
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
                NaiveDate::from_ymd_opt(2026, 12, 6)
                    .ok_or(BedrockConfigError::InvalidVerificationDate)?,
            );
            let claims = scopes.into_iter().zip([
                ("bedrock-converse-v1", "https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html"),
                ("bedrock-invoke-text-embedding-v1", "https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters.html"),
                ("bedrock-invoke-text-image-v1", "https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html"),
            ]).map(|(scope, (contract, source))| {
                let evidence = VerificationEvidence::new(OfficialSource::new(source)?, date, ProtocolContractId::new(contract)?);
                Ok(VerifiedSupportClaim::new(scope, VerifiedFidelity::Native, ApiStability::Stable, evidence))
            }).collect::<Result<Vec<_>, BedrockConfigError>>()?;
            ProviderProfile::verified(
                ProfileId::new(BEDROCK_PROVIDER_ID)?,
                claims,
                ModelCatalog::default(),
            )?
        } else {
            ProviderProfile::generic_many(
                ProfileId::new("amazon-bedrock-custom")?,
                scopes
                    .into_iter()
                    .map(|scope| GenericSupportClaim::new(scope, ApiStability::Stable))
                    .collect(),
            )?
        };
        Ok(Self {
            support,
            language,
            invoke: invoke_scope,
        })
    }
}
