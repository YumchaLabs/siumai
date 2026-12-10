//! Shared construction of provider support scopes, evidence, and model profiles.

use std::sync::Arc;

use siumai_core::{
    ApiModeId, ApiStability, CatalogError, InvalidId, ModelCatalog, ModelFamily, ModelId,
    ModelLifecycle, ModelOperation, ModelProfile, OfficialSource, PlatformId, ProfileError,
    ProfileId, ProtocolContractId, ProtocolId, ProviderId, ProviderProfile, ProviderScope,
    SupportScope, VerificationDate, VerificationEvidence, VerifiedFidelity, VerifiedSupportClaim,
};

pub fn provider_scope(scope: &SupportScope) -> Arc<ProviderScope> {
    Arc::new(
        ProviderScope::new(scope.provider().clone())
            .with_platform(scope.platform().clone())
            .with_protocol(scope.protocol().clone())
            .with_api_mode(scope.api_mode().clone()),
    )
}

pub fn scope(
    provider: ProviderId,
    platform: PlatformId,
    family: ModelFamily,
    protocol: &str,
    api_mode: &str,
) -> Result<SupportScope, InvalidId> {
    Ok(SupportScope::new(
        provider,
        platform,
        family,
        ProtocolId::new(protocol)?,
        ApiModeId::new(api_mode)?,
    ))
}

pub fn protocol_evidence<E>(
    source: &str,
    verified_at: VerificationDate,
    contract: &str,
) -> Result<VerificationEvidence, E>
where
    E: From<InvalidId> + From<ProfileError>,
{
    Ok(VerificationEvidence::new(
        OfficialSource::new(source)?,
        verified_at,
        ProtocolContractId::new(contract)?,
    ))
}

pub fn verified_profile(
    id: ProfileId,
    fidelity: VerifiedFidelity,
    stability: ApiStability,
    evidence: impl IntoIterator<Item = (SupportScope, VerificationEvidence)>,
    catalog: ModelCatalog,
) -> Result<ProviderProfile, ProfileError> {
    let claims = evidence
        .into_iter()
        .map(|(scope, evidence)| VerifiedSupportClaim::new(scope, fidelity, stability, evidence))
        .collect();
    ProviderProfile::verified(id, claims, catalog)
}

pub fn model_profile<E>(
    model: &str,
    scope: &SupportScope,
    operations: impl IntoIterator<Item = ModelOperation>,
    lifecycle: ModelLifecycle,
    evidence: VerificationEvidence,
) -> Result<ModelProfile, E>
where
    E: From<InvalidId> + From<CatalogError>,
{
    Ok(ModelProfile::new(
        ModelId::new(model)?,
        scope.clone(),
        operations,
        lifecycle,
        evidence,
    )?)
}

pub fn active_models<'a, E>(
    models: &'a [&str],
    scope: &'a SupportScope,
    operation: ModelOperation,
    evidence: &'a VerificationEvidence,
) -> impl Iterator<Item = Result<ModelProfile, E>> + 'a
where
    E: From<InvalidId> + From<CatalogError>,
{
    models.iter().map(move |model| {
        model_profile(
            model,
            scope,
            [operation],
            ModelLifecycle::Active,
            evidence.clone(),
        )
    })
}

pub fn verification_date(date: &str) -> Result<VerificationDate, jiff::Error> {
    jiff::civil::Date::strptime("%Y-%m-%d", date).map(VerificationDate::new)
}
