#[cfg(any(
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
use siumai_core::ProviderScope;
use siumai_core::{
    ApiModeId, ApiStability, CatalogError, InvalidId, ModelCatalog, ModelFamily, ModelId,
    ModelLifecycle, ModelOperation, ModelProfile, OfficialSource, PlatformId, ProfileError,
    ProfileId, ProtocolContractId, ProtocolId, ProviderId, ProviderProfile, SupportScope,
    VerificationDate, VerificationEvidence, VerifiedFidelity, VerifiedSupportClaim,
};
#[cfg(any(feature = "groq", feature = "xai"))]
use siumai_core::{GenericSupportClaim, ReplayDomain};
#[cfg(any(
    feature = "alibaba",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_core::{
    NativeSupportScope, NativeSurfaceId, NativeSurfaceKind, NativeVerificationEvidence,
    VerifiedNativeSupportClaim,
};
#[cfg(any(feature = "groq", feature = "xai"))]
use siumai_transport::{EndpointConfig, EndpointPolicy};
#[cfg(any(feature = "cohere", feature = "deepgram", feature = "elevenlabs"))]
use std::sync::Arc;

#[cfg(any(feature = "cohere", feature = "deepgram", feature = "elevenlabs"))]
pub(crate) fn provider_scope(scope: &SupportScope) -> Arc<ProviderScope> {
    Arc::new(
        ProviderScope::new(scope.provider().clone())
            .with_platform(scope.platform().clone())
            .with_protocol(scope.protocol().clone())
            .with_api_mode(scope.api_mode().clone()),
    )
}

pub(crate) fn scope(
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

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn chat_and_responses_scopes(
    provider: ProviderId,
    platform: PlatformId,
) -> Result<(SupportScope, SupportScope), InvalidId> {
    use siumai_protocol_openai::{chat_completions, responses};

    Ok((
        scope(
            provider.clone(),
            platform.clone(),
            ModelFamily::Language,
            chat_completions::PROTOCOL_ID,
            chat_completions::API_MODE_ID,
        )?,
        scope(
            provider,
            platform,
            ModelFamily::Language,
            responses::OPENAI_RESPONSES_PROTOCOL,
            responses::API_MODE_ID,
        )?,
    ))
}

pub(crate) fn protocol_evidence<E>(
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

pub(crate) fn verified_profile(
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

pub(crate) fn model_profile<E>(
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

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
pub(crate) fn active_models<'a, E>(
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

#[cfg(any(
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn language_model_profile<E>(
    model: &str,
    scope: &SupportScope,
    lifecycle: ModelLifecycle,
    evidence: VerificationEvidence,
) -> Result<ModelProfile, E>
where
    E: From<InvalidId> + From<CatalogError>,
{
    model_profile(
        model,
        scope,
        [ModelOperation::Generate, ModelOperation::Stream],
        lifecycle,
        evidence,
    )
}

#[cfg(any(feature = "groq", feature = "xai"))]
pub(crate) fn media_scope(
    identity: (&str, &str),
    endpoint: &EndpointConfig,
    replay_domain: ReplayDomain,
    provider_owned: bool,
    protocol: &str,
    api_mode: &str,
) -> Result<ProviderScope, InvalidId> {
    let (provider, platform) = identity;
    let platform = match (provider_owned, endpoint.policy()) {
        (true, _) => platform,
        (false, EndpointPolicy::Official(_)) => "official-custom-endpoint",
        (false, EndpointPolicy::LocalExplicit(_)) => "local",
        (false, _) => "custom-endpoint",
    };
    Ok(ProviderScope::new(ProviderId::new(provider)?)
        .with_platform(PlatformId::new(platform)?)
        .with_protocol(ProtocolId::new(protocol)?)
        .with_api_mode(ApiModeId::new(api_mode)?)
        .with_replay_domain(replay_domain))
}

#[cfg(any(feature = "groq", feature = "xai"))]
pub(crate) struct MediaProfile<'a> {
    pub(crate) id: &'static str,
    pub(crate) operation: ModelOperation,
    pub(crate) models: &'a [&'a str],
    pub(crate) source: &'static str,
    pub(crate) verified_on: &'static str,
    pub(crate) contract: &'static str,
}

#[cfg(any(feature = "groq", feature = "xai"))]
impl MediaProfile<'_> {
    pub(crate) fn build<E>(
        self,
        scope: &ProviderScope,
        verified_endpoint: bool,
        incomplete_scope: E,
    ) -> Result<ProviderProfile, E>
    where
        E: From<InvalidId> + From<chrono::ParseError> + From<CatalogError> + From<ProfileError>,
    {
        let (Some(platform), Some(protocol), Some(api_mode)) =
            (scope.platform(), scope.protocol(), scope.api_mode())
        else {
            return Err(incomplete_scope);
        };
        let scope = SupportScope::new(
            scope.provider_id().clone(),
            platform.clone(),
            self.operation.family(),
            protocol.clone(),
            api_mode.clone(),
        );
        let id = ProfileId::new(self.id)?;
        if !verified_endpoint {
            return Ok(ProviderProfile::generic(
                id,
                GenericSupportClaim::new(scope, ApiStability::Experimental),
            ));
        }
        let verified_at = verification_date(self.verified_on)?;
        let evidence = protocol_evidence::<E>(self.source, verified_at, self.contract)?;
        let models = active_models::<E>(self.models, &scope, self.operation, &evidence)
            .collect::<Result<Vec<_>, _>>()?;
        let catalog = ModelCatalog::new(models)?;
        Ok(verified_profile(
            id,
            VerifiedFidelity::Native,
            ApiStability::Stable,
            [(scope, evidence)],
            catalog,
        )?)
    }
}

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn verification_date(date: &str) -> Result<VerificationDate, chrono::ParseError> {
    chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").map(VerificationDate::new)
}

#[cfg(any(
    feature = "alibaba",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) fn native_claim<E>(
    identity: (&str, &str),
    surface: &str,
    kind: NativeSurfaceKind,
    stability: ApiStability,
    source: &str,
    verified_on: &str,
) -> Result<VerifiedNativeSupportClaim, E>
where
    E: From<InvalidId> + From<chrono::ParseError> + From<ProfileError>,
{
    let (provider, platform) = identity;
    let scope = NativeSupportScope::surface(
        ProviderId::new(provider)?,
        PlatformId::new(platform)?,
        kind,
        NativeSurfaceId::new(surface)?,
    );
    let evidence = NativeVerificationEvidence::new(
        OfficialSource::new(source)?,
        verification_date(verified_on)?,
    );
    Ok(VerifiedNativeSupportClaim::new(
        scope,
        VerifiedFidelity::Native,
        stability,
        evidence,
    ))
}
