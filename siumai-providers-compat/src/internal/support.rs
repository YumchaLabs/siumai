#[cfg(any(
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_compat_core::support::model_profile;
#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_compat_core::support::scope;
#[cfg(any(
    feature = "alibaba",
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_compat_core::support::verification_date;
#[cfg(any(feature = "groq", feature = "xai"))]
use siumai_compat_core::support::{active_models, protocol_evidence, verified_profile};
#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_core::ModelFamily;
#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_core::SupportScope;
#[cfg(any(feature = "groq", feature = "volcengine", feature = "xai"))]
use siumai_core::{ApiModeId, ProtocolId, ProviderScope, ReplayDomain};
#[cfg(any(
    feature = "alibaba",
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_core::{ApiStability, ProfileError, VerifiedFidelity};
#[cfg(any(
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_core::{
    CatalogError, ModelLifecycle, ModelOperation, ModelProfile, VerificationEvidence,
};
#[cfg(any(feature = "groq", feature = "xai"))]
use siumai_core::{GenericSupportClaim, ModelCatalog, ProfileId, ProviderProfile};
use siumai_core::{InvalidId, PlatformId, ProviderId};
#[cfg(any(
    feature = "alibaba",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_core::{
    NativeSupportScope, NativeSurfaceId, NativeSurfaceKind, NativeVerificationEvidence,
    OfficialSource, VerifiedNativeSupportClaim,
};
#[cfg(any(feature = "groq", feature = "volcengine", feature = "xai"))]
use siumai_transport::{EndpointConfig, EndpointPolicy};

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

#[cfg(any(feature = "groq", feature = "volcengine", feature = "xai"))]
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
        E: From<InvalidId> + From<jiff::Error> + From<CatalogError> + From<ProfileError>,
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
    E: From<InvalidId> + From<jiff::Error> + From<ProfileError>,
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
