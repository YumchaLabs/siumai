use siumai_core::{ReplayDomain, ReplayDomainId};
use siumai_providers_compat::alibaba::{
    AlibabaConfigError, AlibabaCredential, AlibabaProvider, AlibabaWorkspaceEndpoint,
    experimental::AlibabaVideoProviderBuilderExt,
};
use siumai_transport::{EndpointConfig, OfficialOrigin};

const DASHSCOPE_INTL_ORIGIN: &str = "https://dashscope-intl.aliyuncs.com";
const DASHSCOPE_INTL_LANGUAGE_BASE_URL: &str =
    "https://dashscope-intl.aliyuncs.com/compatible-mode/v1";
const DASHSCOPE_INTL_MESSAGES_BASE_URL: &str = "https://dashscope-intl.aliyuncs.com/apps/anthropic";
const DASHSCOPE_INTL_NATIVE_BASE_URL: &str = "https://dashscope-intl.aliyuncs.com/api/v1";

fn caller_declared_dashscope_endpoint(base_url: &str) -> EndpointConfig {
    EndpointConfig::official(
        base_url,
        OfficialOrigin::new(DASHSCOPE_INTL_ORIGIN).unwrap(),
    )
    .unwrap()
}

#[test]
fn caller_setters_never_promote_dashscope_urls_to_verified_claims() {
    let missing_domain = AlibabaProvider::builder(AlibabaCredential::unauthenticated())
        .with_language_endpoint(caller_declared_dashscope_endpoint(
            DASHSCOPE_INTL_LANGUAGE_BASE_URL,
        ))
        .build()
        .unwrap_err();
    assert!(matches!(
        missing_domain,
        AlibabaConfigError::CustomLanguageEndpointRequiresReplayDomain
    ));

    let provider = AlibabaProvider::builder(AlibabaCredential::unauthenticated())
        .with_language_endpoint(caller_declared_dashscope_endpoint(
            DASHSCOPE_INTL_LANGUAGE_BASE_URL,
        ))
        .with_embedding_endpoint(caller_declared_dashscope_endpoint(
            DASHSCOPE_INTL_NATIVE_BASE_URL,
        ))
        .with_messages_endpoint(caller_declared_dashscope_endpoint(
            DASHSCOPE_INTL_MESSAGES_BASE_URL,
        ))
        .with_video_endpoint(caller_declared_dashscope_endpoint(
            DASHSCOPE_INTL_NATIVE_BASE_URL,
        ))
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("caller-declared-dashscope").unwrap(),
        ))
        .with_messages_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("caller-declared-messages").unwrap(),
        ))
        .build()
        .unwrap();

    let manifest = provider.support_manifest();
    assert_eq!(manifest.provider_id().as_str(), "alibaba");
    assert_eq!(manifest.profiles().len(), 3);
    assert!(
        manifest.profiles().iter().all(
            |profile| profile.generic_claims().is_some() && profile.verified_claims().is_none()
        )
    );
    assert!(manifest.native_claims().is_empty());
}

#[test]
fn workspace_endpoints_publish_generic_profiles_for_configured_families() {
    let workspace = AlibabaWorkspaceEndpoint::public_origin(
        "https://workspace-id.ap-southeast-1.maas.aliyuncs.com",
    )
    .unwrap();
    let provider = AlibabaProvider::builder(AlibabaCredential::unauthenticated())
        .with_language_workspace(&workspace)
        .with_messages_workspace(&workspace)
        .with_embedding_workspace(&workspace)
        .with_video_workspace(&workspace)
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("workspace-test").unwrap(),
        ))
        .with_messages_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("workspace-messages-test").unwrap(),
        ))
        .build()
        .unwrap();

    let manifest = provider.support_manifest();
    assert_eq!(manifest.provider_id().as_str(), "alibaba");
    assert_eq!(manifest.profiles().len(), 3);
    assert!(
        manifest.profiles().iter().all(
            |profile| profile.generic_claims().is_some() && profile.verified_claims().is_none()
        )
    );
    assert!(manifest.native_claims().is_empty());
}

#[test]
fn custom_video_only_configuration_has_an_honest_empty_manifest() {
    let workspace = AlibabaWorkspaceEndpoint::public_origin(
        "https://workspace-id.ap-southeast-1.maas.aliyuncs.com",
    )
    .unwrap();
    let provider = AlibabaProvider::builder(AlibabaCredential::unauthenticated())
        .with_video_workspace(&workspace)
        .build()
        .unwrap();

    let manifest = provider.support_manifest();
    assert_eq!(manifest.provider_id().as_str(), "alibaba");
    assert!(manifest.profiles().is_empty());
    assert!(manifest.native_claims().is_empty());
}
