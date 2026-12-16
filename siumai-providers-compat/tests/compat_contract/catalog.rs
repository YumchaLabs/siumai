use serde_json::json;
use siumai_core::CallOptions;
#[cfg(any(feature = "ollama", feature = "azure-openai"))]
use siumai_core::probe_catalog_connection;
#[cfg(any(feature = "ollama", feature = "openrouter"))]
use siumai_core::{ModelListLimits, list_all_models};
#[cfg(any(feature = "openrouter", feature = "azure-openai"))]
use wiremock::matchers::header;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[cfg(feature = "ollama")]
#[tokio::test]
async fn ollama_lists_the_full_bare_catalog_without_auth_or_limit_query() {
    let server = MockServer::start().await;
    let provider = siumai_providers_compat::OllamaProvider::builder()
        .with_base_url(format!("{}/v1", server.uri()))
        .build()
        .unwrap();
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(|r: &wiremock::Request| {
            !r.headers.contains_key("authorization") && r.url.query().is_none()
        })
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!([{"id":"local:latest"},{"id":"other"}])),
        )
        .expect(2)
        .mount(&server)
        .await;
    let probe = probe_catalog_connection(&provider, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(probe.provider_id.as_str(), "ollama");
    assert_eq!(probe.observed_model_count, 1);
    assert!(probe.has_more);
    let all = list_all_models(
        &provider,
        CallOptions::default(),
        ModelListLimits::default(),
    )
    .await
    .unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].id.as_str(), "local:latest");
}

#[cfg(feature = "openrouter")]
#[tokio::test]
async fn openrouter_preserves_base_path_credentials_and_metadata() {
    let server = MockServer::start().await;
    let provider = siumai_providers_compat::OpenRouterProvider::builder()
        .with_base_url(format!("{}/api/v1", server.uri()))
        .with_api_key("offline")
        .build()
        .unwrap();
    Mock::given(method("GET"))
        .and(path("/api/v1/models"))
        .and(header("authorization", "Bearer offline"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data":[{
            "id":"vendor/model", "name":"Future", "context_length":8192
        }]})))
        .expect(1)
        .mount(&server)
        .await;
    let all = list_all_models(
        &provider,
        CallOptions::default(),
        ModelListLimits::default(),
    )
    .await
    .unwrap();
    assert_eq!(all[0].display_name.as_deref(), Some("Future"));
    assert_eq!(all[0].provider["context_length"], 8192);
}

#[cfg(feature = "azure-openai")]
#[tokio::test]
async fn azure_lists_resource_v1_and_rejects_legacy_deployments_locally() {
    use siumai_core::ErrorKind;
    use siumai_providers_compat::AzureOpenAiProvider;
    use wiremock::matchers::query_param;

    let server = MockServer::start().await;
    let build = |suffix: &str| {
        AzureOpenAiProvider::builder()
            .with_endpoint(format!("{}{suffix}", server.uri()))
            .with_api_key("offline")
            .build()
            .unwrap()
    };
    let legacy = build("/openai/deployments/my-deployment");
    let err = probe_catalog_connection(&legacy, CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported);
    assert!(server.received_requests().await.unwrap().is_empty());
    Mock::given(method("GET"))
        .and(path("/openai/v1/models"))
        .and(header("api-key", "offline"))
        .and(query_param("api-version", "v1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data":[{"id":"future"}]})))
        .expect(2)
        .mount(&server)
        .await;
    for suffix in ["?api-version=v1", "/openai/v1?api-version=v1"] {
        let probe = probe_catalog_connection(&build(suffix), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(probe.provider_id.as_str(), "azure-openai");
        assert_eq!(probe.sample_model_id.unwrap().as_str(), "future");
    }
}

#[cfg(feature = "all-compat")]
#[test]
fn every_compatible_provider_exposes_the_remote_catalog_trait() {
    use siumai_providers_compat::*;
    fn catalog<T: siumai_core::RemoteModelCatalog>() {}
    catalog::<OllamaProvider>();
    catalog::<OpenRouterProvider>();
    catalog::<TogetherProvider>();
    catalog::<FireworksProvider>();
    catalog::<PerplexityProvider>();
    catalog::<CerebrasProvider>();
    catalog::<DeepInfraProvider>();
    catalog::<SiliconFlowProvider>();
    catalog::<NvidiaProvider>();
    catalog::<LmStudioProvider>();
    catalog::<VllmProvider>();
    catalog::<MistralProvider>();
    catalog::<AzureOpenAiProvider>();
    catalog::<DeepSeekProvider>();
    catalog::<GroqProvider>();
    catalog::<XaiProvider>();
    catalog::<AlibabaProvider>();
    catalog::<MoonshotProvider>();
    catalog::<VolcengineProvider>();
    catalog::<MinimaxProvider>();
}
