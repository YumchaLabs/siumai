#![cfg(any(
    feature = "ollama",
    feature = "openrouter",
    feature = "azure-openai",
    feature = "perplexity",
))]

use serde_json::json;
use siumai_core::{CallOptions, LanguageModel, LanguageRequest, Message};
use siumai_providers_compat::OpenAiCompatibleLanguageModel;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn chat_completion(target: &str) -> Mock {
    Mock::given(method("POST"))
        .and(path(target))
        .and(body_partial_json(json!({"model": "future-model"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chat-1",
            "model": "future-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop"
            }]
        })))
        .expect(1)
}

async fn generate(model: OpenAiCompatibleLanguageModel) {
    let response = model
        .generate(
            LanguageRequest::new(vec![Message::user("hi")]),
            CallOptions::default(),
        )
        .await
        .expect("direct chat response");
    assert_eq!(response.output_text().as_deref(), Some("hello"));
}

#[cfg(feature = "ollama")]
#[tokio::test]
async fn ollama_sends_no_authorization_header_by_default() {
    use siumai_providers_compat::OllamaProvider;

    let server = MockServer::start().await;
    chat_completion("/v1/chat/completions").mount(&server).await;
    let provider = OllamaProvider::builder()
        .with_base_url(format!("{}/v1", server.uri()))
        .build()
        .unwrap();
    generate(provider.language_model("future-model").unwrap()).await;
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    assert!(!requests[0].headers.contains_key("authorization"));
}

#[cfg(feature = "openrouter")]
#[tokio::test]
async fn openrouter_sends_attribution_headers_and_redacts_settings() {
    use siumai_providers_compat::presets::OpenRouterProvider;

    let server = MockServer::start().await;
    chat_completion("/api/v1/chat/completions")
        .mount(&server)
        .await;
    let builder = OpenRouterProvider::builder()
        .with_base_url(format!("{}/api/v1", server.uri()))
        .with_api_key("openrouter-canary-key")
        .with_site_url("https://app.example/attribution")
        .with_app_name("attribution-canary-title");
    let debug = format!("{builder:?}");
    for value in [
        "openrouter-canary-key",
        "app.example",
        "attribution-canary-title",
    ] {
        assert!(!debug.contains(value));
    }
    let provider = builder.build().unwrap();
    assert!(!format!("{provider:?}").contains("openrouter-canary-key"));
    generate(provider.language_model("future-model").unwrap()).await;
    let requests = server.received_requests().await.unwrap();
    let headers = &requests[0].headers;
    assert_eq!(headers["authorization"], "Bearer openrouter-canary-key");
    assert_eq!(headers["http-referer"], "https://app.example/attribution");
    assert_eq!(headers["x-title"], "attribution-canary-title");
}

#[cfg(feature = "azure-openai")]
#[tokio::test]
async fn azure_uses_api_key_header_on_v1_and_deployment_paths() {
    use siumai_providers_compat::AzureOpenAiProvider;

    let server = MockServer::start().await;
    let cases = [
        ("", "/openai/v1/chat/completions", None),
        ("/openai/v1/", "/openai/v1/chat/completions", None),
        (
            "/openai/deployments/future-model",
            "/openai/deployments/future-model/chat/completions",
            Some("api-version=2024-10-21"),
        ),
        (
            "/openai/deployments/future-model?api-version=2025-01-01-preview",
            "/openai/deployments/future-model/chat/completions",
            Some("api-version=2025-01-01-preview"),
        ),
    ];
    for (endpoint_suffix, target, query) in cases {
        server.reset().await;
        chat_completion(target).mount(&server).await;
        let builder = AzureOpenAiProvider::builder()
            .with_endpoint(format!("{}{endpoint_suffix}", server.uri()))
            .with_api_key("azure-canary-key");
        assert!(!format!("{builder:?}").contains("azure-canary-key"));
        let provider = builder.build().unwrap();
        generate(provider.language_model("future-model").unwrap()).await;
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests[0].headers["api-key"], "azure-canary-key");
        assert!(!requests[0].headers.contains_key("authorization"));
        assert_eq!(requests[0].url.query(), query);
    }
}

#[cfg(feature = "perplexity")]
#[tokio::test]
async fn perplexity_uses_the_documented_sonar_target() {
    use siumai_providers_compat::PerplexityProvider;

    let server = MockServer::start().await;
    chat_completion("/v1/sonar").mount(&server).await;
    let provider = PerplexityProvider::builder()
        .with_base_url(server.uri())
        .with_api_key("perplexity-canary-key")
        .build()
        .unwrap();
    generate(provider.language_model("future-model").unwrap()).await;
    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests[0].headers["authorization"],
        "Bearer perplexity-canary-key"
    );
}
