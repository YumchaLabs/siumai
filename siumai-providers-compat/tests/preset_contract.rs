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

#[cfg(feature = "azure-openai")]
#[test]
fn azure_legacy_deployment_is_checked_by_direct_and_registration_factories() {
    use siumai_core::{ErrorKind, ModelId, ModelLookupError};
    use siumai_providers_compat::{AzureOpenAiProvider, OpenAiCompatibleApiMode};

    let build = |path| {
        AzureOpenAiProvider::builder()
            .with_endpoint(format!("https://resource.openai.azure.com{path}"))
            .with_api_key("offline-test-key")
            .build()
            .unwrap()
    };
    let provider = build("/openai/deployments/chosen");
    let registration = provider.registration();
    let mode = OpenAiCompatibleApiMode::ChatCompletions;
    let other = ModelId::new("other").unwrap();
    let chosen = ModelId::new("chosen").unwrap();
    let assert_mismatch = |error| {
        let ModelLookupError::Construction { source } = error else {
            panic!("expected a deployment mismatch, got {error:?}");
        };
        assert_eq!(source.kind(), ErrorKind::InvalidInput);
        assert!(source.message().contains("deployment"));
    };
    assert_mismatch(provider.language_model("other").unwrap_err());
    assert_mismatch(
        provider
            .language_model_with_mode(mode, "other")
            .unwrap_err(),
    );
    assert_mismatch(provider.embedding_model("other").unwrap_err());
    assert_mismatch(registration.language_model(other.clone()).err().unwrap());
    assert_mismatch(registration.embedding_model(other.clone()).err().unwrap());
    assert!(provider.language_model("chosen").is_ok());
    assert!(registration.language_model(chosen.clone()).is_ok());
    assert!(registration.embedding_model(chosen).is_ok());

    let resource = build("/openai/v1");
    assert!(resource.language_model("other").is_ok());
    assert!(resource.language_model_with_mode(mode, "other").is_ok());
    assert!(resource.embedding_model("other").is_ok());
    assert!(resource.registration().language_model(other).is_ok());
}

#[cfg(feature = "azure-openai")]
#[tokio::test]
async fn azure_embeddings_use_the_same_deployment_endpoint_and_auth() {
    use siumai_core::{EmbeddingModel, EmbeddingRequest};
    use siumai_providers_compat::AzureOpenAiProvider;
    use wiremock::matchers::{header, query_param};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/openai/deployments/embed-deployment/embeddings"))
        .and(query_param("api-version", "2024-10-21"))
        .and(header("api-key", "offline-test-key"))
        .and(body_partial_json(
            json!({"encoding_format": "float", "input": ["hello"]}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"embedding": [1.0, 2.0], "index": 0}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let provider = AzureOpenAiProvider::builder()
        .with_endpoint(format!(
            "{}/openai/deployments/embed-deployment",
            server.uri()
        ))
        .with_api_key("offline-test-key")
        .build()
        .unwrap();
    let response = provider
        .embedding_model("embed-deployment")
        .unwrap()
        .embed(
            EmbeddingRequest::new(["hello"]).unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.embeddings, [vec![1.0, 2.0]]);
}

#[cfg(all(feature = "azure-openai", feature = "ollama", feature = "openrouter"))]
#[test]
fn presets_forward_direct_and_trusted_connect_settings() {
    use siumai_providers_compat::{
        AzureOpenAiProvider, OllamaProvider, OpenAiCompatibleConfigError, OpenRouterProvider,
        PresetConfigError,
    };
    use siumai_transport::{
        HttpTransportRoute, ProviderHttpTransportSettings, ProxyEndpoint, TransportConfigError,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let azure = |endpoint| {
        AzureOpenAiProvider::builder()
            .with_endpoint(endpoint)
            .with_api_key("offline-test-key")
    };
    let router = |url| {
        OpenRouterProvider::builder()
            .with_base_url(url)
            .with_api_key("offline-test-key")
    };
    let ollama = |url| OllamaProvider::builder().with_base_url(url);
    let installations = Arc::new(AtomicUsize::new(0));
    let direct = ProviderHttpTransportSettings::strict_direct()
        .with_client_customizer({
            let installations = installations.clone();
            move |builder| {
                installations.fetch_add(1, Ordering::Relaxed);
                builder
            }
        })
        .unwrap();
    azure("http://127.0.0.2:11434/openai/v1")
        .with_http_transport_settings(direct.clone())
        .build()
        .unwrap();
    router("http://127.0.0.2:11434/v1")
        .with_http_transport_settings(direct.clone())
        .build()
        .unwrap();
    ollama("http://127.0.0.2:11434/v1")
        .with_http_transport_settings(direct)
        .build()
        .unwrap();
    assert_eq!(installations.load(Ordering::Relaxed), 3);

    let proxy = ProxyEndpoint::local_explicit("http://127.0.0.1:3128").unwrap();
    let trusted = ProviderHttpTransportSettings::default()
        .with_route(HttpTransportRoute::trusted_connect(proxy))
        .unwrap();
    azure("https://resource.openai.azure.com")
        .with_http_transport_settings(trusted.clone())
        .build()
        .unwrap();
    router("https://openrouter.ai/api/v1")
        .with_http_transport_settings(trusted.clone())
        .build()
        .unwrap();
    ollama("https://relay.example.test/v1")
        .with_http_transport_settings(trusted.clone())
        .build()
        .unwrap();
    let errors = [
        azure("http://localhost/openai/v1")
            .with_http_transport_settings(trusted.clone())
            .build()
            .unwrap_err(),
        router("http://localhost/v1")
            .with_http_transport_settings(trusted.clone())
            .build()
            .unwrap_err(),
        ollama("http://localhost/v1")
            .with_http_transport_settings(trusted)
            .build()
            .unwrap_err(),
    ];
    for error in errors {
        assert!(matches!(
            error,
            PresetConfigError::Compatible(OpenAiCompatibleConfigError::Transport(
                TransportConfigError::ProxyDestinationMustBePublicHttps
            ))
        ));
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
