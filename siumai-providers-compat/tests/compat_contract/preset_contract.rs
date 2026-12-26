use serde_json::json;
use siumai_core::{CallOptions, LanguageModel, LanguageRequest, Message};
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[cfg(any(
    feature = "ollama",
    feature = "openrouter",
    feature = "azure-openai",
    feature = "together",
    feature = "fireworks",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
    feature = "lmstudio",
    feature = "vllm",
))]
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

async fn generate(model: impl LanguageModel) {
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

    let local = OllamaProvider::local().unwrap();
    assert!(
        local
            .language_model("future-model")
            .unwrap()
            .supports_tool_suppression()
    );
    let server = MockServer::start().await;
    chat_completion("/v1/chat/completions").mount(&server).await;
    let provider = OllamaProvider::builder()
        .with_base_url(format!("{}/v1", server.uri()))
        .build()
        .unwrap();
    let model = provider.language_model("future-model").unwrap();
    assert!(model.supports_tool_suppression());
    generate(model).await;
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

#[cfg(feature = "openrouter")]
#[tokio::test]
async fn openrouter_suppresses_search_options_and_refuses_online_models() {
    use siumai_core::ErrorKind;
    use siumai_providers_compat::OpenRouterProvider;

    let server = MockServer::start().await;
    let provider = OpenRouterProvider::builder()
        .with_base_url(format!("{}/api/v1", server.uri()))
        .with_api_key("offline-test-key")
        .build()
        .unwrap();
    let online = provider.language_model("future-model:online").unwrap();
    assert!(!online.supports_tool_suppression());
    let request = LanguageRequest::new(vec![Message::user("hi")]);
    let disabled = CallOptions::default().with_tools_disabled(true);
    let error = online
        .generate(request.clone(), disabled.clone())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert_eq!(
        error.message(),
        "OpenRouter :online models cannot disable server-side web search"
    );
    let Err(error) = online.stream(request.clone(), disabled.clone()).await else {
        panic!("OpenRouter accepted a tools-disabled stream for an :online model");
    };
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert_eq!(
        error.message(),
        "OpenRouter :online models cannot disable server-side web search"
    );
    assert!(server.received_requests().await.unwrap().is_empty());

    let model = provider.language_model("future-model").unwrap();
    assert!(model.supports_tool_suppression());
    chat_completion("/api/v1/chat/completions")
        .mount(&server)
        .await;
    let options = disabled
        .with_raw_provider_options_for(
            &model,
            json!({
                "plugins": [{"id": "web"}],
                "web_search_options": {"search_context_size": "low"},
                "store": false,
            }),
        )
        .unwrap();
    model.generate(request, options).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert!(body.get("plugins").is_none());
    assert!(body.get("web_search_options").is_none());
    assert_eq!(body["store"], false);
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
            "/openai/deployments/future%2Dmodel",
            "/openai/deployments/future%2Dmodel/chat/completions",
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
    let provider = build("/openai/deployments/embed%2Dprod");
    let registration = provider.registration();
    let mode = OpenAiCompatibleApiMode::ChatCompletions;
    let other = ModelId::new("other").unwrap();
    let chosen = ModelId::new("embed-prod").unwrap();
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
    assert!(provider.language_model("embed-prod").is_ok());
    assert!(
        provider
            .language_model_with_mode(mode, "embed-prod")
            .is_ok()
    );
    assert!(provider.embedding_model("embed-prod").is_ok());
    assert_mismatch(provider.embedding_model("embed%2Dprod").unwrap_err());
    assert!(registration.language_model(chosen.clone()).is_ok());
    assert!(registration.embedding_model(chosen).is_ok());

    let resource = build("/openai/v1");
    assert!(resource.language_model("other").is_ok());
    assert!(resource.language_model_with_mode(mode, "other").is_ok());
    assert!(resource.embedding_model("other").is_ok());
    assert!(resource.registration().language_model(other).is_ok());
}

#[cfg(feature = "azure-openai")]
#[test]
fn azure_speech_lookup_and_registration_agree_on_api_version_support() {
    use siumai_core::{Model, ModelFamily, ModelId, ModelLookupError};
    use siumai_providers_compat::AzureOpenAiProvider;

    let id = ModelId::new("speech-prod").unwrap();
    for (suffix, supported) in [
        ("/openai/v1", true),
        (
            "/openai/deployments/speech-prod?api-version=2025-04-01-preview",
            true,
        ),
        (
            "/openai/deployments/speech-prod?api-version=2025-04-01",
            true,
        ),
        (
            "/openai/deployments/speech-prod?api-version=2025-03-31-preview",
            false,
        ),
        ("/openai/deployments/speech-prod", false),
        (
            "/openai/deployments/speech-prod?api-version=2024-10-21",
            false,
        ),
        (
            "/openai/deployments/speech-prod?api-version=2024-06-01",
            false,
        ),
        (
            "/openai/deployments/speech-prod?api-version=2023-05-15",
            false,
        ),
        (
            "/openai/deployments/speech-prod?api-version=2099-01-01-preview",
            true,
        ),
        (
            "/openai/deployments/speech-prod?api-version=not-a-date",
            false,
        ),
    ] {
        let provider = AzureOpenAiProvider::builder()
            .with_endpoint(format!("https://resource.openai.azure.com{suffix}"))
            .with_api_key("offline-test-key")
            .build()
            .unwrap();
        let registration = provider.registration();
        assert_eq!(
            registration
                .families()
                .any(|family| family == ModelFamily::Speech),
            supported,
            "{suffix}"
        );
        let direct = provider.speech_model(id.as_str());
        let routed = registration.speech_model(id.clone());
        if supported {
            assert_eq!(direct.unwrap().descriptor(), routed.unwrap().descriptor());
        } else {
            let unsupported = |error| {
                matches!(
                    error,
                    ModelLookupError::UnsupportedFamily {
                        family: ModelFamily::Speech,
                        ..
                    }
                )
            };
            assert!(direct.err().is_some_and(unsupported), "{suffix}");
            assert!(routed.err().is_some_and(unsupported), "{suffix}");
        }
    }
}

#[cfg(feature = "azure-openai")]
#[test]
fn azure_rejects_malformed_or_unsafe_encoded_deployment_names() {
    use siumai_providers_compat::{AzureOpenAiProvider, PresetConfigError};

    for deployment in [
        "bad%2Fseg",
        "bad%5Cseg",
        "bad%00seg",
        "bad%FFseg",
        "bad%2",
        "bad%XZ",
    ] {
        let error = AzureOpenAiProvider::builder()
            .with_endpoint(format!(
                "https://resource.openai.azure.com/openai/deployments/{deployment}"
            ))
            .with_api_key("offline-test-key")
            .build()
            .unwrap_err();
        assert!(
            matches!(error, PresetConfigError::InvalidAzureEndpoint),
            "{deployment}"
        );
    }
    let provider = AzureOpenAiProvider::builder()
        .with_endpoint("https://resource.openai.azure.com/openai/deployments/embed%252Dprod")
        .with_api_key("offline-test-key")
        .build()
        .unwrap();
    assert!(provider.language_model("embed%2Dprod").is_ok());
    assert!(provider.language_model("embed-prod").is_err());
}

#[cfg(feature = "azure-openai")]
#[tokio::test]
async fn azure_embeddings_use_the_same_deployment_endpoint_and_auth() {
    use siumai_core::{EmbeddingModel, EmbeddingRequest};
    use siumai_providers_compat::AzureOpenAiProvider;
    use wiremock::matchers::{header, query_param};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/openai/deployments/embed%2Dprod/embeddings"))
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
        .with_endpoint(format!("{}/openai/deployments/embed%2Dprod", server.uri()))
        .with_api_key("offline-test-key")
        .build()
        .unwrap();
    let response = provider
        .embedding_model("embed-prod")
        .unwrap()
        .embed(
            EmbeddingRequest::new(["hello"]).unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.embeddings, [vec![1.0, 2.0]]);
}

#[cfg(feature = "azure-openai")]
#[tokio::test]
async fn azure_rejects_an_oversized_embedding_batch_before_http() {
    use siumai_core::{
        EmbeddingLimits, EmbeddingModel, EmbeddingRequest, ErrorDetail, ErrorKind, ResourceKind,
    };
    use siumai_providers_compat::AzureOpenAiProvider;

    let server = MockServer::start().await;
    let provider = AzureOpenAiProvider::builder()
        .with_endpoint(server.uri())
        .with_api_key("offline-test-key")
        .build()
        .unwrap();
    let model = provider.embedding_model("embed-prod").unwrap();
    assert_eq!(
        model.limits(),
        EmbeddingLimits {
            max_inputs: Some(2048),
            max_input_tokens: None
        }
    );
    let boundary = EmbeddingRequest::new(std::iter::repeat_n("hello", 2048)).unwrap();
    model.limits().validate(&boundary).unwrap();
    let request = EmbeddingRequest::new(std::iter::repeat_n("hello", 2049)).unwrap();
    let error = model
        .embed(request, CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    assert_eq!(
        error.detail(),
        Some(&ErrorDetail::LimitExceeded {
            resource: ResourceKind::EmbeddingInputs,
            actual: 2049,
            maximum: 2048,
        })
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[cfg(all(feature = "azure-openai", feature = "ollama", feature = "openrouter"))]
#[tokio::test]
async fn presets_forward_direct_and_trusted_connect_settings() {
    use siumai_core::ErrorKind;
    use siumai_providers_compat::{
        AzureOpenAiProvider, OllamaProvider, OpenAiCompatibleConfigError, OpenRouterProvider,
        PresetConfigError,
    };
    use siumai_transport::{
        HttpTransportRoute, ProviderHttpTransportSettings, ProxyEndpoint, TransportConfigError,
        TransportLimits,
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
    let server = MockServer::start().await;
    let base_url = server.uri();
    let direct = ProviderHttpTransportSettings::strict_direct()
        .with_limits(TransportLimits {
            max_request_bytes: 1,
            ..TransportLimits::default()
        })
        .unwrap();
    let models = [
        azure(base_url.as_str())
            .with_http_transport_settings(direct.clone())
            .build()
            .unwrap()
            .language_model("future-model")
            .unwrap(),
        router(base_url.as_str())
            .with_http_transport_settings(direct.clone())
            .build()
            .unwrap()
            .language_model("future-model")
            .unwrap(),
        ollama(base_url.as_str())
            .with_http_transport_settings(direct)
            .build()
            .unwrap()
            .language_model("future-model")
            .unwrap(),
    ];
    for model in models {
        let error = model
            .generate(
                LanguageRequest::new(vec![Message::user("hi")]),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            error.message(),
            "Chat Completions request violates the transport contract"
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());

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
async fn perplexity_uses_the_documented_agent_target() {
    use siumai_providers_compat::PerplexityProvider;

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/agent"))
        .and(body_partial_json(json!({"model": "future-model"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp-agent-1",
            "model": "future-model",
            "status": "completed",
            "output": [{
                "type": "message",
                "id": "msg_1",
                "content": [{"type": "output_text", "text": "hello"}]
            }]
        })))
        .expect(1)
        .mount(&server)
        .await;
    let provider = PerplexityProvider::builder()
        .with_base_url(server.uri())
        .with_api_key("perplexity-canary-key")
        .build()
        .unwrap();
    assert!(provider.agent("fast").unwrap().supports_tool_suppression());
    let model = provider.language_model("future-model").unwrap();
    assert!(model.supports_tool_suppression());
    generate(model).await;
    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests[0].headers["authorization"],
        "Bearer perplexity-canary-key"
    );
}

#[cfg(any(
    feature = "together",
    feature = "fireworks",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
    feature = "lmstudio",
    feature = "vllm"
))]
mod popular_presets {
    use super::*;
    use siumai_core::{ErrorKind, Model};
    use siumai_providers_compat::OpenAiCompatibleLanguageModel;
    use siumai_transport::{ProviderHttpTransportSettings, TransportLimits};

    const KEY: &str = "preset-api-key-canary";
    const ENDPOINT_MARKER: &str = "endpoint-canary";

    fn check_model(
        model: &OpenAiCompatibleLanguageModel,
        provider: &str,
        supports_tool_suppression: bool,
    ) {
        assert_eq!(model.provider_id().as_str(), provider);
        assert_eq!(model.model_id().as_str(), "future-model");
        assert_eq!(model.supports_tool_suppression(), supports_tool_suppression);
    }

    fn check_redacted(value: &impl std::fmt::Debug) {
        let debug = format!("{value:?}");
        assert!(!debug.contains(KEY));
        assert!(!debug.contains(ENDPOINT_MARKER));
    }

    fn small_request_limit() -> ProviderHttpTransportSettings {
        ProviderHttpTransportSettings::strict_direct()
            .with_limits(TransportLimits {
                max_request_bytes: 1,
                ..TransportLimits::default()
            })
            .unwrap()
    }

    async fn check_request_limit(model: OpenAiCompatibleLanguageModel, server: &MockServer) {
        let error = model
            .generate(
                LanguageRequest::new(vec![Message::user("hi")]),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            error.message(),
            "Chat Completions request violates the transport contract"
        );
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[cfg(any(
        feature = "together",
        feature = "fireworks",
        feature = "cerebras",
        feature = "deepinfra",
        feature = "siliconflow",
        feature = "nvidia"
    ))]
    macro_rules! cloud_preset_contract {
        ($test:ident, $provider:ident, $id:literal, $url:literal, $key_env:literal) => {
            #[tokio::test]
            async fn $test() {
                use siumai_providers_compat::$provider;

                assert_eq!($provider::DEFAULT_BASE_URL, $url);
                assert_eq!($provider::ENV_API_KEY, $key_env);
                let default = $provider::with_api_key(KEY).unwrap();
                check_model(&default.language_model("future-model").unwrap(), $id, true);

                let server = MockServer::start().await;
                let default_url = url::Url::parse($provider::DEFAULT_BASE_URL).unwrap();
                let prefix = format!("/{ENDPOINT_MARKER}{}", default_url.path());
                let base_url = format!("{}{prefix}", server.uri());
                let builder = || {
                    $provider::builder()
                        .with_base_url(&base_url)
                        .with_api_key(KEY)
                };
                let limited = builder()
                    .with_http_transport_settings(small_request_limit())
                    .build()
                    .unwrap()
                    .language_model("future-model")
                    .unwrap();
                check_request_limit(limited, &server).await;

                chat_completion(&format!("{prefix}/chat/completions"))
                    .mount(&server)
                    .await;
                let builder = builder();
                check_redacted(&builder);
                let provider = builder.build().unwrap();
                check_redacted(&provider);
                let model = provider.language_model("future-model").unwrap();
                check_model(&model, $id, true);
                generate(model).await;
                let requests = server.received_requests().await.unwrap();
                assert_eq!(
                    requests[0].headers["authorization"],
                    format!("Bearer {KEY}")
                );
            }
        };
    }

    #[cfg(feature = "together")]
    cloud_preset_contract!(
        together_auth_and_base_path,
        TogetherProvider,
        "together",
        "https://api.together.ai/v1",
        "TOGETHER_API_KEY"
    );
    #[cfg(feature = "fireworks")]
    cloud_preset_contract!(
        fireworks_auth_and_base_path,
        FireworksProvider,
        "fireworks",
        "https://api.fireworks.ai/inference/v1",
        "FIREWORKS_API_KEY"
    );
    #[cfg(feature = "cerebras")]
    cloud_preset_contract!(
        cerebras_auth_and_base_path,
        CerebrasProvider,
        "cerebras",
        "https://api.cerebras.ai/v1",
        "CEREBRAS_API_KEY"
    );
    #[cfg(feature = "deepinfra")]
    cloud_preset_contract!(
        deepinfra_auth_and_base_path,
        DeepInfraProvider,
        "deepinfra",
        "https://api.deepinfra.com/v1/openai",
        "DEEPINFRA_API_KEY"
    );
    #[cfg(feature = "siliconflow")]
    cloud_preset_contract!(
        siliconflow_auth_and_base_path,
        SiliconFlowProvider,
        "siliconflow",
        "https://api.siliconflow.cn/v1",
        "SILICONFLOW_API_KEY"
    );
    #[cfg(feature = "nvidia")]
    cloud_preset_contract!(
        nvidia_auth_and_base_path,
        NvidiaProvider,
        "nvidia",
        "https://integrate.api.nvidia.com/v1",
        "NVIDIA_API_KEY"
    );

    #[cfg(any(feature = "lmstudio", feature = "vllm"))]
    macro_rules! local_preset_contract {
        ($test:ident, $provider:ident, $id:literal, $url:literal, $base_env:literal, $key_env:literal) => {
            #[tokio::test]
            async fn $test() {
                use siumai_providers_compat::$provider;

                assert_eq!($provider::DEFAULT_BASE_URL, $url);
                assert_eq!($provider::ENV_BASE_URL, $base_env);
                assert_eq!($provider::ENV_API_KEY, $key_env);
                let local = $provider::local()
                    .unwrap()
                    .language_model("future-model")
                    .unwrap();
                check_model(&local, $id, true);
                assert_eq!(local.descriptor().platform(), Some("local"));

                let server = MockServer::start().await;
                let prefix = format!("/{ENDPOINT_MARKER}/v1");
                let base_url = format!("{}{prefix}", server.uri());
                let limited = $provider::builder()
                    .with_base_url(&base_url)
                    .with_http_transport_settings(small_request_limit())
                    .build()
                    .unwrap()
                    .language_model("future-model")
                    .unwrap();
                check_request_limit(limited, &server).await;

                for key in [None, Some(KEY)] {
                    server.reset().await;
                    chat_completion(&format!("{prefix}/chat/completions"))
                        .mount(&server)
                        .await;
                    let builder = $provider::builder().with_base_url(&base_url);
                    let builder = match key {
                        Some(key) => builder.with_api_key(key),
                        None => builder,
                    };
                    check_redacted(&builder);
                    let provider = builder.build().unwrap();
                    check_redacted(&provider);
                    let model = provider.language_model("future-model").unwrap();
                    check_model(&model, $id, true);
                    generate(model).await;
                    let requests = server.received_requests().await.unwrap();
                    let authorization = requests[0]
                        .headers
                        .get("authorization")
                        .map(|value| value.to_str().unwrap());
                    assert_eq!(
                        authorization,
                        key.map(|key| format!("Bearer {key}")).as_deref()
                    );
                }
            }
        };
    }

    #[cfg(feature = "lmstudio")]
    local_preset_contract!(
        lmstudio_optional_bearer_and_local_defaults,
        LmStudioProvider,
        "lmstudio",
        "http://127.0.0.1:1234/v1",
        "LMSTUDIO_BASE_URL",
        "LMSTUDIO_API_KEY"
    );
    #[cfg(feature = "vllm")]
    local_preset_contract!(
        vllm_optional_bearer_and_local_defaults,
        VllmProvider,
        "vllm",
        "http://127.0.0.1:8000/v1",
        "VLLM_BASE_URL",
        "VLLM_API_KEY"
    );

    #[cfg(all(
        feature = "deepinfra",
        feature = "siliconflow",
        feature = "nvidia",
        feature = "lmstudio",
        feature = "vllm"
    ))]
    #[tokio::test]
    async fn presets_read_credentials_and_local_base_urls_from_the_environment() {
        use siumai_providers_compat::{
            DeepInfraProvider, LmStudioProvider, NvidiaProvider, PresetConfigError,
            SiliconFlowProvider, VllmProvider,
        };
        use std::env;

        const TEST_MODE: &str = "SIUMAI_POPULAR_PRESET_ENV_TEST";
        let cloud_keys = ["DEEPINFRA_API_KEY", "SILICONFLOW_API_KEY", "NVIDIA_API_KEY"];
        if let Ok(mode) = env::var(TEST_MODE) {
            let cloud_models = [
                DeepInfraProvider::from_env().map(|p| p.language_model("future-model").unwrap()),
                SiliconFlowProvider::from_env().map(|p| p.language_model("future-model").unwrap()),
                NvidiaProvider::from_env().map(|p| p.language_model("future-model").unwrap()),
            ];
            for ((model, key), id) in
                cloud_models
                    .into_iter()
                    .zip(cloud_keys)
                    .zip(["deepinfra", "siliconflow", "nvidia"])
            {
                if mode == "configured" {
                    check_model(&model.unwrap(), id, true);
                } else {
                    assert!(
                        matches!(model, Err(PresetConfigError::MissingSetting(name)) if name == key)
                    );
                }
            }

            let lmstudio = LmStudioProvider::from_env()
                .unwrap()
                .language_model("future-model")
                .unwrap();
            let vllm = VllmProvider::from_env()
                .unwrap()
                .language_model("future-model")
                .unwrap();
            check_model(&lmstudio, "lmstudio", true);
            check_model(&vllm, "vllm", true);
            if mode == "configured" {
                generate(lmstudio).await;
                generate(vllm).await;
            }
            return;
        }

        let server = MockServer::start().await;
        chat_completion("/studio/v1/chat/completions")
            .mount(&server)
            .await;
        chat_completion("/vllm/v1/chat/completions")
            .mount(&server)
            .await;
        for mode in ["missing", "configured"] {
            let mut child = tokio::process::Command::new(env::current_exe().unwrap());
            child.args(["--exact", "preset_contract::popular_presets::presets_read_credentials_and_local_base_urls_from_the_environment"])
                .env(TEST_MODE, mode);
            for proxy_var in [
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "ALL_PROXY",
                "http_proxy",
                "https_proxy",
                "all_proxy",
            ] {
                child.env_remove(proxy_var);
            }
            for key in cloud_keys
                .into_iter()
                .chain(["LMSTUDIO_API_KEY", "VLLM_API_KEY"])
            {
                if mode == "configured" {
                    child.env(key, KEY);
                } else {
                    child.env_remove(key);
                }
            }
            for (base_url, suffix) in [("LMSTUDIO_BASE_URL", "studio"), ("VLLM_BASE_URL", "vllm")] {
                if mode == "configured" {
                    child.env(base_url, format!("{}/{suffix}/v1", server.uri()));
                } else {
                    child.env_remove(base_url);
                }
            }
            let output = child.output().await.unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed; 0 failed"),
                "{stdout}"
            );
        }
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests {
            assert_eq!(request.headers["authorization"], format!("Bearer {KEY}"));
        }
    }
}
