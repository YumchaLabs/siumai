use serde_json::json;
use siumai_core::{
    CallOptions, Cancellation, ErrorKind, LanguageModel, LanguageRequest, Message, ModelListLimits,
    ModelListRequest, RemoteModelCatalog, list_all_models, probe_catalog_connection,
};
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings, TransportLimits};
use wiremock::matchers::{header, method, path, query_param, query_param_is_missing};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::provider_options::CohereChatOptions;
use crate::{CohereProvider, CohereProviderBuilder};

fn builder(server: &MockServer, base: &str) -> CohereProviderBuilder {
    CohereProvider::builder("private-key")
        .with_endpoint(EndpointConfig::local_explicit(format!("{}{base}", server.uri())).unwrap())
}

fn list(pathname: &str) -> wiremock::MockBuilder {
    Mock::given(method("GET"))
        .and(path(pathname))
        .and(header("authorization", "Bearer private-key"))
}

#[tokio::test]
async fn catalog_collects_pages_and_preserves_reported_metadata() {
    let server = MockServer::start().await;
    let provider = builder(&server, "/v2").build().unwrap();
    let token = "private-token /+=&#";
    list("/v1/models")
        .and(query_param("page_size", "1000"))
        .and(query_param_is_missing("page_token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [{ "name": "future-command", "endpoints": ["chat", "private-endpoint"],
                "context_length": 131072, "is_deprecated": false, "finetuned": true,
                "supports_vision": false, "unknown": "private-data" }],
            "next_page_token": token
        })))
        .expect(1)
        .mount(&server)
        .await;
    list("/v1/models")
        .and(query_param("page_size", "1000"))
        .and(query_param("page_token", token))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [{"name": "future-embed"}], "next_page_token": ""
        })))
        .expect(1)
        .mount(&server)
        .await;
    let models = list_all_models(
        &provider,
        CallOptions::default(),
        ModelListLimits::default().with_page_size(1000),
    )
    .await
    .unwrap();
    assert_eq!(models.len(), 2);
    let first = &models[0];
    assert_eq!(first.id.as_str(), "future-command");
    assert_eq!(first.owned_by.as_deref(), Some("cohere"));
    assert_eq!(
        first.provider["endpoints"],
        json!(["chat", "private-endpoint"])
    );
    assert_eq!(first.provider["context_length"], 131072);
    assert_eq!(first.provider["is_deprecated"], false);
    assert_eq!(first.provider["finetuned"], true);
    assert_eq!(first.provider["supports_vision"], false);
    assert!(!first.provider.contains_key("unknown"));
    assert!(!format!("{first:?}").contains("private-"));
    assert_eq!(models[1].id.as_str(), "future-embed");
    assert!(models[1].provider.is_empty());
}

#[tokio::test]
async fn probe_and_chat_preserve_custom_base_paths_and_queries() {
    for (base, catalog, chat) in [
        ("/gateway/v2/", "/gateway/v1/models", "/gateway/v2/chat"),
        ("/proxy", "/proxy/v1/models", "/proxy/chat"),
        ("/proxy/v1", "/proxy/v1/models", "/proxy/v1/chat"),
        ("", "/v1/models", "/chat"),
    ] {
        let server = MockServer::start().await;
        let provider = builder(&server, &format!("{base}?tenant=private-tenant"))
            .build()
            .unwrap();
        list(catalog)
            .and(query_param("tenant", "private-tenant"))
            .and(query_param("page_size", "1"))
            .and(query_param_is_missing("page_token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name":"future-command"}], "next_page_token": "private-next"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(chat))
            .and(query_param("tenant", "private-tenant"))
            .and(header("authorization", "Bearer private-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "test-id", "finish_reason":"COMPLETE",
                "message":{"role":"assistant", "content":[{"type":"text","text":"ok"}]}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let probe = probe_catalog_connection(&provider, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(probe.provider_id.as_str(), "cohere");
        assert!(probe.has_more);
        let model = probe.sample_model_id.unwrap();
        assert_eq!(model.as_str(), "future-command");
        provider
            .language_model(model)
            .unwrap()
            .generate(
                LanguageRequest::new(vec![Message::user("hello")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn native_models_preserve_flags_and_redact_debug() {
    let server = MockServer::start().await;
    let provider = builder(&server, "/v2").build().unwrap();
    list("/v1/models").and(query_param("page_token", "private-input"))
        .and(query_param_is_missing("page_size"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [{ "name":"private-name", "endpoints":["private-endpoint"], "finetuned": false }],
            "next_page_token": "private-next"
        }))).expect(1).mount(&server).await;
    let models = provider.models();
    let page = models
        .list(ModelListRequest::new().with_cursor("private-input"))
        .await
        .unwrap();
    assert_eq!(page.next_page_token.as_deref(), Some("private-next"));
    let info = &page.models[0];
    assert_eq!(info.name.as_str(), "private-name");
    assert_eq!(info.finetuned, Some(false));
    assert_eq!(info.supports_vision, None);
    assert!(!format!("{models:?} {page:?} {info:?}").contains("private-"));
}

#[tokio::test]
async fn invalid_requests_and_model_specific_options_are_rejected_locally() {
    let server = MockServer::start().await;
    let provider = builder(&server, "/v2").build().unwrap();
    for request in [
        ModelListRequest::new().with_limit(0),
        ModelListRequest::new().with_limit(1001),
        ModelListRequest::new().with_cursor("bad\rtoken"),
    ] {
        assert_eq!(
            provider
                .list_models_page(request, CallOptions::default())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    let model = provider.language("future-command").unwrap();
    let options = CallOptions::default()
        .with_provider_options_for(&model, &CohereChatOptions::new().with_k(2))
        .unwrap();
    assert_eq!(
        provider
            .models()
            .list_with_options(ModelListRequest::new(), options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let cancel = Cancellation::new();
    cancel.cancel();
    let options = CallOptions::default().with_cancellation(cancel);
    assert_eq!(
        provider
            .list_models_page(ModelListRequest::new(), options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Cancelled
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn invalid_pages_fail_and_empty_model_arrays_finish_listing() {
    let server = MockServer::start().await;
    let provider = builder(&server, "/v2").build().unwrap();
    for (index, body) in [
        json!([[]]),
        json!({}),
        json!({"models": null}),
        json!({"models": {}}),
        json!({"models":[{"name":""}]}),
        json!({"models":[],"next_page_token":"private-\n"}),
        json!({"models":[],"next_page_token":"/".repeat(3000)}),
    ]
    .into_iter()
    .enumerate()
    {
        let size = index as u32 + 1;
        list("/v1/models")
            .and(query_param("page_size", size.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .expect(1)
            .mount(&server)
            .await;
        let error = provider
            .list_models_page(
                ModelListRequest::new().with_limit(size),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        assert!(!format!("{error:?}").contains("private-"));
    }
    list("/v1/models")
        .and(query_param_is_missing("page_size"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"models":[]})))
        .expect(1)
        .mount(&server)
        .await;
    let page = provider
        .list_models_page(ModelListRequest::new(), CallOptions::default())
        .await
        .unwrap();
    assert!(page.models.is_empty());
    assert!(page.next_cursor.is_none());
    assert!(!page.has_more);
}

#[tokio::test]
async fn status_errors_keep_diagnostics_and_responses_obey_byte_limits() {
    let server = MockServer::start().await;
    let settings = ProviderHttpTransportSettings::default()
        .with_limits(TransportLimits {
            max_response_bytes: 64,
            ..TransportLimits::default()
        })
        .unwrap();
    let provider = builder(&server, "/v2")
        .with_http_transport_settings(settings)
        .build()
        .unwrap();
    for (status, kind) in [
        (401, ErrorKind::Authentication),
        (403, ErrorKind::Authorization),
        (404, ErrorKind::Provider),
    ] {
        list("/v1/models")
            .and(query_param("page_size", status.to_string()))
            .respond_with(ResponseTemplate::new(status).set_body_string("private-body"))
            .expect(1)
            .mount(&server)
            .await;
        let error = provider
            .list_models_page(
                ModelListRequest::new().with_limit(status.into()),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        assert_eq!(error.status(), Some(status));
        assert!(!format!("{error:?} {error}").contains("private-"));
    }
    list("/v1/models")
        .and(query_param_is_missing("page_size"))
        .respond_with(ResponseTemplate::new(200).set_body_string("x".repeat(65)))
        .expect(1)
        .mount(&server)
        .await;
    let error = provider
        .models()
        .list(ModelListRequest::new())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[tokio::test]
async fn list_retries_transient_failures_with_the_configured_budget() {
    use siumai_transport::RetryPolicy;
    use std::time::Duration;

    let server = MockServer::start().await;
    let retry = RetryPolicy::new(2)
        .unwrap()
        .with_backoff(Duration::ZERO, Duration::ZERO);
    let provider = builder(&server, "/v2")
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default().with_retry_policy(retry),
        )
        .build()
        .unwrap();
    list("/v1/models")
        .and(query_param("page_size", "1"))
        .respond_with(ResponseTemplate::new(503))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    list("/v1/models")
        .and(query_param("page_size", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"models":[]})))
        .expect(1)
        .mount(&server)
        .await;
    let probe = probe_catalog_connection(&provider, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(probe.observed_model_count, 0);
}

#[tokio::test]
async fn double_trailing_slash_v2_endpoint_preserves_existing_path_verbatim() {
    use siumai_core::{LanguageModel, LanguageRequest, Message};

    let server = MockServer::start().await;
    let provider = builder(&server, "/gateway/v2//").build().unwrap();
    Mock::given(method("POST"))
        .and(path("/gateway/v2//chat"))
        .and(header("authorization", "Bearer private-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp-1",
            "finish_reason": "COMPLETE",
            "message": { "role": "assistant", "content": [{ "type": "text", "text": "ok" }] }
        })))
        .expect(1)
        .mount(&server)
        .await;
    let model = provider.language("command-a-03-2025").unwrap();
    let response = model
        .generate(
            LanguageRequest::new(vec![Message::user("hi")]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("ok"));
}

#[test]
fn official_support_manifest_declares_models_native_claim_and_custom_endpoint_omits_it() {
    let official = CohereProvider::builder("test-key").build().unwrap();
    assert!(
        official
            .support_manifest()
            .native_claims()
            .iter()
            .any(|claim| {
                matches!(
                    claim.scope().binding(),
                    siumai_core::NativeSurfaceBinding::Surface(id) if id.as_str() == "models"
                )
            })
    );
    let custom = CohereProvider::builder("test-key")
        .with_endpoint(EndpointConfig::public_or_loopback("http://127.0.0.1:8080/v2").unwrap())
        .build()
        .unwrap();
    assert!(custom.support_manifest().native_claims().is_empty());
}
