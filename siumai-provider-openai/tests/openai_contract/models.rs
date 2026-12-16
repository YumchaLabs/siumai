use std::time::Instant;

use serde_json::json;
use siumai_core::{
    CallOptions, Cancellation, DEFAULT_MODEL_LIST_MAX_MODELS, ErrorKind, ModelListLimits,
    ModelListRequest, RemoteModelCatalog, ReplayDomain, ReplayDomainId, list_all_models,
    probe_catalog_connection,
};
use siumai_provider_openai::{OpenAiCredential, OpenAiModelObject, OpenAiModels, OpenAiProvider};
use siumai_transport::EndpointConfig;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn provider(server: &MockServer) -> OpenAiProvider {
    OpenAiProvider::builder(OpenAiCredential::api_key("private-key"))
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
        .with_replay_domain(
            ReplayDomain::custom(ReplayDomainId::new("openai-models").unwrap())
                .with_caller_scope(ReplayDomainId::new("fixture").unwrap()),
        )
        .with_organization("private-org")
        .with_project("private-project")
        .build()
        .unwrap()
}

#[tokio::test]
async fn list_and_probe_share_headers_and_apply_limits_locally() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", "Bearer private-key"))
        .and(header("openai-organization", "private-org"))
        .and(header("openai-project", "private-project"))
        .and(header("accept", "application/json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list", "data": [
                {"id":"gpt-6.3-astra", "object":"model", "created":123, "owned_by":"private-owner"},
                {"id":"future", "object":"private-kind", "shutdown_date":"2030-01-02", "future":"private-extra"}
            ]
        })))
        .expect(6)
        .mount(&server)
        .await;
    let provider = provider(&server);
    let models: OpenAiModels = provider.models();
    let native: Vec<OpenAiModelObject> = models.list().await.unwrap();
    assert_eq!(native[0].object, "model");
    assert_eq!(native[1].object, "private-kind");
    assert_eq!(native[1].extra["future"], "private-extra");
    assert!(!format!("{models:?} {native:?}").contains("private-"));

    let options = CallOptions::default();
    let page = provider
        .list_models_page(ModelListRequest::new().with_limit(1), options.clone())
        .await
        .unwrap();
    assert_eq!(page.models.len(), 1);
    assert_eq!(page.models[0].id.as_str(), "gpt-6.3-astra");
    assert_eq!(page.models[0].owned_by.as_deref(), Some("private-owner"));
    assert_eq!(page.models[0].created_at, Some(123));
    assert!(page.has_more && page.next_cursor.is_none());

    let full = provider
        .list_models_page(ModelListRequest::new().with_limit(2), options.clone())
        .await
        .unwrap();
    assert!(!full.has_more && full.next_cursor.is_none());
    assert_eq!(full.models[1].provider["object"], "private-kind");
    assert_eq!(full.models[1].provider["shutdown_date"], "2030-01-02");
    assert!(!full.models[1].provider.contains_key("future"));
    assert_eq!(full.models[1].created_at, None);
    let probe = probe_catalog_connection(&provider, options.clone())
        .await
        .unwrap();
    assert_eq!(probe.provider_id.as_str(), "openai");
    assert_eq!(probe.observed_model_count, 1);
    assert_eq!(probe.sample_model_id.as_ref(), Some(&page.models[0].id));
    assert!(probe.has_more);
    let limits = ModelListLimits::default();
    assert_eq!(
        list_all_models(&provider, options.clone(), limits)
            .await
            .unwrap(),
        full.models
    );
    let error = list_all_models(&provider, options, limits.with_page_size(1))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert!(
        server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .all(|r| r.url.query().is_none())
    );
}

#[tokio::test]
async fn retrieve_encodes_one_opaque_segment_and_accepts_unknown_models() {
    let server = MockServer::start().await;
    let models = provider(&server).models();
    for (id, encoded) in [
        ("gpt-6.3-astra", "gpt-6.3-astra"),
        ("private/a?b#%2F", "private%2Fa%3Fb%23%252F"),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/v1/models/{encoded}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id":id})))
            .expect(1)
            .mount(&server)
            .await;
        let model = models.retrieve(id).await.unwrap();
        assert_eq!(model.id, id);
        assert!(!format!("{model:?}").contains(id));
    }
}

#[tokio::test]
async fn validation_cancellation_and_deadlines_precede_dispatch() {
    let server = MockServer::start().await;
    let provider = provider(&server);
    for id in ["", " ", "a\nb", "..", &"x".repeat(513)] {
        assert_eq!(
            provider.models().retrieve(id).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    for (cursor, kind) in [
        ("private-cursor", ErrorKind::Unsupported),
        (" ", ErrorKind::InvalidInput),
    ] {
        let error = provider
            .list_models_page(
                ModelListRequest::new().with_cursor(cursor),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        assert!(!format!("{error:?}").contains("private-cursor"));
    }
    let cancellation = Cancellation::new();
    cancellation.cancel();
    let options = CallOptions::default().with_cancellation(cancellation);
    let error = provider
        .list_models_page(ModelListRequest::new(), options)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    let expired = CallOptions::default().with_deadline(Instant::now());
    let error = provider
        .models()
        .retrieve_with_options("future", expired)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Timeout);
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn rejected_requests_preserve_openai_classification_and_redact_bodies() {
    for (status, kind) in [
        (401, ErrorKind::Authentication),
        (403, ErrorKind::Authorization),
        (404, ErrorKind::Provider),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(status)
                    .set_body_json(json!({"error":{"message":"private-body"}})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let error = probe_catalog_connection(&provider(&server), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        assert_eq!(error.status(), Some(status));
        assert!(!format!("{error} {error:?}").contains("private-"));
    }
}

#[tokio::test]
async fn malformed_or_oversized_lists_fail_even_when_probing() {
    for body in [
        json!({}),
        json!([[{"id":"model"}]]),
        json!({"object":"wrong", "data":[]}),
        json!({"data":[["id", "model", null, null, null]]}),
        json!({"data":{}}),
        json!({"data":[{"id":"valid"},{"id":" "}]}),
        json!({"data":[{"id":"private-id", "created":"private-value"}]}),
        json!({"data": vec![json!({"id":"model"}); DEFAULT_MODEL_LIST_MAX_MODELS + 1]}),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .expect(1)
            .mount(&server)
            .await;
        let error = probe_catalog_connection(&provider(&server), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        assert!(!format!("{error} {error:?}").contains("private-"));
    }
}

#[tokio::test]
async fn server_has_more_and_provider_options_fail_closed() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{ "id": "gpt-6.3-astra" }],
            "has_more": true
        })))
        .expect(2)
        .mount(&server)
        .await;
    let provider = provider(&server);

    let probe = probe_catalog_connection(&provider, CallOptions::default())
        .await
        .unwrap();
    assert!(probe.has_more);

    let err = list_all_models(
        &provider,
        CallOptions::default(),
        ModelListLimits::default(),
    )
    .await
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ResponseLimit);
    assert_eq!(
        err.context().provider.as_ref().map(|p| p.as_str()),
        Some("openai")
    );

    let model = provider.responses("gpt-6.3-astra").unwrap();
    let opts = CallOptions::default()
        .with_provider_options_for(
            &model,
            &siumai_provider_openai::OpenAiResponsesOptions::default(),
        )
        .unwrap();
    let err = provider.models().list_with_options(opts).await.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert_eq!(
        err.context().provider.as_ref().map(|p| p.as_str()),
        Some("openai")
    );
}
