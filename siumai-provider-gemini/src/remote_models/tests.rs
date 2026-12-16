use serde_json::{Value, json};
use siumai_core::{
    CallOptions, Cancellation, ErrorKind, ModelListLimits, ModelListRequest, RemoteModelCatalog,
    ReplayDomain, ReplayDomainId, list_all_models, probe_catalog_connection,
};
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings, TransportLimits};
use wiremock::matchers::{header, method};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::{
    GeminiCredential, GeminiModelListRequest, GeminiProvider, GeminiProviderBuilder, request_target,
};

fn builder(server: &MockServer, prefix: &str) -> GeminiProviderBuilder {
    GeminiProvider::builder(GeminiCredential::api_key("private-key"))
        .with_endpoint(EndpointConfig::local_explicit(format!("{}{prefix}", server.uri())).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("models-fixture").unwrap(),
        ))
}

fn model() -> Value {
    json!({
        "name": "models/gemini-3.8-flash", "displayName": "private-display",
        "description": "private-description", "version": "private-version",
        "inputTokenLimit": 1048576, "outputTokenLimit": 65536,
        "supportedGenerationMethods": ["generateContent", "private-method"], "thinking": false
    })
}

async fn mount(server: &MockServer, target: &str, response: ResponseTemplate) {
    Mock::given(method("GET"))
        .and(request_target(target.to_owned()))
        .and(header("x-goog-api-key", "private-key"))
        .respond_with(response)
        .expect(1)
        .mount(server)
        .await;
}

#[tokio::test]
async fn catalog_preserves_prefix_and_paginates_with_opaque_tokens() {
    let server = MockServer::start().await;
    let provider = builder(&server, "/gateway/google/").build().unwrap();
    mount(
        &server,
        "/gateway/google/v1beta/models?pageSize=1000",
        ResponseTemplate::new(200).set_body_json(json!({
            "models": [model()], "nextPageToken": "private-token /+&="
        })),
    )
    .await;
    mount(
        &server,
        "/gateway/google/v1beta/models?pageSize=1000&pageToken=private-token%20%2F%2B%26%3D",
        ResponseTemplate::new(200).set_body_json(json!({
            "models": [{"name":"models/future-model"}], "nextPageToken":""
        })),
    )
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
    assert_eq!(first.id.as_str(), "gemini-3.8-flash");
    assert_eq!(first.owned_by.as_deref(), Some("google"));
    assert_eq!(first.display_name.as_deref(), Some("private-display"));
    assert_eq!(first.provider["raw_name"], "models/gemini-3.8-flash");
    assert_eq!(first.provider["version"], "private-version");
    assert_eq!(first.provider["input_token_limit"], 1048576);
    assert_eq!(first.provider["output_token_limit"], 65536);
    assert_eq!(
        first.provider["supported_generation_methods"],
        model()["supportedGenerationMethods"]
    );
    assert_eq!(first.provider["thinking"], false);
    assert!(!format!("{first:?}").contains("private-"));
    assert_eq!(models[1].id.as_str(), "future-model");
    assert_eq!(models[1].provider.len(), 1);
}

#[tokio::test]
async fn probe_requests_one_model_and_empty_object_finishes_listing() {
    let server = MockServer::start().await;
    let provider = builder(&server, "").build().unwrap();
    mount(
        &server,
        "/v1beta/models?pageSize=1",
        ResponseTemplate::new(200).set_body_json(json!({
            "models": [model()], "nextPageToken": "private-next"
        })),
    )
    .await;
    mount(
        &server,
        "/v1beta/models",
        ResponseTemplate::new(200).set_body_json(json!({})),
    )
    .await;
    let probe = probe_catalog_connection(&provider, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(probe.provider_id.as_str(), "google");
    assert_eq!(probe.sample_model_id.unwrap().as_str(), "gemini-3.8-flash");
    assert!(probe.has_more);
    let page = provider
        .list_models_page(ModelListRequest::new(), CallOptions::default())
        .await
        .unwrap();
    assert!(page.models.is_empty());
    assert!(page.next_cursor.is_none());
    assert!(!page.has_more);
}

#[tokio::test]
async fn native_list_and_get_normalize_resource_names_and_redact_payloads() {
    let server = MockServer::start().await;
    let models = builder(&server, "/proxy").build().unwrap().models();
    mount(
        &server,
        "/proxy/v1beta/models?pageSize=2&pageToken=private-token",
        ResponseTemplate::new(200).set_body_json(json!({
            "models": [model()], "nextPageToken": "private-next"
        })),
    )
    .await;
    mount(
        &server,
        "/proxy/v1beta/models/gemini-3.8-flash",
        ResponseTemplate::new(200).set_body_json(model()),
    )
    .await;
    mount(
        &server,
        "/proxy/v1beta/models/a%2Fb%3Fc%23d%252F",
        ResponseTemplate::new(200).set_body_json(json!({ "name": "models/a/b?c#d%2F" })),
    )
    .await;
    let request = GeminiModelListRequest::new()
        .with_page_size(2)
        .unwrap()
        .with_page_token("private-token")
        .unwrap();
    assert!(!format!("{models:?} {request:?}").contains("private-"));
    let page = models.list(request).await.unwrap();
    assert_eq!(page.next_page_token.as_deref(), Some("private-next"));
    let info = models.get(&page.models[0].name).await.unwrap();
    assert_eq!(info, page.models[0]);
    assert_eq!(info.name, "models/gemini-3.8-flash");
    assert_eq!(info.model_id.as_str(), "gemini-3.8-flash");
    assert_eq!(info.description.as_deref(), Some("private-description"));
    assert_eq!(info.thinking, Some(false));
    assert!(!format!("{page:?} {info:?}").contains("private-"));
    let opaque = models
        .get_with_options("a/b?c#d%2F", CallOptions::default())
        .await
        .unwrap();
    assert_eq!(opaque.model_id.as_str(), "a/b?c#d%2F");
}

#[tokio::test]
async fn invalid_inputs_and_cancelled_calls_never_reach_transport() {
    let server = MockServer::start().await;
    let provider = builder(&server, "").build().unwrap();
    for id in [
        "",
        "models/",
        "models/..",
        " ",
        "bad\nmodel",
        &"x".repeat(2049),
    ] {
        assert_eq!(
            provider.models().get(id).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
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
    let cancel = Cancellation::new();
    cancel.cancel();
    let options = CallOptions::default().with_cancellation(cancel);
    assert_eq!(
        provider
            .models()
            .get_with_options("future", options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Cancelled
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn malformed_pages_are_protocol_violations() {
    let server = MockServer::start().await;
    let provider = builder(&server, "").build().unwrap();
    for (index, body) in [
        json!(null),
        json!([]),
        json!([[]]),
        json!({"models": null}),
        json!({"models": {}}),
        json!({"models": [{"name": "models/"}]}),
        json!({"models": [["hidden"]]}),
        json!({"nextPageToken": "private-\n"}),
        json!({"nextPageToken": "/".repeat(3000)}),
    ]
    .into_iter()
    .enumerate()
    {
        let size = index as u32 + 1;
        mount(
            &server,
            &format!("/v1beta/models?pageSize={size}"),
            ResponseTemplate::new(200).set_body_json(body),
        )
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
    let provider = builder(&server, "")
        .with_http_transport_settings(settings)
        .build()
        .unwrap();
    for (status, kind) in [
        (401, ErrorKind::Authentication),
        (403, ErrorKind::Authorization),
        (404, ErrorKind::Provider),
    ] {
        mount(
            &server,
            &format!("/v1beta/models?pageSize={status}"),
            ResponseTemplate::new(status).set_body_string("private-body"),
        )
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
    mount(
        &server,
        "/v1beta/models",
        ResponseTemplate::new(200).set_body_json(json!({"models": [model()]})),
    )
    .await;
    let error = provider
        .models()
        .list(GeminiModelListRequest::new())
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
    let provider = builder(&server, "")
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default().with_retry_policy(retry),
        )
        .build()
        .unwrap();
    Mock::given(method("GET"))
        .and(request_target("/v1beta/models?pageSize=1"))
        .and(header("x-goog-api-key", "private-key"))
        .respond_with(ResponseTemplate::new(503))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    mount(
        &server,
        "/v1beta/models?pageSize=1",
        ResponseTemplate::new(200).set_body_json(json!({})),
    )
    .await;
    let probe = probe_catalog_connection(&provider, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(probe.observed_model_count, 0);
}

#[tokio::test]
async fn http_200_error_and_foreign_dialect_objects_fail_as_protocol_violation() {
    for body in [
        json!({"error": {"message": "private-error"}}),
        json!({"data": [{"id": "gpt-6.3-astra"}]}),
        json!({"status": "ok"}),
        json!({"models": [], "error": {"code": 500}}),
    ] {
        let server = MockServer::start().await;
        mount(
            &server,
            "/v1beta/models?pageSize=1",
            ResponseTemplate::new(200).set_body_json(body),
        )
        .await;
        let error = probe_catalog_connection(
            &builder(&server, "").build().unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        assert_eq!(
            error.context().provider.as_ref().map(|p| p.as_str()),
            Some("google")
        );
        assert!(!format!("{error} {error:?}").contains("private-error"));
    }
}

#[test]
fn official_support_manifest_declares_models_native_claim_and_custom_endpoint_omits_it() {
    let official = GeminiProvider::builder(crate::GeminiCredential::api_key("test-key"))
        .build()
        .unwrap();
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
    let custom = GeminiProvider::builder(crate::GeminiCredential::api_key("test-key"))
        .with_endpoint(EndpointConfig::public_or_loopback("http://127.0.0.1:8080").unwrap())
        .with_replay_domain(siumai_core::ReplayDomain::custom(
            siumai_core::ReplayDomainId::new("custom").unwrap(),
        ))
        .build()
        .unwrap();
    assert!(custom.support_manifest().native_claims().is_empty());
}
