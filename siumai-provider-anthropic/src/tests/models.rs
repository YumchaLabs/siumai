use std::time::Instant;

use serde_json::json;
use siumai_core::{
    CallOptions, Cancellation, ErrorKind, MAX_MODEL_LIST_PAGE_LIMIT, ModelListLimits,
    ModelListRequest, RemoteModelCatalog, list_all_models, probe_catalog_connection,
};
use wiremock::matchers::{header, method, path, query_param, query_param_is_missing};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::{API_VERSION, local_provider};
use crate::{
    AnthropicCredential, AnthropicModelInfo, AnthropicModelListPage, AnthropicModelListRequest,
    AnthropicModels, AnthropicProvider,
};

fn provider(server: &MockServer) -> AnthropicProvider {
    local_provider(server, AnthropicCredential::api_key("private-key"))
}

#[tokio::test]
async fn list_all_follows_encoded_last_id_and_preserves_creation_time() {
    let server = MockServer::start().await;
    let cursor = "future/a?b&c#%2F";
    let timestamp = "2024-01-01T08:00:00.125+08:00";
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("x-api-key", "private-key"))
        .and(header("anthropic-version", API_VERSION))
        .and(header("accept", "application/json"))
        .and(query_param("limit", "2"))
        .and(query_param_is_missing("after_id"))
        .and(query_param_is_missing("before_id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{
                "id": "claude-future",
                "display_name": "Claude Future",
                "created_at": timestamp,
                "type": "model"
            }, {"id": cursor}],
            "first_id": "claude-future",
            "last_id": cursor,
            "has_more": true
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(query_param("limit", "2"))
        .and(query_param("after_id", cursor))
        .and(query_param_is_missing("before_id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data":[{"id":"last", "created_at":"unknown"}], "last_id":"last", "has_more":false
        })))
        .expect(1)
        .mount(&server)
        .await;
    let models = list_all_models(
        &provider(&server),
        CallOptions::default(),
        ModelListLimits::default().with_page_size(2),
    )
    .await
    .unwrap();
    assert_eq!(
        models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["claude-future", cursor, "last"]
    );
    assert_eq!(models[0].display_name.as_deref(), Some("Claude Future"));
    assert_eq!(models[0].owned_by.as_deref(), Some("anthropic"));
    assert_eq!(models[0].created_at, Some(1_704_067_200));
    assert_eq!(models[0].provider["created_at_rfc3339"], timestamp);
    assert_eq!(models[1].created_at, None);
    assert!(!models[1].provider.contains_key("created_at_rfc3339"));
    assert_eq!(models[2].created_at, None);
    assert_eq!(models[2].provider["created_at_rfc3339"], "unknown");
}

#[tokio::test]
async fn probe_requests_one_model_without_a_cursor() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(query_param("limit", "1"))
        .and(query_param_is_missing("after_id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data":[{"id":"sample"}], "last_id":"sample", "has_more":true
        })))
        .expect(1)
        .mount(&server)
        .await;
    let probe = probe_catalog_connection(&provider(&server), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(probe.provider_id.as_str(), "anthropic");
    assert_eq!(probe.sample_model_id.unwrap().as_str(), "sample");
    assert_eq!(probe.observed_model_count, 1);
    assert!(probe.has_more);
}

#[tokio::test]
async fn missing_or_invalid_continuation_fails_closed_as_protocol_violation() {
    for body in [
        json!({"data":[], "has_more":true}),
        json!({"data":[], "last_id":"", "has_more":true}),
        json!({"data":[], "last_id":"\n", "has_more":true}),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .expect(2)
            .mount(&server)
            .await;
        let provider = provider(&server);
        let page_err = provider
            .list_models_page(ModelListRequest::new(), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(page_err.kind(), ErrorKind::ProtocolViolation);
        assert_eq!(
            page_err.context().provider.as_ref().map(|p| p.as_str()),
            Some("anthropic")
        );
        let error = list_all_models(
            &provider,
            CallOptions::default(),
            ModelListLimits::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        assert_eq!(
            error.context().provider.as_ref().map(|p| p.as_str()),
            Some("anthropic")
        );
        assert!(
            server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .all(|r| r.url.query().is_none())
        );
    }
}

#[tokio::test]
async fn native_pagination_and_retrieval_keep_opaque_identifiers_and_redact_metadata() {
    let server = MockServer::start().await;
    let id = "private/a?b#%2F";
    let model = json!({
        "id": id,
        "display_name": "private-label",
        "created_at": "1970-01-01T00:00:01Z",
        "type": "model",
        "future": "private-extra"
    });
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(query_param("before_id", id))
        .and(query_param_is_missing("after_id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data":[model], "first_id":id, "last_id":id, "has_more":false
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models/private%2Fa%3Fb%23%252F"))
        .and(header("x-api-key", "private-key"))
        .and(header("anthropic-version", API_VERSION))
        .respond_with(ResponseTemplate::new(200).set_body_json(model))
        .expect(1)
        .mount(&server)
        .await;
    let models: AnthropicModels = provider(&server).models();
    let request = AnthropicModelListRequest::new().with_before_id(id);
    assert!(!format!("{request:?} {models:?}").contains("private"));
    let page: AnthropicModelListPage = models.list(request).await.unwrap();
    let model: AnthropicModelInfo = models.retrieve(id).await.unwrap();
    assert_eq!(model, page.data[0]);
    assert_eq!(model.id, id);
    assert_eq!(model.object_type.as_deref(), Some("model"));
    assert_eq!(model.extra["future"], "private-extra");
    assert_eq!(model.created_at_unix_seconds(), Some(1));
    assert_eq!(page.first_id.as_deref(), Some(id));
    assert_eq!(page.last_id.as_deref(), Some(id));
    assert!(!format!("{page:?} {model:?}").contains("private"));
}

#[tokio::test]
async fn validation_and_call_options_precede_dispatch() {
    let server = MockServer::start().await;
    let provider = provider(&server);
    let models = provider.models();
    for id in ["", " ", "x\ny", "..", &"x".repeat(513)] {
        assert_eq!(
            models.retrieve(id).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    for request in [
        AnthropicModelListRequest::new().with_limit(0),
        AnthropicModelListRequest::new().with_limit(1001),
        AnthropicModelListRequest::new().with_before_id(" "),
        AnthropicModelListRequest::new().with_after_id("x\ny"),
    ] {
        assert_eq!(
            models.list(request).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let cancellation = Cancellation::new();
    cancellation.cancel();
    let options = CallOptions::default().with_cancellation(cancellation);
    let error = provider
        .list_models_page(ModelListRequest::new().with_limit(0), options.clone())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    let error = provider
        .list_models_page(ModelListRequest::new(), options)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    let expired = CallOptions::default().with_deadline(Instant::now());
    let error = models
        .retrieve_with_options("future", expired)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Timeout);
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn rejected_requests_preserve_anthropic_classification_and_redact_bodies() {
    for (status, kind) in [
        (401, ErrorKind::Authentication),
        (403, ErrorKind::Authorization),
        (404, ErrorKind::InvalidInput),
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
async fn malformed_or_excessive_pages_are_protocol_violations() {
    let oversized = vec![json!({"id":"model"}); MAX_MODEL_LIST_PAGE_LIMIT as usize + 1];
    for body in [
        "{private-body".to_owned(),
        json!([[], null, null, false]).to_string(),
        json!({"data":[["id",null,null,null]], "has_more":false}).to_string(),
        json!({"has_more":false}).to_string(),
        json!({"data":{}, "has_more":false}).to_string(),
        json!({"data":[{"id":""}], "has_more":false}).to_string(),
        json!({"data":oversized, "has_more":false}).to_string(),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "application/json"))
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
