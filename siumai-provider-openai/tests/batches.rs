use std::collections::BTreeMap;
use std::error::Error as _;
use std::time::Duration;

use futures_util::StreamExt;
use serde_json::{Value, json};
use siumai_core::{CallOptions, Cancellation, Error, ErrorKind, ReplayDomain, ReplayDomainId};
use siumai_provider_openai::resources::{
    OpenAiBatchCompletionWindow, OpenAiBatchCreateRequest, OpenAiBatchEndpoint,
    OpenAiBatchListOptions, OpenAiBatchStatus, OpenAiFileExpiresAfter, OpenAiFileUpload,
    OpenAiFileUploadPurpose, OpenAiResourceCodecError,
};
use siumai_provider_openai::{OpenAiCredential, OpenAiProvider, OpenAiProviderBuilder};
use siumai_transport::{
    EndpointConfig, ProviderHttpTransportSettings, RequestBuildError, RetryPolicy, TransportLimits,
};
use wiremock::matchers::{
    body_json, body_string, header, method, path, query_param, query_param_is_missing,
};
use wiremock::{Mock, MockServer, ResponseTemplate};

const AUTH_CANARY: &str = "batch-fixture-key";
const PRIVATE_RESPONSE: &str = "batch-private-response-canary";

fn provider(server: &MockServer) -> OpenAiProviderBuilder {
    OpenAiProvider::builder(OpenAiCredential::api_key(AUTH_CANARY))
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("openai-batches-fixture").unwrap(),
        ))
}

fn create_request() -> OpenAiBatchCreateRequest {
    OpenAiBatchCreateRequest::new("file_input", OpenAiBatchEndpoint::Responses)
}

fn batch_payload(id: &str, status: &str) -> Value {
    json!({
        "id": id,
        "object": "batch",
        "input_file_id": "file_input",
        "endpoint": "/v1/responses",
        "completion_window": "24h",
        "status": status,
        "created_at": 1_714_501_000
    })
}

fn assert_redacted(error: &Error, sentinel: &str) {
    assert!(!error.to_string().contains(sentinel));
    assert!(!format!("{error:?}").contains(sentinel));
    assert!(!serde_json::to_string(error).unwrap().contains(sentinel));
    if let Some(source) = error.source() {
        assert!(!source.to_string().contains(sentinel));
        assert!(!format!("{source:?}").contains(sentinel));
    }
}

#[tokio::test]
async fn create_sends_typed_json_to_the_batches_route() {
    let server = MockServer::start().await;
    let mut response = batch_payload("batch_123", "validating");
    response["endpoint"] = json!("/v1/images/edits");
    response["future_field"] = json!({"future_value": 12});
    let metadata = BTreeMap::from([
        ("界".repeat(22), "short".to_owned()),
        ("界".repeat(64), "🦀".repeat(512)),
    ]);
    Mock::given(method("POST"))
        .and(path("/v1/batches"))
        .and(header("accept", "application/json"))
        .and(header("authorization", format!("Bearer {AUTH_CANARY}")))
        .and(header("content-type", "application/json"))
        .and(body_json(json!({
            "input_file_id": "file_input",
            "endpoint": "/v1/images/edits",
            "completion_window": "24h",
            "metadata": metadata,
            "output_expires_after": {"anchor": "created_at", "seconds": 3600}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response))
        .expect(1)
        .mount(&server)
        .await;

    let batches = provider(&server).build().unwrap().batches();
    let request = OpenAiBatchCreateRequest::new("file_input", OpenAiBatchEndpoint::ImageEdits)
        .with_metadata(metadata)
        .with_output_expiration(OpenAiFileExpiresAfter::after_created(3_600));
    let created = batches
        .create_with_options(request, CallOptions::default())
        .await
        .unwrap();

    assert_eq!(created.id, "batch_123");
    assert_eq!(created.status, OpenAiBatchStatus::Validating);
    assert_eq!(created.endpoint, OpenAiBatchEndpoint::ImageEdits);
    assert_eq!(created.extra["future_field"]["future_value"], 12);
    assert!(!format!("{batches:?}").contains(AUTH_CANARY));
}

#[tokio::test]
async fn valid_metadata_still_obeys_the_transport_request_byte_limit() {
    let server = MockServer::start().await;
    let settings = ProviderHttpTransportSettings::default()
        .with_limits(TransportLimits {
            max_request_bytes: 256,
            ..TransportLimits::default()
        })
        .unwrap();
    let batches = provider(&server)
        .with_http_transport_settings(settings)
        .build()
        .unwrap()
        .batches();
    let metadata = BTreeMap::from([("界".repeat(22), "界".repeat(512))]);
    let error = batches
        .create(create_request().with_metadata(metadata))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(matches!(
        error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<RequestBuildError>(),
        Some(RequestBuildError::BodyTooLarge { maximum: 256 })
    ));
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn official_create_rejects_unsupported_paths_before_transport() {
    let batches = OpenAiProvider::builder(OpenAiCredential::api_key(AUTH_CANARY))
        .build()
        .unwrap()
        .batches();
    let cancellation = Cancellation::new();
    cancellation.cancel();
    let options = CallOptions::default().with_cancellation(cancellation);
    let request = OpenAiBatchCreateRequest::new(
        "file_input",
        OpenAiBatchEndpoint::Custom("/v1/files".into()),
    );
    let error = batches
        .create_with_options(request, options.clone())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(error.message().contains("documented endpoint"));
    let error = batches
        .create_with_options(create_request(), options)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
}

#[tokio::test]
async fn create_preserves_a_checked_future_endpoint_in_the_body() {
    let server = MockServer::start().await;
    let endpoint = "/v1/future-batch-endpoint/run";
    let mut response = batch_payload("batch_future", "validating");
    response["endpoint"] = json!(endpoint);
    Mock::given(method("POST"))
        .and(path("/v1/batches"))
        .and(body_json(json!({
            "input_file_id": "file_input",
            "endpoint": endpoint,
            "completion_window": "24h"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response))
        .expect(1)
        .mount(&server)
        .await;

    let batches = provider(&server).build().unwrap().batches();
    let endpoint = OpenAiBatchEndpoint::Custom(endpoint.into());
    let created = batches
        .create(OpenAiBatchCreateRequest::new(
            "file_input",
            endpoint.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(created.endpoint, endpoint);
}

#[tokio::test]
async fn retrieve_and_cancel_encode_each_batch_id_as_one_path_segment() {
    let server = MockServer::start().await;
    let id = "batch/part\\name?view#fragment%2F%252F资源";
    let retrieve_path =
        "/v1/batches/batch%2Fpart%5Cname%3Fview%23fragment%252F%25252F%E8%B5%84%E6%BA%90";
    Mock::given(method("GET"))
        .and(path(retrieve_path))
        .and(body_string(""))
        .respond_with(ResponseTemplate::new(200).set_body_json(batch_payload(id, "in_progress")))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{retrieve_path}/cancel")))
        .and(body_string(""))
        .respond_with(ResponseTemplate::new(200).set_body_json(batch_payload(id, "cancelling")))
        .expect(1)
        .mount(&server)
        .await;

    let batches = provider(&server).build().unwrap().batches();
    let batch = batches.retrieve(id).await.unwrap();
    assert_eq!(batch.id, id);
    assert_eq!(batch.status, OpenAiBatchStatus::InProgress);
    let cancelling = batches.cancel(id).await.unwrap();
    assert_eq!(cancelling.status, OpenAiBatchStatus::Cancelling);
}

#[tokio::test]
async fn list_sends_a_single_encoded_cursor_and_returns_one_page() {
    let server = MockServer::start().await;
    let cursor = "batch/a&limit=99#%2F资源";
    Mock::given(method("GET"))
        .and(path("/v1/batches"))
        .and(query_param("after", cursor))
        .and(query_param("limit", "100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [batch_payload("batch_next", "future_state")],
            "first_id": "batch_next",
            "last_id": "batch_next",
            "has_more": true,
            "future_page_field": "private-page-data"
        })))
        .expect(1)
        .mount(&server)
        .await;

    let options = OpenAiBatchListOptions {
        after: Some(cursor.into()),
        limit: Some(100),
    };
    assert!(!format!("{options:?}").contains(cursor));
    let batches = provider(&server).build().unwrap().batches();
    let page = batches.list(options).await.unwrap();
    assert!(page.has_more);
    assert_eq!(page.first_id.as_deref(), Some("batch_next"));
    assert_eq!(page.last_id.as_deref(), Some("batch_next"));
    assert_eq!(
        page.data[0].status,
        OpenAiBatchStatus::Unknown("future_state".into())
    );
    assert_eq!(page.extra["future_page_field"], "private-page-data");
    assert!(!format!("{page:?}").contains("private-page-data"));
}

#[tokio::test]
async fn invalid_create_requests_fail_before_transport() {
    let server = MockServer::start().await;
    let batches = provider(&server).build().unwrap().batches();
    for id in [String::new(), "file\nprivate-input".into(), "x".repeat(513)] {
        let request = OpenAiBatchCreateRequest::new(id, OpenAiBatchEndpoint::Responses);
        let error = batches.create(request).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_redacted(&error, "private-input");
    }

    let request = OpenAiBatchCreateRequest::new(
        "file_input",
        OpenAiBatchEndpoint::Custom("/v1/path?secret=private-endpoint".into()),
    );
    let error = batches.create(request).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(
        error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<OpenAiResourceCodecError>(),
        Some(&OpenAiResourceCodecError::InvalidBatchEndpoint),
    );
    assert_redacted(&error, "private-endpoint");

    let request = OpenAiBatchCreateRequest {
        completion_window: OpenAiBatchCompletionWindow::Unknown("8h".into()),
        ..create_request()
    };
    assert_eq!(
        batches.create(request).await.unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    for metadata in [
        (0..17).map(|i| (i.to_string(), "x".into())).collect(),
        BTreeMap::from([(String::new(), "x".into())]),
        BTreeMap::from([("x".repeat(65), "x".into())]),
        BTreeMap::from([("k".into(), "x".repeat(513))]),
        BTreeMap::from([("界".repeat(65), "x".into())]),
        BTreeMap::from([("k".into(), "🦀".repeat(513))]),
    ] {
        let error = batches
            .create(create_request().with_metadata(metadata))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    for seconds in [3_599, 2_592_001] {
        let request =
            create_request().with_output_expiration(OpenAiFileExpiresAfter::after_created(seconds));
        assert_eq!(
            batches.create(request).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn invalid_batch_ids_cursors_and_page_sizes_fail_before_transport() {
    let server = MockServer::start().await;
    let batches = provider(&server).build().unwrap().batches();
    let oversized_id = "x".repeat(513);
    for id in ["", "..", "batch\nprivate-id", oversized_id.as_str()] {
        let retrieve_error = batches.retrieve(id).await.unwrap_err();
        let cancel_error = batches.cancel(id).await.unwrap_err();
        assert_eq!(retrieve_error.kind(), ErrorKind::InvalidInput);
        assert_eq!(cancel_error.kind(), ErrorKind::InvalidInput);
        assert_redacted(&retrieve_error, "private-id");
        assert_redacted(&cancel_error, "private-id");
    }
    for after in [
        String::new(),
        "batch\nprivate-cursor".into(),
        "x".repeat(513),
    ] {
        let options = OpenAiBatchListOptions {
            after: Some(after),
            limit: None,
        };
        let error = batches.list(options).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_redacted(&error, "private-cursor");
    }
    for limit in [0, 101] {
        let options = OpenAiBatchListOptions {
            after: None,
            limit: Some(limit),
        };
        assert_eq!(
            batches.list(options).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn replay_policy_controls_http_attempt_counts_by_operation() {
    let server = MockServer::start().await;
    let unavailable = ResponseTemplate::new(503)
        .insert_header("x-private-data", PRIVATE_RESPONSE)
        .set_body_json(json!({"error": {"type": "server_error", "message": PRIVATE_RESPONSE}}));
    Mock::given(method("GET"))
        .and(path("/v1/batches"))
        .and(query_param_is_missing("after"))
        .and(query_param_is_missing("limit"))
        .respond_with(unavailable.clone())
        .expect(2)
        .mount(&server)
        .await;
    for (verb, route, attempts) in [
        ("POST", "/v1/batches", 1),
        ("GET", "/v1/batches/batch_123", 2),
        ("POST", "/v1/batches/batch_123/cancel", 1),
    ] {
        Mock::given(method(verb))
            .and(path(route))
            .respond_with(unavailable.clone())
            .expect(attempts)
            .mount(&server)
            .await;
    }
    let retry = RetryPolicy::new(2)
        .unwrap()
        .with_backoff(Duration::ZERO, Duration::ZERO)
        .with_jitter(false);
    let settings = ProviderHttpTransportSettings::default().with_retry_policy(retry);
    let batches = provider(&server)
        .with_http_transport_settings(settings)
        .build()
        .unwrap()
        .batches();

    for error in [
        batches.create(create_request()).await.unwrap_err(),
        batches.retrieve("batch_123").await.unwrap_err(),
        batches.cancel("batch_123").await.unwrap_err(),
        batches
            .list(OpenAiBatchListOptions::default())
            .await
            .unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::Unavailable);
        assert_eq!(error.diagnostics().unwrap().status(), Some(503));
        let (headers, body) = error.sensitive_response().unwrap().expose();
        assert_eq!(headers["x-private-data"], PRIVATE_RESPONSE);
        let body: Value = serde_json::from_slice(body).unwrap();
        assert_eq!(body["error"]["message"], PRIVATE_RESPONSE);
        assert_redacted(&error, PRIVATE_RESPONSE);
        assert_redacted(&error, AUTH_CANARY);
    }
}

#[tokio::test]
async fn batch_and_page_decoding_require_the_official_object_tags() {
    let server = MockServer::start().await;
    let mut batch = batch_payload("batch_123", "completed");
    batch["object"] = json!(PRIVATE_RESPONSE);
    Mock::given(method("GET"))
        .and(path("/v1/batches/batch_123"))
        .respond_with(ResponseTemplate::new(200).set_body_json(batch))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/batches"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": PRIVATE_RESPONSE, "data": [], "has_more": false,
        })))
        .expect(1)
        .mount(&server)
        .await;
    let batches = provider(&server).build().unwrap().batches();
    for error in [
        batches.retrieve("batch_123").await.unwrap_err(),
        batches
            .list(OpenAiBatchListOptions::default())
            .await
            .unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert_redacted(&error, PRIVATE_RESPONSE);
    }
}

#[tokio::test]
async fn batch_file_upload_checks_jsonl_filename_and_media_type() {
    let server = MockServer::start().await;
    let data = b"{\"custom_id\":\"example\"}\n";
    Mock::given(method("POST"))
        .and(path("/v1/files"))
        .and(|request: &wiremock::Request| {
            let body = String::from_utf8_lossy(&request.body);
            body.contains("filename=\"input.jsonl\"")
                && body.contains("application/x-ndjson")
                && body.contains("name=\"purpose\"\r\n\r\nbatch")
        })
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "file_input", "object": "file", "filename": "input.jsonl",
            "purpose": "batch", "created_at": 1, "bytes": data.len(),
        })))
        .expect(1)
        .mount(&server)
        .await;
    let files = provider(&server).build().unwrap().files();
    let upload = |filename, mime| {
        OpenAiFileUpload::new(
            filename,
            mime,
            data.to_vec(),
            OpenAiFileUploadPurpose::Batch,
        )
    };
    for invalid in [
        upload("input.json", "application/x-ndjson"),
        upload("input.jsonl", "image/png"),
    ] {
        assert_eq!(
            files.upload(invalid).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());
    assert_eq!(
        files
            .upload(upload("input.jsonl", "application/x-ndjson"))
            .await
            .unwrap()
            .id,
        "file_input"
    );
}

#[tokio::test]
async fn batch_file_download_streams_bytes_and_retains_transport_limits_and_errors() {
    let server = MockServer::start().await;
    let data = b"{\"custom_id\":\"example\"}\n";
    for (file, response) in [
        (
            "file_output",
            ResponseTemplate::new(200).set_body_bytes(data.to_vec()),
        ),
        (
            "file_large",
            ResponseTemplate::new(200).set_body_bytes(vec![0; 513]),
        ),
        (
            "file_missing",
            ResponseTemplate::new(404)
                .set_body_json(json!({"error": {"message": PRIVATE_RESPONSE}})),
        ),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/v1/files/{file}/content")))
            .and(header("accept", "application/octet-stream"))
            .respond_with(response)
            .expect(1)
            .mount(&server)
            .await;
    }
    let settings = ProviderHttpTransportSettings::default()
        .with_limits(TransportLimits {
            max_response_bytes: 512,
            ..TransportLimits::default()
        })
        .unwrap();
    let files = provider(&server)
        .with_http_transport_settings(settings)
        .build()
        .unwrap()
        .files();
    let mut stream = files.content_stream("file_output").await.unwrap();
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        body.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(body, data);
    assert_eq!(
        files.content_stream("file_large").await.unwrap_err().kind(),
        ErrorKind::ResponseLimit
    );
    let error = files.content_stream("file_missing").await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Provider);
    assert_eq!(error.diagnostics().unwrap().status(), Some(404));
    assert_redacted(&error, PRIVATE_RESPONSE);
}

#[tokio::test]
async fn malformed_success_retains_the_parser_source_with_redacted_diagnostics() {
    let server = MockServer::start().await;
    let mut malformed = batch_payload("batch_123", "validating");
    malformed["created_at"] = json!(PRIVATE_RESPONSE);
    Mock::given(method("GET"))
        .and(path("/v1/batches/batch_123"))
        .respond_with(ResponseTemplate::new(200).set_body_json(malformed))
        .expect(1)
        .mount(&server)
        .await;

    let batches = provider(&server).build().unwrap().batches();
    let error = batches.retrieve("batch_123").await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
    assert_eq!(
        error.context().provider.as_ref().unwrap().as_str(),
        "openai"
    );
    let source = error.sensitive_source().unwrap().expose();
    assert!(
        source
            .downcast_ref::<serde_json::Error>()
            .unwrap()
            .is_data()
    );
    assert_redacted(&error, PRIVATE_RESPONSE);
}

#[tokio::test]
async fn response_byte_limit_applies_before_decoding_future_fields() {
    let server = MockServer::start().await;
    let mut payload = batch_payload("batch_123", "completed");
    payload["future_field"] = json!(PRIVATE_RESPONSE.repeat(256));
    Mock::given(method("GET"))
        .and(path("/v1/batches/batch_123"))
        .respond_with(ResponseTemplate::new(200).set_body_json(payload))
        .expect(1)
        .mount(&server)
        .await;

    let settings = ProviderHttpTransportSettings::default()
        .with_limits(TransportLimits {
            max_response_bytes: 256,
            ..TransportLimits::default()
        })
        .unwrap();
    let batches = provider(&server)
        .with_http_transport_settings(settings)
        .build()
        .unwrap()
        .batches();
    let error = batches.retrieve("batch_123").await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert!(error.diagnostics().unwrap().body_truncated());
    assert_redacted(&error, PRIVATE_RESPONSE);
}
