//! HTTP rejection handling for calls using OpenAI-family error envelopes.

use siumai_core::{Error, PublicDiagnosticText, ResponseDiagnostics};
use siumai_protocol_openai::openai_error::{classify_http_error, decode_error_metadata};
use siumai_transport::{TransportResponse, TransportStreamResponse};

use super::{
    CapturedResponse, diagnostic_header, public_provider_identifier, public_provider_param,
    status_diagnostics,
};

/// Decode and classify a rejected buffered OpenAI-family response.
pub fn response_error(response: TransportResponse, message: &'static str) -> Error {
    let response = CapturedResponse::from_response(response);
    let diagnostics = response.diagnostics();
    decode(response, message, diagnostics, public_provider_identifier)
}

/// Decode and classify a rejected stream setup response.
pub async fn stream_response_error(
    response: TransportStreamResponse,
    message: &'static str,
) -> Error {
    match CapturedResponse::from_stream(response).await {
        Ok(response) => {
            let diagnostics = response.diagnostics();
            decode(response, message, diagnostics, public_provider_identifier)
        }
        Err(error) => error,
    }
}

/// Decode a compatible resource's rejected response using bounded public metadata.
pub fn resource_error(response: TransportResponse, message: &'static str) -> Error {
    let response = CapturedResponse::from_response(response);
    let headers = response.headers();
    let mut diagnostics = status_diagnostics(response.status(), headers);
    if let Some(request_id) = diagnostic_header(headers, "x-request-id")
        .or_else(|| diagnostic_header(headers, "request-id"))
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    decode(response, message, diagnostics, public_provider_identifier)
}

fn decode(
    response: CapturedResponse,
    message: &'static str,
    mut diagnostics: ResponseDiagnostics,
    public: fn(&str) -> Option<PublicDiagnosticText>,
) -> Error {
    let metadata = decode_error_metadata(response.body());
    let code = metadata
        .as_ref()
        .and_then(|value| value.code())
        .and_then(public);
    let error_type = metadata
        .as_ref()
        .and_then(|value| value.error_type())
        .and_then(public);
    let param = metadata
        .as_ref()
        .and_then(|value| value.param())
        .and_then(public_provider_param);
    let kind = classify_http_error(
        response.status().as_u16(),
        code.as_ref().map(PublicDiagnosticText::as_str),
        error_type.as_ref().map(PublicDiagnosticText::as_str),
    );
    if let Some(code) = code {
        diagnostics = diagnostics.with_provider_code(code);
    }
    if let Some(error_type) = error_type {
        diagnostics = diagnostics.with_provider_type(error_type);
    }
    if let Some(param) = param {
        diagnostics = diagnostics.with_provider_param(param);
    }
    if let Some(metadata) = metadata.as_ref() {
        diagnostics = metadata.merge_retry_after(diagnostics);
    }
    response.into_error(kind, message, diagnostics)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime};

    use http::Method;
    use serde_json::json;
    use siumai_core::{CallOptions, ErrorKind};
    use siumai_transport::{EndpointConfig, ProviderTransport, RequestPlan, RequestTarget};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn http_error_preserves_metadata_and_both_retry_after_formats() {
        let server = MockServer::start().await;
        let transport =
            ProviderTransport::builder(EndpointConfig::local_explicit(server.uri()).unwrap())
                .build()
                .unwrap();
        let retry_at = httpdate::fmt_http_date(SystemTime::now() + Duration::from_secs(60));
        for (target, retry_after) in [("seconds", "7"), ("date", retry_at.as_str())] {
            Mock::given(method("GET"))
                .and(path(format!("/{target}")))
                .respond_with(
                    ResponseTemplate::new(429)
                        .insert_header("retry-after", retry_after)
                        .set_body_json(json!({"error": {
                            "code": "rate_limit_exceeded",
                            "type": "rate_limit_error",
                            "param": "messages[0].content",
                            "message": "private response details"
                        }})),
                )
                .expect(1)
                .mount(&server)
                .await;
            let plan = RequestPlan::new(Method::GET, RequestTarget::new(target).unwrap());
            let response = transport
                .execute(plan, CallOptions::default().without_retry())
                .await
                .unwrap();
            let error = response_error(response, "provider rejected the request");
            let diagnostics = error.diagnostics().unwrap();
            assert_eq!(error.kind(), ErrorKind::RateLimited);
            assert_eq!(diagnostics.status(), Some(429));
            assert_eq!(diagnostics.provider_code(), Some("rate_limit_exceeded"));
            assert_eq!(diagnostics.provider_type(), Some("rate_limit_error"));
            assert_eq!(diagnostics.provider_param(), Some("messages[0].content"));
            let delay = diagnostics.retry_after().unwrap();
            if target == "seconds" {
                assert_eq!(delay, Duration::from_secs(7));
            } else {
                assert!((Duration::ZERO..=Duration::from_secs(60)).contains(&delay));
                assert!(delay > Duration::ZERO);
            }
            assert!(!format!("{error:?}").contains("private response details"));
        }
    }

    #[tokio::test]
    async fn metadata_keys_stay_private_without_redacting_compatible_error_identifiers() {
        let server = MockServer::start().await;
        let transport =
            ProviderTransport::builder(EndpointConfig::local_explicit(server.uri()).unwrap())
                .build()
                .unwrap();
        for (index, (param, public)) in [
            ("metadata.customer-canary", Some("metadata")),
            ("input[0].metadata.customer-canary", Some("metadata")),
            ("metadata[123].customer-canary", Some("metadata")),
            ("metadata[customer-canary]", None),
            (
                "vendor_param[0].threshold",
                Some("vendor_param[0].threshold"),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let target = format!("metadata-{index}");
            Mock::given(method("GET"))
                .and(path(format!("/{target}")))
                .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error": {
                    "type": "vendor.request",
                    "code": "vendor-invalid-field",
                    "param": param
                }})))
                .expect(1)
                .mount(&server)
                .await;
            let plan = RequestPlan::new(Method::GET, RequestTarget::new(target).unwrap());
            let response = transport
                .execute(plan, CallOptions::default())
                .await
                .unwrap();
            let error = response_error(response, "provider rejected the request");
            let diagnostics = error.diagnostics().unwrap();
            assert_eq!(diagnostics.provider_param(), public);
            assert_eq!(diagnostics.provider_code(), Some("vendor-invalid-field"));
            assert_eq!(diagnostics.provider_type(), Some("vendor.request"));
            assert!(!format!("{error:?} {error}").contains("customer-canary"));
        }
        server.verify().await;
    }

    #[tokio::test]
    async fn private_param_and_non_identifier_resource_fields_are_dropped_from_public_diagnostics()
    {
        let server = MockServer::start().await;
        let transport =
            ProviderTransport::builder(EndpointConfig::local_explicit(server.uri()).unwrap())
                .build()
                .unwrap();
        Mock::given(method("GET"))
            .and(path("/private"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error": {
                "code": "bad code with secret",
                "type": "invalid request secret",
                "param": "messages[0].content = secret-prompt-canary",
                "message": "private message"
            }})))
            .expect(2)
            .mount(&server)
            .await;

        for use_resource in [false, true] {
            let plan = RequestPlan::new(Method::GET, RequestTarget::new("private").unwrap());
            let response = transport
                .execute(plan, CallOptions::default().without_retry())
                .await
                .unwrap();
            let error = if use_resource {
                resource_error(response, "resource rejected")
            } else {
                response_error(response, "provider rejected")
            };
            let diagnostics = error.diagnostics().unwrap();
            assert_eq!(diagnostics.provider_code(), None);
            assert_eq!(diagnostics.provider_type(), None);
            assert_eq!(diagnostics.provider_param(), None);
            let rendered = format!("{error:?} {error}");
            assert!(!rendered.contains("secret-prompt-canary"));
            assert!(!rendered.contains("bad code with secret"));
            assert!(
                String::from_utf8_lossy(error.sensitive_response().unwrap().expose().1)
                    .contains("secret-prompt-canary")
            );
        }
    }

    #[tokio::test]
    async fn http_error_merges_body_retry_after_and_retry_after_ms_header() {
        let server = MockServer::start().await;
        let transport =
            ProviderTransport::builder(EndpointConfig::local_explicit(server.uri()).unwrap())
                .build()
                .unwrap();

        Mock::given(method("POST"))
            .and(path("/body-retry"))
            .respond_with(ResponseTemplate::new(429).set_body_json(json!({
                "error": { "code": "rate_limit_exceeded", "retry_after_ms": 1750 }
            })))
            .expect(1)
            .mount(&server)
            .await;
        let resp = transport
            .execute(
                RequestPlan::new(Method::POST, RequestTarget::new("body-retry").unwrap()),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap();
        let err = response_error(resp, "rate limited");
        assert_eq!(err.kind(), ErrorKind::RateLimited);
        assert_eq!(err.retry_after(), Some(Duration::from_millis(1750)));

        Mock::given(method("POST"))
            .and(path("/header-ms"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "2")
                    .insert_header("retry-after-ms", "1250")
                    .set_body_json(json!({"error": {"code": "rate_limit_exceeded"}})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let resp = transport
            .execute(
                RequestPlan::new(Method::POST, RequestTarget::new("header-ms").unwrap()),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap();
        let err = response_error(resp, "rate limited");
        assert_eq!(err.retry_after(), Some(Duration::from_millis(1250)));
    }

    #[tokio::test]
    async fn stream_429_preserves_status_and_retry_after_when_error_body_truncates() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = socket.read(&mut buf).await;
            let _ = socket
                .write_all(
                    b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 5\r\nx-request-id: req-drop\r\nContent-Length: 4096\r\nConnection: close\r\n\r\n{\"error\":",
                )
                .await;
            let _ = socket.shutdown().await;
        });

        let transport = ProviderTransport::builder(
            EndpointConfig::local_explicit(format!("http://{addr}")).unwrap(),
        )
        .build()
        .unwrap();
        let resp = transport
            .execute_stream(
                RequestPlan::new(Method::POST, RequestTarget::new("stream").unwrap()),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap();
        let err = stream_response_error(resp, "stream rejected").await;
        let _ = server.await;
        assert_eq!(err.kind(), ErrorKind::RateLimited);
        assert_eq!(err.status(), Some(429));
        assert_eq!(err.retry_after(), Some(Duration::from_secs(5)));
        assert_eq!(err.request_id(), Some("req-drop"));
        assert!(err.diagnostics().unwrap().body_truncated());
    }
}
