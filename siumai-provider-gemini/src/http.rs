use std::collections::BTreeMap;

use futures::StreamExt;
use http::StatusCode;
use http::header::HeaderName;
use siumai_core::{Error, ErrorKind, PublicDiagnosticText, ResponseDiagnostics, SensitiveResponse};
use siumai_protocol_gemini::error::{classify_rpc_status, decode_rpc_error_body};
use siumai_transport::framing::SseFrameError;
use siumai_transport::{ResponseHeaders, TransportResponse, TransportStreamResponse};

const ERROR_CAPTURE_BYTES: usize = 64 * 1024;

pub(crate) fn response_error(response: TransportResponse, message: &'static str) -> Error {
    let (status, headers, body) = response.into_parts();
    build_response_error(
        status,
        headers,
        body[..body.len().min(ERROR_CAPTURE_BYTES)].to_vec(),
        body.len() > ERROR_CAPTURE_BYTES,
        message,
    )
}

pub(crate) async fn stream_response_error(
    response: TransportStreamResponse,
    message: &'static str,
) -> Error {
    let (status, headers, mut body) = response.into_parts();
    let mut captured = Vec::new();
    let mut truncated = false;
    while let Some(chunk) = body.next().await {
        let Ok(chunk) = chunk else {
            truncated = true;
            break;
        };
        let remaining = ERROR_CAPTURE_BYTES.saturating_sub(captured.len());
        if chunk.len() > remaining {
            captured.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        captured.extend_from_slice(&chunk);
    }
    build_response_error(status, headers, captured, truncated, message)
}

pub(crate) fn response_diagnostics(
    status: StatusCode,
    headers: &ResponseHeaders,
) -> ResponseDiagnostics {
    headers.diagnostics().with_status(status.as_u16())
}

pub(crate) fn response_request_id(headers: &ResponseHeaders) -> Option<String> {
    ["x-request-id", "x-goog-request-id"]
        .into_iter()
        .find_map(|name| {
            headers
                .get(&HeaderName::from_static(name))
                .and_then(|value| value.to_str().ok())
                .filter(|value| !value.is_empty() && value.len() <= 4 * 1024)
                .map(ToOwned::to_owned)
        })
}

pub(crate) fn sse_error(source: SseFrameError) -> Error {
    let kind = match source {
        SseFrameError::FrameTooLarge
        | SseFrameError::EventTooLarge
        | SseFrameError::TooManyEvents => ErrorKind::ResponseLimit,
        SseFrameError::InvalidUtf8 | SseFrameError::UnexpectedEof => ErrorKind::Protocol,
        _ => ErrorKind::Protocol,
    };
    Error::new(kind, "provider returned an invalid Gemini SSE stream").with_source(source)
}

fn build_response_error(
    status: StatusCode,
    headers: ResponseHeaders,
    body: Vec<u8>,
    truncated: bool,
    message: &'static str,
) -> Error {
    let rpc = decode_rpc_error_body(&body);
    let kind = match status.as_u16() {
        400 | 422 => ErrorKind::InvalidInput,
        401 => ErrorKind::Authentication,
        403 => ErrorKind::Authorization,
        429 => ErrorKind::RateLimited,
        408 | 504 => ErrorKind::Timeout,
        502 | 503 | 529 => ErrorKind::Unavailable,
        _ => rpc
            .as_ref()
            .and_then(|meta| meta.status())
            .and_then(classify_rpc_status)
            .unwrap_or(ErrorKind::Provider),
    };
    let mut diagnostics = response_diagnostics(status, &headers).with_body_truncated(truncated);
    if let Some(rpc) = rpc.as_ref() {
        if let Some(code) = rpc
            .status()
            .and_then(|status| PublicDiagnosticText::new(status).ok())
        {
            diagnostics = diagnostics.with_provider_code(code);
        }
        diagnostics = rpc.merge_retry_after(diagnostics);
    }
    Error::new(kind, message)
        .with_diagnostics(diagnostics)
        .with_sensitive_response(SensitiveResponse::new(response_headers(&headers), body))
}

fn response_headers(headers: &ResponseHeaders) -> BTreeMap<String, String> {
    headers
        .expose()
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.to_string(), value.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use http::Method;
    use serde_json::json;
    use siumai_core::CallOptions;
    use siumai_transport::{EndpointConfig, ProviderTransport, RequestPlan, RequestTarget};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn response_error_preserves_retry_after_request_id_and_retry_info() {
        let server = MockServer::start().await;
        let body = json!({
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    { "@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "15.5s" }
                ]
            }
        });
        Mock::given(method("POST"))
            .and(path("/body-only"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("x-goog-request-id", "goog-trace-42")
                    .set_body_json(body.clone()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/conflict"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("x-goog-request-id", "goog-trace-42")
                    .insert_header("retry-after", "5")
                    .set_body_json(body),
            )
            .expect(1)
            .mount(&server)
            .await;

        let transport =
            ProviderTransport::builder(EndpointConfig::local_explicit(server.uri()).unwrap())
                .build()
                .unwrap();

        let resp = transport
            .execute(
                RequestPlan::new(Method::POST, RequestTarget::new("body-only").unwrap()),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap();
        let err = response_error(resp, "rejected");
        assert_eq!(err.kind(), ErrorKind::RateLimited);
        assert_eq!(err.request_id(), Some("goog-trace-42"));
        assert_eq!(err.provider_code(), Some("RESOURCE_EXHAUSTED"));
        assert_eq!(err.retry_after(), Some(Duration::from_millis(15_500)));

        let resp = transport
            .execute(
                RequestPlan::new(Method::POST, RequestTarget::new("conflict").unwrap()),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap();
        let conflict_err = response_error(resp, "rejected");
        assert_eq!(conflict_err.retry_after(), None);
        assert_eq!(conflict_err.request_id(), Some("goog-trace-42"));
    }
}
