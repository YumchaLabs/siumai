//! Bounded HTTP error capture and diagnostic handling shared by provider clients.

use std::collections::BTreeMap;
use std::time::Duration;

use futures_util::StreamExt;
use http::{Method, StatusCode};
use serde::de::DeserializeOwned;
use siumai_core::{
    Error, ErrorContext, ErrorKind, LanguageStreamEvent, ModelDescriptor, ModelOperation,
    PublicDiagnosticText, ResponseDiagnostics, SensitiveResponse, StreamTerminal,
};
use siumai_transport::{ReplaySafety, RequestBody, RequestHeaders, RequestPlan, RequestTarget};
use siumai_transport::{ResponseHeaders, TransportResponse, TransportStreamResponse};

pub fn decode_json<T: DeserializeOwned>(body: &[u8], message: &'static str) -> Result<T, Error> {
    serde_json::from_slice(body)
        .map_err(|source| Error::new(ErrorKind::Protocol, message).with_source(source))
}

pub fn sensitive_response(
    headers: &ResponseHeaders,
    body: &[u8],
    limit: usize,
) -> SensitiveResponse {
    let capture_len = body.len().min(limit.saturating_add(1));
    SensitiveResponse::with_limit(
        raw_response_headers(headers),
        body[..capture_len].to_vec(),
        limit,
    )
}

pub(crate) fn raw_response_headers(headers: &ResponseHeaders) -> BTreeMap<String, String> {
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

fn header_text<'a>(headers: &'a ResponseHeaders, name: &str) -> Option<&'a str> {
    headers.expose().get(name)?.to_str().ok()
}

pub fn nonempty_request_id(headers: &ResponseHeaders) -> Option<String> {
    header_text(headers, "x-request-id")
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

// Some endpoints choose the first UTF-8 value before validating its diagnostic bounds.
pub fn first_header_text<'a>(headers: &'a ResponseHeaders, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|name| header_text(headers, name))
}

pub fn checked_request_id(
    value: Option<String>,
    message: &'static str,
) -> Result<Option<String>, Error> {
    if let Some(value) = &value {
        PublicDiagnosticText::new(value.as_str())
            .map_err(|source| Error::protocol_violation(message).with_source(source))?;
    }
    Ok(value)
}

#[derive(serde::Deserialize)]
pub struct ErrorCodeAndType {
    pub code: Option<serde_json::Value>,
    #[serde(rename = "type")]
    pub kind: Option<String>,
}

pub fn diagnostic_value(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(value) => Some(value.clone()),
        serde_json::Value::Number(value) => Some(value.to_string()),
        _ => None,
    }
}

/// Decode the server's bounded retry-after hint (`retry-after-ms` or RFC 9110 `Retry-After`).
pub fn retry_delay(headers: &ResponseHeaders) -> Option<Duration> {
    headers.retry_after()
}

/// Build diagnostics for an endpoint that supplies its own request ID rules.
pub fn status_diagnostics(status: StatusCode, headers: &ResponseHeaders) -> ResponseDiagnostics {
    let diagnostics = ResponseDiagnostics::default().with_status(status.as_u16());
    match headers.retry_after() {
        Some(delay) => diagnostics.with_retry_after(delay),
        None => diagnostics,
    }
}

pub fn diagnostic_header(headers: &ResponseHeaders, name: &str) -> Option<PublicDiagnosticText> {
    PublicDiagnosticText::new(header_text(headers, name)?).ok()
}

pub fn request_plan(
    method: Method,
    target: RequestTarget,
    headers: RequestHeaders,
    body: RequestBody,
    replay: ReplaySafety,
    message: &'static str,
) -> Result<RequestPlan, Error> {
    RequestPlan::new(method, target)
        .with_headers(headers)
        .with_body(body)
        .with_replay_safety(replay)
        .map_err(|source| Error::new(ErrorKind::Configuration, message).with_source(source))
}

#[cfg(feature = "openai-compatible")]
pub mod openai;

const ERROR_CAPTURE_BYTES: usize = 64 * 1024;

/// A rejected HTTP response with bounded, sensitive body capture.
pub struct CapturedResponse {
    status: StatusCode,
    headers: ResponseHeaders,
    body: Vec<u8>,
    truncated: bool,
}

impl CapturedResponse {
    /// Capture one extra byte so sensitive diagnostics can report truncation.
    pub fn from_response(response: TransportResponse) -> Self {
        let (status, headers, body) = response.into_parts();
        let truncated = body.len() > ERROR_CAPTURE_BYTES;
        Self {
            status,
            headers,
            body: body[..body.len().min(ERROR_CAPTURE_BYTES + 1)].to_vec(),
            truncated,
        }
    }

    /// Collect a bounded error body from a streaming HTTP response.
    ///
    /// Explicit caller cancellation still returns `Err(Cancelled)`. Any other
    /// error while draining the rejected response body marks `body_truncated`
    /// and preserves the already-received HTTP status and headers (such as
    /// `429` and `Retry-After`).
    pub async fn from_stream(response: TransportStreamResponse) -> Result<Self, Error> {
        let (status, headers, mut stream) = response.into_parts();
        let mut body = Vec::new();
        let mut truncated = false;
        while let Some(chunk) = stream.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(error) if error.kind() == ErrorKind::Cancelled => return Err(error),
                Err(_) => {
                    truncated = true;
                    break;
                }
            };
            let remaining = ERROR_CAPTURE_BYTES + 1 - body.len();
            body.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
            if chunk.len() >= remaining {
                truncated = true;
                break;
            }
        }
        Ok(Self {
            status,
            headers,
            body,
            truncated,
        })
    }

    pub fn status(&self) -> StatusCode {
        self.status
    }

    pub fn headers(&self) -> &ResponseHeaders {
        &self.headers
    }

    /// Access the sensitive body explicitly for protocol-specific decoding.
    pub fn body(&self) -> &[u8] {
        &self.body[..self.body.len().min(ERROR_CAPTURE_BYTES)]
    }

    pub fn diagnostics(&self) -> ResponseDiagnostics {
        self.headers.diagnostics().with_status(self.status.as_u16())
    }

    /// Retain raw response material behind the error's sensitive response accessor.
    pub fn into_error(
        self,
        kind: ErrorKind,
        message: &'static str,
        diagnostics: ResponseDiagnostics,
    ) -> Error {
        Error::new(kind, message)
            .with_diagnostics(
                diagnostics
                    .with_body_truncated(self.truncated || self.body.len() > ERROR_CAPTURE_BYTES),
            )
            .with_sensitive_response(SensitiveResponse::with_limit(
                raw_response_headers(&self.headers),
                self.body,
                ERROR_CAPTURE_BYTES,
            ))
    }
}

#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
pub(crate) fn accept_header(streaming: bool) -> http::HeaderValue {
    http::HeaderValue::from_static(if streaming {
        "text/event-stream"
    } else {
        "application/json"
    })
}

#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
pub(crate) fn public_provider_identifier(value: &str) -> Option<PublicDiagnosticText> {
    if value.is_empty()
        || value.len() > 256
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return None;
    }
    PublicDiagnosticText::new(value).ok()
}

#[cfg(feature = "openai-compatible")]
pub(crate) fn public_provider_param(value: &str) -> Option<PublicDiagnosticText> {
    if value.is_empty() || value.len() > 128 {
        return None;
    }
    let mut descends_into_metadata = false;
    let mut segments = value.split('.').peekable();
    while let Some(segment) = segments.next() {
        if !is_valid_param_segment(segment) {
            return None;
        }
        descends_into_metadata |= segment.starts_with("metadata[")
            || (segment == "metadata" && segments.peek().is_some());
    }
    PublicDiagnosticText::new(if descends_into_metadata {
        "metadata"
    } else {
        value
    })
    .ok()
}

#[cfg(feature = "openai-compatible")]
fn is_valid_param_segment(segment: &str) -> bool {
    if segment.is_empty() {
        return false;
    }
    if segment.bytes().all(|byte| byte.is_ascii_digit()) {
        return true;
    }
    let (head, mut rest) = match segment.find('[') {
        Some(index) => (&segment[..index], &segment[index..]),
        None => (segment, ""),
    };
    let mut head_bytes = head.bytes();
    let Some(first) = head_bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    if !head_bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')) {
        return false;
    }
    while !rest.is_empty() {
        let Some(after_open) = rest.strip_prefix('[') else {
            return false;
        };
        let Some(close) = after_open.find(']') else {
            return false;
        };
        let index = &after_open[..close];
        if index.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
            return false;
        }
        rest = &after_open[close + 1..];
    }
    true
}

pub fn model_error_context(
    operation: ModelOperation,
    descriptor: &ModelDescriptor,
) -> ErrorContext {
    ErrorContext {
        operation: Some(operation),
        provider: Some(descriptor.provider().clone()),
        route: None,
        model: Some(descriptor.model().clone()),
    }
}

pub fn contextualize_terminal_error(event: &mut LanguageStreamEvent, context: &ErrorContext) {
    let LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }) = event else {
        return;
    };
    let original = std::mem::replace(
        error,
        Error::new(
            ErrorKind::Internal,
            "stream error context replacement failed",
        ),
    );
    *error = original.with_context(context.clone());
}
