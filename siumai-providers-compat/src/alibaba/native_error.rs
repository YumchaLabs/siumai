use http::StatusCode;
use serde::Deserialize;
use siumai_core::{Error, ErrorKind, PublicDiagnosticText};
use siumai_transport::TransportResponse;

use siumai_compat_core::{http::sensitive_response, media::status_error_kind};

pub(crate) use siumai_compat_core::http::nonempty_request_id as response_request_id;

const ERROR_CAPTURE_BYTES: usize = 64 * 1024;

#[derive(Debug, Deserialize)]
struct AlibabaErrorWire {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    request_id: Option<String>,
}

pub(crate) fn provider_status_error(
    response: TransportResponse,
    message: &'static str,
    timeout_kind: ErrorKind,
) -> Error {
    let (status, headers, body) = response.into_parts();
    let kind = match status {
        StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => timeout_kind,
        StatusCode::UNPROCESSABLE_ENTITY => ErrorKind::Provider,
        _ => status_error_kind(status),
    };
    let error_body = serde_json::from_slice::<AlibabaErrorWire>(&body).ok();
    let mut diagnostics = headers
        .diagnostics()
        .with_status(status.as_u16())
        .with_body_truncated(body.len() > ERROR_CAPTURE_BYTES);
    if let Some(code) = error_body.as_ref().and_then(|error| error.code.as_deref())
        && let Ok(code) = PublicDiagnosticText::new(code)
    {
        diagnostics = diagnostics.with_provider_code(code);
    }
    let request_id = error_body
        .and_then(|error| error.request_id)
        .or_else(|| response_request_id(&headers));
    if let Some(request_id) = request_id
        && let Ok(request_id) = PublicDiagnosticText::new(request_id)
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    Error::new(kind, message)
        .with_diagnostics(diagnostics)
        .with_sensitive_response(sensitive_response(&headers, &body, ERROR_CAPTURE_BYTES))
}
