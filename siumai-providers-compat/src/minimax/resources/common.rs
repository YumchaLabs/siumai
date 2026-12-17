use std::fmt;

use http::{Method, StatusCode};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use siumai_core::{
    CallOptions, Error, ErrorKind, ProviderInstanceId, PublicDiagnosticText, ResponseDiagnostics,
};
use siumai_transport::{
    ProviderTransport, ReplaySafety, RequestBody, RequestTarget, TransportResponse,
};

use siumai_compat_core::http::{
    decode_json, diagnostic_header, request_plan, retry_delay, sensitive_response,
};

use siumai_compat_core::media::{accept_headers, execute};

use super::validation::{invalid_input, protocol_error};

const ERROR_BODY_LIMIT: usize = 64 * 1024;

/// Shared runtime for MiniMax provider-native resources.
///
/// Authentication, endpoint policy, retries, and request/response bounds are
/// configured once on the transport by the provider builder.
pub(crate) struct NativeRuntime {
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) transport: ProviderTransport,
}

impl NativeRuntime {
    pub(crate) fn new(instance_id: ProviderInstanceId, transport: ProviderTransport) -> Self {
        Self {
            instance_id,
            transport,
        }
    }

    pub(crate) fn max_request_bytes(&self) -> usize {
        self.transport.limits().max_request_bytes
    }

    pub(crate) fn max_response_bytes(&self) -> usize {
        self.transport.limits().max_response_bytes
    }

    pub(super) async fn get_json<T: NativeResponseEnvelope>(
        &self,
        target: RequestTarget,
        options: CallOptions,
    ) -> Result<T, Error> {
        self.execute_json(
            Method::GET,
            target,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await
    }

    /// Execute a non-replayable POST and decode its JSON response.
    pub(super) async fn post_json<T: NativeResponseEnvelope>(
        &self,
        target: RequestTarget,
        body: RequestBody,
        options: CallOptions,
    ) -> Result<T, Error> {
        self.execute_json(Method::POST, target, body, ReplaySafety::Never, options)
            .await
    }

    pub(super) async fn execute_json<T: NativeResponseEnvelope>(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay: ReplaySafety,
        options: CallOptions,
    ) -> Result<T, Error> {
        let response = self
            .send(method, target, body, replay, "application/json", options)
            .await?;
        let decoded: T = decode_json(
            response.body(),
            "MiniMax resource response was not valid JSON",
        )
        .map_err(|error| attach_response(error, &response))?;
        let base = decoded.base_response();
        if T::BASE_RESPONSE_REQUIRED || base.is_some() {
            validate_base_response(base).map_err(|error| attach_response(error, &response))?;
        }
        Ok(decoded)
    }

    pub(super) async fn download(
        &self,
        target: RequestTarget,
        options: CallOptions,
    ) -> Result<Vec<u8>, Error> {
        let response = self
            .send(
                Method::GET,
                target,
                RequestBody::Empty,
                ReplaySafety::SemanticallyIdempotent,
                "application/octet-stream",
                options,
            )
            .await?;
        validate_body_size(response.body().len(), self.max_response_bytes())?;
        Ok(response.body().to_vec())
    }

    async fn send(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay: ReplaySafety,
        accept: &'static str,
        options: CallOptions,
    ) -> Result<TransportResponse, Error> {
        let headers = accept_headers(accept).map_err(|source| {
            Error::new(
                ErrorKind::Configuration,
                "failed to build MiniMax resource headers",
            )
            .with_source(source)
        })?;
        let plan = request_plan(
            method,
            target,
            headers,
            body,
            replay,
            "MiniMax resource request is not replay-safe",
        )?;
        execute(&self.transport, plan, options, rejected_response).await
    }
}

impl fmt::Debug for NativeRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeRuntime")
            .field("transport", &"shared")
            .field("max_request_bytes", &self.max_request_bytes())
            .field("max_response_bytes", &self.max_response_bytes())
            .finish()
    }
}

#[derive(Deserialize)]
pub(super) struct BaseResponse {
    status_code: i64,
    #[serde(default, rename = "status_msg")]
    _status_message: Option<String>,
}

pub(super) trait NativeResponseEnvelope: DeserializeOwned {
    const BASE_RESPONSE_REQUIRED: bool;

    fn base_response(&self) -> Option<&BaseResponse>;
}

// Keep each wire struct's serde layout and declare its base_resp policy alongside it.
macro_rules! native_responses {
    ($required:literal; $($envelope:ty),+ $(,)?) => {
        $(impl NativeResponseEnvelope for $envelope {
            const BASE_RESPONSE_REQUIRED: bool = $required;

            fn base_response(&self) -> Option<&BaseResponse> {
                self.base_resp.as_ref()
            }
        })+
    };
}
pub(super) use native_responses;

pub(super) fn target(value: impl Into<String>) -> Result<RequestTarget, Error> {
    RequestTarget::new(value)
        .map_err(|source| invalid_input("MiniMax resource target is invalid").with_source(source))
}

pub(super) fn json_body(
    value: &impl Serialize,
    message: &'static str,
) -> Result<RequestBody, Error> {
    RequestBody::json(value).map_err(|source| invalid_input(message).with_source(source))
}

fn validate_body_size(actual: usize, maximum: usize) -> Result<(), Error> {
    if actual > maximum {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "MiniMax resource body exceeds the configured limit",
        ));
    }
    Ok(())
}

pub(super) fn validate_base_response(base: Option<&BaseResponse>) -> Result<(), Error> {
    let base = base.ok_or_else(|| protocol_error("MiniMax resource response omitted base_resp"))?;
    if base.status_code == 0 {
        return Ok(());
    }
    Err(base_response_error(base.status_code))
}

fn rejected_response(response: TransportResponse) -> Error {
    let status = response.status();
    let error = serde_json::from_slice::<BaseResponseErrorEnvelope>(response.body())
        .ok()
        .and_then(|envelope| envelope.base_resp)
        .filter(|base| base.status_code != 0)
        .map_or_else(
            || {
                Error::new(
                    classify_http_error(status),
                    "MiniMax resource request was rejected",
                )
            },
            |base| base_response_error(base.status_code),
        );
    attach_response(error, &response)
}

#[derive(Deserialize)]
struct BaseResponseErrorEnvelope {
    #[serde(default)]
    base_resp: Option<BaseResponse>,
}

fn base_response_error(code: i64) -> Error {
    let mut diagnostics =
        ResponseDiagnostics::default().with_provider_type(PublicDiagnosticText::from("base_resp"));
    if let Ok(code) = PublicDiagnosticText::new(code.to_string()) {
        diagnostics = diagnostics.with_provider_code(code);
    }
    Error::new(
        classify_base_response(code),
        "MiniMax resource request was rejected",
    )
    .with_diagnostics(diagnostics)
}

fn classify_base_response(code: i64) -> ErrorKind {
    match code {
        1001 => ErrorKind::Timeout,
        1002 | 1039 => ErrorKind::RateLimited,
        1004 | 2049 => ErrorKind::Authentication,
        1008 => ErrorKind::QuotaExceeded,
        1026 | 2013 => ErrorKind::InvalidInput,
        _ => ErrorKind::Provider,
    }
}

fn classify_http_error(status: StatusCode) -> ErrorKind {
    match status.as_u16() {
        400 | 404 | 405 | 409 | 422 => ErrorKind::InvalidInput,
        401 => ErrorKind::Authentication,
        403 => ErrorKind::Authorization,
        408 | 504 => ErrorKind::Timeout,
        413 => ErrorKind::LimitExceeded,
        429 => ErrorKind::RateLimited,
        500 | 502 | 503 | 529 => ErrorKind::Unavailable,
        _ => ErrorKind::Provider,
    }
}

fn attach_response(error: Error, response: &TransportResponse) -> Error {
    let headers = response.headers();
    let sensitive = sensitive_response(headers, response.body(), ERROR_BODY_LIMIT);
    let mut diagnostics = error
        .diagnostics()
        .cloned()
        .unwrap_or_default()
        .with_status(response.status().as_u16())
        .with_body_truncated(sensitive.was_truncated());
    if let Some(request_id) = diagnostic_header(headers, "request-id")
        .or_else(|| diagnostic_header(headers, "x-request-id"))
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    if let Some(retry_after) = retry_delay(headers) {
        diagnostics = diagnostics.with_retry_after(retry_after);
    }
    error
        .with_diagnostics(diagnostics)
        .with_sensitive_response(sensitive)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_response_codes_are_classified_without_exposing_status_message() {
        let base: BaseResponse = serde_json::from_value(serde_json::json!({
            "status_code": 1004,
            "status_msg": "secret upstream detail"
        }))
        .expect("base response should decode");

        let error = validate_base_response(Some(&base)).expect_err("code must fail");
        assert_eq!(error.kind(), ErrorKind::Authentication);
        assert_eq!(
            error
                .diagnostics()
                .and_then(ResponseDiagnostics::provider_code),
            Some("1004")
        );
        assert!(!error.to_string().contains("secret upstream detail"));
        assert!(!format!("{error:?}").contains("secret upstream detail"));
    }

    #[test]
    fn missing_base_response_is_a_protocol_error() {
        let error = validate_base_response(None).expect_err("missing base_resp must fail");
        assert_eq!(error.kind(), ErrorKind::Protocol);
    }

    #[test]
    fn resource_body_limit_is_inclusive() {
        assert!(validate_body_size(16, 16).is_ok());
        let error = validate_body_size(17, 16).expect_err("oversized body must fail");
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    }
}
