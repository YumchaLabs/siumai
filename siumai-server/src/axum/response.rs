use axum::body::Body;
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, HeaderName, HeaderValue};
use axum::http::{StatusCode, header};
use axum::response::Response;
use serde::Serialize;
#[cfg(any(feature = "openai-sse", feature = "openai-responses-sse"))]
use serde_json::json;
use siumai_core::LanguageResponse;
use siumai_runtime::{RunOutcome, RunStopReason};

use crate::JsonEncodingError;
use crate::json::bounded_json_vec;

use crate::{
    GatewayEvent, GatewayPolicy, GatewayProjectionError, ServerGatewayError, ServerTrustContext,
};

const ROUTE_HEADER: &str = "x-siumai-route";
const PROJECTION_POLICY_HEADER: &str = "x-siumai-projection-policy";

/// Project a terminal language response into the canonical server JSON shape.
pub fn language_response(response: LanguageResponse, policy: &GatewayPolicy) -> Response<Body> {
    match GatewayEvent::from_language_response(response, policy) {
        Ok(event) => event_response(StatusCode::OK, event, None, policy),
        Err(error) => projection_error_response(&error, None, policy),
    }
}

/// Project a trusted run outcome into the canonical server JSON shape.
pub fn run_response<T>(
    outcome: RunOutcome<T>,
    trust: &ServerTrustContext,
    policy: &GatewayPolicy,
) -> Response<Body> {
    let report = outcome.report();
    let mismatch = |route: &siumai_core::RouteId| route != trust.route();
    if report.executed_route().is_some_and(mismatch)
        || report
            .steps()
            .iter()
            .any(|step| step.executed_route().is_some_and(mismatch))
        || report
            .model_transitions()
            .iter()
            .any(|transition| transition.route.as_ref().is_some_and(mismatch))
    {
        return projection_error_response(
            &GatewayProjectionError::TrustRouteMismatch,
            None,
            policy,
        );
    }
    let status = match &outcome {
        RunOutcome::Suspended(_) => StatusCode::ACCEPTED,
        RunOutcome::Stopped(stopped) => match stopped.reason {
            RunStopReason::Budget(_) => StatusCode::TOO_MANY_REQUESTS,
            RunStopReason::TimedOut { .. } => StatusCode::GATEWAY_TIMEOUT,
            _ => StatusCode::OK,
        },
        RunOutcome::Completed(_) => StatusCode::OK,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    match GatewayEvent::from_run_outcome(outcome, policy) {
        Ok(event) => event_response(status, event, Some(trust), policy),
        Err(error) => projection_error_response(&error, Some(trust), policy),
    }
}

/// Convert a gateway/runtime failure into a sanitized JSON response.
pub fn gateway_error_response(
    error: &ServerGatewayError,
    policy: &GatewayPolicy,
) -> Response<Body> {
    let (status, code, public_message) = match error {
        ServerGatewayError::LocalToolsDisabled => (
            StatusCode::FORBIDDEN,
            "local_tools_disabled",
            "local tool execution is disabled for this route",
        ),
        ServerGatewayError::TrustRouteMismatch => (
            StatusCode::FORBIDDEN,
            "trust_route_mismatch",
            "authenticated request is not authorized for this route",
        ),
        ServerGatewayError::ModelRouteMismatch => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "model_route_mismatch",
            "server route configuration is inconsistent",
        ),
        ServerGatewayError::Runtime(error) if error.partial().is_some() => {
            return language_call_error_response(error, policy);
        }
        ServerGatewayError::Runtime(_) => (
            StatusCode::BAD_GATEWAY,
            "runtime_failed",
            "model runtime request failed",
        ),
    };
    error_response(status, code, public_message, None, policy)
}

#[derive(Serialize)]
struct PublicError<'a> {
    code: &'static str,
    message: &'a str,
}

#[derive(Serialize)]
struct ErrorResponse<'a> {
    error: PublicError<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    partial: Option<&'a siumai_core::PartialLanguageOutput>,
}

fn language_call_error_response(error: &siumai_core::Error, policy: &GatewayPolicy) -> Response {
    let status = StatusCode::BAD_GATEWAY;
    let code = "language_call_failed";
    let message = "model language request failed";
    let value = ErrorResponse {
        error: PublicError { code, message },
        partial: error.partial(),
    };
    match bounded_json_vec(&value, policy.limits().json_response_bytes()) {
        Ok(body) => build_json_response(status, body, None, policy),
        Err(_) => error_response(status, code, message, None, policy),
    }
}

pub(crate) fn error_response(
    status: StatusCode,
    code: &'static str,
    message: &str,
    trust: Option<&ServerTrustContext>,
    policy: &GatewayPolicy,
) -> Response<Body> {
    let value = ErrorResponse {
        error: PublicError { code, message },
        partial: None,
    };
    let body = bounded_json_vec(&value, policy.limits().json_response_bytes()).unwrap_or_else(|_| {
        br#"{"error":{"code":"serialization_failed","message":"server response serialization failed"}}"#.to_vec()
    });
    build_json_response(status, body, trust, policy)
}

pub(crate) fn apply_gateway_headers(
    response: &mut Response<Body>,
    trust: Option<&ServerTrustContext>,
    policy: &GatewayPolicy,
) {
    response.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("no-store, no-cache, must-revalidate"),
    );
    response.headers_mut().insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );

    let headers = policy.headers();
    if headers.emits_route()
        && headers.allows(ROUTE_HEADER)
        && let Some(trust) = trust
    {
        insert_header(response, ROUTE_HEADER, trust.route().as_str());
    }
    if headers.emits_projection_policy() && headers.allows(PROJECTION_POLICY_HEADER) {
        insert_header(
            response,
            PROJECTION_POLICY_HEADER,
            policy.loss_policy().as_str(),
        );
    }
}

#[cfg(any(feature = "openai-responses-sse", feature = "openai-sse"))]
pub(crate) fn openai_json_response(
    model: &str,
    project: impl FnOnce(&str) -> Result<serde_json::Value, siumai_core::Error>,
) -> Response<Body> {
    protocol_json_response(
        model,
        |model| project(model.as_str()),
        |status, message| {
            let kind = if status == StatusCode::BAD_REQUEST {
                "invalid_request_error"
            } else {
                "server_error"
            };
            json!({"error": {"type": kind, "message": message}})
        },
    )
}

#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
pub(crate) fn protocol_json_response(
    model: impl Into<String>,
    project: impl FnOnce(&siumai_core::ModelId) -> Result<serde_json::Value, siumai_core::Error>,
    error_body: impl FnOnce(StatusCode, &'static str) -> serde_json::Value,
) -> Response<Body> {
    use siumai_core::{ErrorKind, ModelId};

    let Ok(model) = ModelId::new(model) else {
        return invalid_public_model_response(error_body);
    };
    let policy = GatewayPolicy::default();
    let message = match project(&model) {
        Ok(value) => match bounded_json_vec(&value, policy.limits().json_response_bytes()) {
            Ok(body) => return build_json_response(StatusCode::OK, body, None, &policy),
            Err(JsonEncodingError::LimitExceeded { .. } | JsonEncodingError::NestingLimit) => {
                "response exceeded the JSON byte limit"
            }
            Err(JsonEncodingError::Serialization(_)) => "response could not be encoded",
        },
        Err(error) if error.kind() == ErrorKind::ResponseLimit => {
            "response exceeded the JSON byte limit"
        }
        Err(_) => "response could not be encoded",
    };
    protocol_error_response(
        StatusCode::BAD_GATEWAY,
        error_body(StatusCode::BAD_GATEWAY, message),
    )
}

#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
pub(crate) fn invalid_public_model_response(
    error_body: impl FnOnce(StatusCode, &'static str) -> serde_json::Value,
) -> Response<Body> {
    invalid_public_model_response_with_policy(error_body, &GatewayPolicy::default())
}

#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
pub(crate) fn invalid_public_model_response_with_policy(
    error_body: impl FnOnce(StatusCode, &'static str) -> serde_json::Value,
    policy: &GatewayPolicy,
) -> Response<Body> {
    let status = StatusCode::BAD_REQUEST;
    protocol_error_response_with_policy(
        status,
        error_body(status, "invalid public model ID"),
        policy,
    )
}

#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
fn protocol_error_response(status: StatusCode, value: serde_json::Value) -> Response {
    protocol_error_response_with_policy(status, value, &GatewayPolicy::default())
}

#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
fn protocol_error_response_with_policy(
    status: StatusCode,
    value: serde_json::Value,
    policy: &GatewayPolicy,
) -> Response {
    match bounded_json_vec(&value, policy.limits().json_response_bytes()) {
        Ok(body) => build_json_response(status, body, None, policy),
        Err(_) => error_response(
            status,
            "serialization_failed",
            "server response serialization failed",
            None,
            policy,
        ),
    }
}

fn event_response(
    status: StatusCode,
    event: GatewayEvent,
    trust: Option<&ServerTrustContext>,
    policy: &GatewayPolicy,
) -> Response<Body> {
    match bounded_json_vec(&event, policy.limits().json_response_bytes()) {
        Ok(body) => build_json_response(status, body, trust, policy),
        Err(JsonEncodingError::LimitExceeded { .. } | JsonEncodingError::NestingLimit) => {
            error_response(
                StatusCode::BAD_GATEWAY,
                "response_body_too_large",
                "server response exceeded its configured byte limit",
                trust,
                policy,
            )
        }
        Err(_) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "response_serialization_failed",
            "server response serialization failed",
            trust,
            policy,
        ),
    }
}

fn projection_error_response(
    error: &GatewayProjectionError,
    trust: Option<&ServerTrustContext>,
    policy: &GatewayPolicy,
) -> Response<Body> {
    let (status, message) = match error {
        GatewayProjectionError::TrustRouteMismatch => (
            StatusCode::FORBIDDEN,
            "authenticated request is not authorized for this route",
        ),
        GatewayProjectionError::ResponseLimit(_) => (
            StatusCode::BAD_GATEWAY,
            "server response exceeded its configured byte limit",
        ),
        _ => (
            StatusCode::UNPROCESSABLE_ENTITY,
            "server projection rejected non-portable response data",
        ),
    };
    error_response(status, error.code(), message, trust, policy)
}

pub(crate) fn build_json_response(
    status: StatusCode,
    body: Vec<u8>,
    trust: Option<&ServerTrustContext>,
    policy: &GatewayPolicy,
) -> Response<Body> {
    let mut response = Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json; charset=utf-8")
        .body(Body::from(body))
        .unwrap_or_else(|_| Response::new(Body::from("internal server error")));
    apply_gateway_headers(&mut response, trust, policy);
    response
}

fn insert_header(response: &mut Response<Body>, name: &'static str, value: &str) {
    let name = HeaderName::from_static(name);
    let Ok(value) = HeaderValue::from_str(value) else {
        return;
    };
    response.headers_mut().insert(name, value);
}

#[cfg(test)]
mod tests {
    use siumai_core::{LanguageCompletionReason, LanguageTermination, RouteId, Usage};
    use siumai_runtime::approval::TrustIdentity;

    use super::*;
    use crate::{GatewayHeaderPolicy, GatewayLimits};

    #[test]
    fn language_response_sets_safe_headers() {
        let response = LanguageResponse::new(
            LanguageTermination::Completed(LanguageCompletionReason::Stop),
            Vec::new(),
            Usage::default(),
        )
        .unwrap();
        let policy = GatewayPolicy::default()
            .with_header_policy(GatewayHeaderPolicy::default().with_projection_policy_header(true));

        let response = language_response(response, &policy);

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[PROJECTION_POLICY_HEADER],
            policy.loss_policy().as_str()
        );
        assert_eq!(
            response.headers()[CACHE_CONTROL],
            "no-store, no-cache, must-revalidate"
        );
    }

    #[test]
    fn oversized_json_projection_is_replaced_by_bounded_error() {
        let policy = GatewayPolicy::default().with_limits(
            GatewayLimits::new(
                64,
                64,
                crate::MIN_SERVER_RESPONSE_LIMIT_BYTES,
                crate::MIN_SERVER_RESPONSE_LIMIT_BYTES,
            )
            .unwrap(),
        );
        let response = LanguageResponse::new(
            LanguageTermination::Completed(LanguageCompletionReason::Stop),
            vec![siumai_core::ContentPart::Text {
                text: "x".repeat(crate::MIN_SERVER_RESPONSE_LIMIT_BYTES * 2),
            }],
            Usage::default(),
        )
        .unwrap();

        let response = language_response(response, &policy);

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn route_header_comes_only_from_host_trust_context() {
        let trust = ServerTrustContext::new(
            TrustIdentity::new("issuer", "audience", "subject", "tenant").unwrap(),
            RouteId::new("trusted-route").unwrap(),
        );
        let policy = GatewayPolicy::default()
            .with_header_policy(GatewayHeaderPolicy::default().with_route_header(true));
        let response = error_response(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "bad request",
            Some(&trust),
            &policy,
        );

        assert_eq!(response.headers()[ROUTE_HEADER], "trusted-route");
    }
}
