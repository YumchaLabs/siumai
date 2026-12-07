use std::io::{self, Write};

use http::{
    HeaderMap, Method, StatusCode,
    header::{ACCEPT, HeaderValue},
};
use serde::{Serialize, de::DeserializeOwned};
use siumai_core::{
    Error, ErrorContext, ErrorKind, Model, ModelOperation, ResponseDiagnostics, ResponseMetadata,
};
use siumai_transport::{
    ReplaySafety, RequestBody, RequestHeaders, RequestPlan, RequestTarget, ResponseHeaders,
    RetryClassifier, RetryReason,
};

use crate::endpoint::model_target;

pub(crate) struct BedrockRetryClassifier;

impl RetryClassifier for BedrockRetryClassifier {
    fn classify_status(&self, _status: StatusCode) -> Option<RetryReason> {
        None
    }

    fn classify_response_head(
        &self,
        status: StatusCode,
        headers: &HeaderMap,
    ) -> Option<RetryReason> {
        (status == StatusCode::FORBIDDEN
            && error_type(headers)
                .is_some_and(|code| aws_error_code(code) == "ExpiredTokenException"))
        .then_some(RetryReason::Unauthorized)
    }
}

pub(crate) fn plan(
    model: &impl Model,
    action: &'static str,
    accept: &'static str,
    body: &impl Serialize,
    replay: ReplaySafety,
) -> Result<RequestPlan, Error> {
    json_plan(model_target(model.model_id(), action), accept, body, replay)
}

pub(crate) fn json_plan(
    target: Result<RequestTarget, siumai_transport::RequestBuildError>,
    accept: &'static str,
    body: &impl Serialize,
    replay: ReplaySafety,
) -> Result<RequestPlan, Error> {
    let plan = || {
        RequestPlan::new(Method::POST, target?)
            .with_headers(
                RequestHeaders::new().try_insert(ACCEPT, HeaderValue::from_static(accept))?,
            )
            .with_body(RequestBody::json(body)?)
            .with_replay_safety(replay)
    };
    plan().map_err(|source: siumai_transport::RequestBuildError| {
        Error::invalid_input("could not encode Bedrock request").with_source(source)
    })
}

pub(crate) fn decode_json<T: DeserializeOwned>(input: &[u8]) -> Result<T, Error> {
    serde_json::from_slice(input).map_err(|source| {
        Error::protocol_violation("invalid Bedrock response JSON").with_source(source)
    })
}

/// Measure compact JSON without allocating another copy of the payload.
pub(crate) fn json_len(value: &impl Serialize, limit: usize) -> Result<usize, serde_json::Error> {
    struct Counter(usize);

    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 = self
                .0
                .checked_sub(bytes.len())
                .ok_or(io::ErrorKind::WriteZero)?;
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut counter = Counter(limit);
    serde_json::to_writer(&mut counter, value)?;
    Ok(limit - counter.0)
}

pub(crate) fn request_id(headers: &ResponseHeaders) -> Option<String> {
    let headers = headers.expose();
    let id = headers
        .get("x-amzn-requestid")
        .or_else(|| headers.get("x-amzn-request-id"))?
        .to_str()
        .ok()?;
    (!id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-'))
    .then(|| id.to_owned())
}

pub(crate) fn metadata(model: &impl Model, headers: &ResponseHeaders) -> ResponseMetadata {
    ResponseMetadata {
        model: Some(model.model_id().clone()),
        request_id: request_id(headers),
        ..Default::default()
    }
}

pub(crate) fn with_context(error: Error, model: &impl Model, operation: ModelOperation) -> Error {
    error.with_context(ErrorContext {
        operation: Some(operation),
        provider: Some(model.provider_id().clone()),
        model: Some(model.model_id().clone()),
        ..Default::default()
    })
}

pub(crate) fn response_error(status: StatusCode, headers: &ResponseHeaders, body: &[u8]) -> Error {
    #[derive(serde::Deserialize)]
    struct Envelope<'a> {
        #[serde(rename = "__type", alias = "code")]
        code: Option<&'a str>,
    }
    let code = error_type(headers.expose()).or_else(|| {
        if body.len() > 64 * 1024 {
            return None;
        }
        serde_json::from_slice::<Envelope<'_>>(body).ok()?.code
    });
    let kind = code.and_then(aws_error_kind).unwrap_or(match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => ErrorKind::InvalidInput,
        StatusCode::UNAUTHORIZED => ErrorKind::Authentication,
        StatusCode::FORBIDDEN => ErrorKind::Authorization,
        StatusCode::TOO_MANY_REQUESTS => ErrorKind::RateLimited,
        StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => ErrorKind::Timeout,
        StatusCode::SERVICE_UNAVAILABLE | StatusCode::BAD_GATEWAY => ErrorKind::Unavailable,
        _ => ErrorKind::Provider,
    });
    Error::new(kind, "Amazon Bedrock rejected the request")
        .with_diagnostics(ResponseDiagnostics::default().with_status(status.as_u16()))
}

fn error_type(headers: &HeaderMap) -> Option<&str> {
    headers.get("x-amzn-errortype")?.to_str().ok()
}

fn aws_error_code(code: &str) -> &str {
    code.split(':')
        .next()
        .unwrap_or_default()
        .rsplit('#')
        .next()
        .unwrap_or_default()
}

pub(crate) fn aws_error_kind(code: &str) -> Option<ErrorKind> {
    let kind = match aws_error_code(code).to_ascii_lowercase().as_str() {
        "throttlingexception" | "toomanyrequestsexception" => ErrorKind::RateLimited,
        "validationexception" => ErrorKind::InvalidInput,
        "accessdeniedexception" => ErrorKind::Authorization,
        "expiredtokenexception"
        | "unrecognizedclientexception"
        | "invalidsignatureexception"
        | "incompletesignature" => ErrorKind::Authentication,
        "modeltimeoutexception" => ErrorKind::Timeout,
        "serviceunavailableexception" | "modelnotreadyexception" => ErrorKind::Unavailable,
        "servicequotaexceededexception" => ErrorKind::QuotaExceeded,
        "internalserverexception" | "modelstreamerrorexception" => ErrorKind::Provider,
        _ => return None,
    };
    Some(kind)
}
