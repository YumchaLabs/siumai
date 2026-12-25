use std::io::{self, Write};

use http::{
    HeaderMap, Method, StatusCode,
    header::{ACCEPT, HeaderValue},
};
use serde::{Serialize, de::DeserializeOwned};
use siumai_core::{Error, ErrorContext, ErrorKind, Model, ModelOperation, ResponseMetadata};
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
    let kind = code
        .and_then(aws_error_kind)
        .unwrap_or(match status.as_u16() {
            400 | 422 => ErrorKind::InvalidInput,
            401 => ErrorKind::Authentication,
            403 => ErrorKind::Authorization,
            429 => ErrorKind::RateLimited,
            408 | 504 => ErrorKind::Timeout,
            502 | 503 | 529 => ErrorKind::Unavailable,
            _ => ErrorKind::Provider,
        });
    let mut diagnostics = headers.diagnostics().with_status(status.as_u16());
    if let Some(code) = code.and_then(sanitized_aws_error_code) {
        diagnostics = diagnostics.with_provider_code(code);
    }
    Error::new(kind, "Amazon Bedrock rejected the request").with_diagnostics(diagnostics)
}

pub(crate) fn sanitized_aws_error_code(raw: &str) -> Option<siumai_core::PublicDiagnosticText> {
    let code = aws_error_code(raw);
    if !code.is_empty()
        && code.len() <= 128
        && code
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        siumai_core::PublicDiagnosticText::new(code).ok()
    } else {
        None
    }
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use http::Method;
    use siumai_core::CallOptions;
    use siumai_transport::{EndpointConfig, ProviderTransport, RequestPlan, RequestTarget};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn response_error_preserves_retry_after_request_id_and_provider_code() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/converse"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("x-amzn-requestid", "bedrock-req-7")
                    .insert_header(
                        "x-amzn-errortype",
                        "ThrottlingException:http://internal.amazon.com/coral/",
                    )
                    .insert_header("retry-after", "6")
                    .set_body_string("{}"),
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
                RequestPlan::new(Method::POST, RequestTarget::new("converse").unwrap()),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap();
        let (status, headers, body) = resp.into_parts();
        let err = response_error(status, &headers, &body);
        assert_eq!(err.kind(), ErrorKind::RateLimited);
        assert_eq!(err.request_id(), Some("bedrock-req-7"));
        assert_eq!(err.provider_code(), Some("ThrottlingException"));
        assert_eq!(err.retry_after(), Some(Duration::from_secs(6)));
        assert!(!format!("{err:?}").contains("bedrock-req-7"));

        let prose_err = response_error(
            StatusCode::BAD_REQUEST,
            &headers,
            br#"{"code":"not-an-identifier secret-canary"}"#,
        );
        // Header code is still extracted cleanly; test prose via a fresh headerless response.
        assert_eq!(prose_err.provider_code(), Some("ThrottlingException"));

        Mock::given(method("POST"))
            .and(path("/prose-code"))
            .respond_with(
                ResponseTemplate::new(400).set_body_string(r#"{"code":"Bearer secret-canary"}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let resp = transport
            .execute(
                RequestPlan::new(Method::POST, RequestTarget::new("prose-code").unwrap()),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap();
        let (status, headers, body) = resp.into_parts();
        let prose_err = response_error(status, &headers, &body);
        assert_eq!(prose_err.provider_code(), None);
        assert!(!format!("{prose_err:?} {prose_err}").contains("secret-canary"));
    }
}
