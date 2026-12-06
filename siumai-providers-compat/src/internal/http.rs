use std::collections::BTreeMap;

#[cfg(any(feature = "minimax", feature = "moonshotai", feature = "volcengine",))]
use http::Method;
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
use serde::de::DeserializeOwned;
#[cfg(any(
    feature = "cohere",
    feature = "deepgram",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
use siumai_core::PublicDiagnosticText;
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "minimax",
))]
use siumai_core::SensitiveResponse;
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
use siumai_core::{Error, ErrorKind};
use siumai_transport::ResponseHeaders;
#[cfg(any(feature = "minimax", feature = "moonshotai", feature = "volcengine",))]
use siumai_transport::{ReplaySafety, RequestBody, RequestHeaders, RequestPlan, RequestTarget};

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn decode_json<T: DeserializeOwned>(
    body: &[u8],
    message: &'static str,
) -> Result<T, Error> {
    serde_json::from_slice(body)
        .map_err(|source| Error::new(ErrorKind::Protocol, message).with_source(source))
}

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "minimax",
))]
pub(crate) fn sensitive_response(
    headers: &ResponseHeaders,
    body: &[u8],
    limit: usize,
) -> SensitiveResponse {
    SensitiveResponse::with_limit(raw_response_headers(headers), body.to_vec(), limit)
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

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
fn header_text<'a>(headers: &'a ResponseHeaders, name: &str) -> Option<&'a str> {
    headers.expose().get(name)?.to_str().ok()
}

#[cfg(any(feature = "alibaba", feature = "cohere"))]
pub(crate) fn nonempty_request_id(headers: &ResponseHeaders) -> Option<String> {
    header_text(headers, "x-request-id")
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

// Some endpoints choose the first UTF-8 value before validating its diagnostic bounds.
#[cfg(any(feature = "deepgram", feature = "elevenlabs", feature = "groq"))]
pub(crate) fn first_header_text<'a>(
    headers: &'a ResponseHeaders,
    names: &[&str],
) -> Option<&'a str> {
    names.iter().find_map(|name| header_text(headers, name))
}

#[cfg(any(feature = "deepgram", feature = "groq"))]
pub(crate) fn checked_request_id(
    value: Option<String>,
    message: &'static str,
) -> Result<Option<String>, Error> {
    if let Some(value) = &value {
        PublicDiagnosticText::new(value.as_str())
            .map_err(|source| Error::protocol_violation(message).with_source(source))?;
    }
    Ok(value)
}

#[cfg(any(feature = "deepgram", feature = "groq"))]
#[derive(serde::Deserialize)]
pub(crate) struct ErrorCodeAndType {
    pub(crate) code: Option<serde_json::Value>,
    #[serde(rename = "type")]
    pub(crate) kind: Option<String>,
}

#[cfg(any(feature = "deepgram", feature = "groq"))]
pub(crate) fn diagnostic_value(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(value) => Some(value.clone()),
        serde_json::Value::Number(value) => Some(value.to_string()),
        _ => None,
    }
}

#[cfg(any(
    feature = "deepgram",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
))]
pub(crate) fn retry_delay(headers: &ResponseHeaders) -> Option<std::time::Duration> {
    header_text(headers, "retry-after")?
        .parse()
        .ok()
        .map(std::time::Duration::from_secs)
}

#[cfg(any(
    feature = "cohere",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn diagnostic_header(
    headers: &ResponseHeaders,
    name: &str,
) -> Option<PublicDiagnosticText> {
    PublicDiagnosticText::new(header_text(headers, name)?).ok()
}

#[cfg(any(feature = "minimax", feature = "moonshotai", feature = "volcengine",))]
pub(crate) fn request_plan(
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

#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
pub(crate) mod language;
