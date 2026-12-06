//! Server projections for downstream Anthropic Messages responses.

use std::pin::Pin;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use siumai_core::{
    Error, ErrorKind, LanguageResponse, LanguageStream, LanguageStreamEvent, ModelId,
    StreamTerminal,
};
use siumai_protocol_anthropic::messages::{MessagesSseEncoder, encode_messages_response};

use crate::DEFAULT_SSE_EVENT_LIMIT_BYTES;

/// Project a canonical response into Anthropic Messages JSON using a public model ID.
///
/// ```
/// use siumai_core::{ContentPart, LanguageResponse, LanguageCompletionReason, Usage};
/// use siumai_server::encode_language_response_as_anthropic_json;
///
/// let response = LanguageResponse::completed(
///     vec![ContentPart::text("Hello")],
///     LanguageCompletionReason::Stop,
///     Usage::default().with_input_tokens(2).with_output_tokens(1),
/// )?;
/// let json = encode_language_response_as_anthropic_json(&response, "public-model")?;
/// assert_eq!(json["content"][0]["text"], "Hello");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn encode_language_response_as_anthropic_json(
    response: &LanguageResponse,
    model: impl Into<String>,
) -> Result<Value, Error> {
    encode_messages_response(response, &public_model(model)?)
}

/// Encode a canonical stream as named Anthropic Messages SSE frames.
///
/// Upstream failures and cancellations become sanitized Anthropic `error`
/// frames. Projection failures are returned as errors on this stream.
pub fn encode_language_stream_as_anthropic_sse(
    mut stream: LanguageStream,
    model: impl Into<String>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    let model = model.into();
    Box::pin(async_stream::try_stream! {
        let model = public_model(model)?;
        let mut encoder = MessagesSseEncoder::new();
        let mut first = true;
        while let Some(event) = stream.next().await {
            if first && !matches!(event, LanguageStreamEvent::Started { .. } | LanguageStreamEvent::Terminal(_)) {
                for frame in encoder.encode(&LanguageStreamEvent::Started {
                    id: None,
                    model: Some(model.clone()),
                })? {
                    yield bounded_frame(frame)?;
                }
            }
            first = false;
            let event = match event {
                LanguageStreamEvent::Started { id, .. } => LanguageStreamEvent::Started {
                    id,
                    model: Some(model.clone()),
                },
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                        response: Box::new(response.with_model(model.clone())),
                    })
                }
                event => event,
            };
            for frame in encoder.encode(&event)? {
                yield bounded_frame(frame)?;
            }
            if encoder.terminal_seen() {
                break;
            }
        }
        encoder.finish()?;
    })
}

/// Turn a canonical stream into an Axum Anthropic Messages SSE response.
#[cfg(feature = "axum")]
pub fn into_anthropic_messages_sse_response(
    stream: LanguageStream,
    model: impl Into<String>,
) -> axum::response::Response {
    use axum::body::Body;

    let mut response = crate::axum::data_sse_response(Body::from_stream(
        encode_language_stream_as_anthropic_sse(stream, model),
    ));
    crate::axum::apply_gateway_headers(&mut response, None, &crate::GatewayPolicy::default());
    response
}

/// Turn a canonical response into bounded Anthropic Messages JSON for Axum.
#[cfg(feature = "axum")]
pub fn into_anthropic_messages_json_response(
    response: &LanguageResponse,
    model: impl Into<String>,
) -> axum::response::Response {
    use axum::http::StatusCode;

    use crate::axum::build_json_response;
    use crate::{DEFAULT_JSON_RESPONSE_LIMIT_BYTES, GatewayPolicy, json::write_bounded_json};

    let policy = GatewayPolicy::default();
    let mut body = Vec::new();
    let (status, kind, message) = match encode_language_response_as_anthropic_json(response, model)
    {
        Ok(value) => {
            if write_bounded_json(&value, &mut body, DEFAULT_JSON_RESPONSE_LIMIT_BYTES).is_ok() {
                return build_json_response(StatusCode::OK, body, None, &policy);
            }
            (
                StatusCode::BAD_GATEWAY,
                "api_error",
                "response exceeded the JSON byte limit",
            )
        }
        Err(error) if error.kind() == ErrorKind::InvalidInput => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid public model ID",
        ),
        Err(error) if error.kind() == ErrorKind::ResponseLimit => (
            StatusCode::BAD_GATEWAY,
            "api_error",
            "response exceeded the JSON byte limit",
        ),
        Err(_) => (
            StatusCode::BAD_GATEWAY,
            "api_error",
            "response could not be encoded",
        ),
    };
    let body = serde_json::json!({"type": "error", "error": {"type": kind, "message": message}})
        .to_string()
        .into_bytes();
    build_json_response(status, body, None, &policy)
}

fn public_model(model: impl Into<String>) -> Result<ModelId, Error> {
    ModelId::new(model).map_err(|source| {
        Error::invalid_input("invalid public Anthropic Messages model ID").with_source(source)
    })
}

fn bounded_frame(frame: Bytes) -> Result<Bytes, Error> {
    if frame.len() > DEFAULT_SSE_EVENT_LIMIT_BYTES {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Anthropic Messages SSE frame exceeded the server byte limit",
        ));
    }
    Ok(frame)
}
