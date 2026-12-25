//! Bounded gateway codecs for Anthropic Messages.

use std::pin::Pin;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use siumai_core::{
    ContentPart, Error, LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse,
    LanguageStream, LanguageStreamEvent, LanguageTermination, ModelId, StreamTerminal,
};
pub use siumai_protocol_anthropic::messages::{DecodedMessagesRequest, MessagesProjectionMode};
use siumai_protocol_anthropic::messages::{
    MessagesSseEncoder, PROTOCOL_ID, decode_messages_request, encode_messages_response_with_mode,
};

use crate::protocol::{WireBudget, bounded_frame_with_limit, bounded_json, check_request_body};
use crate::{DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_SSE_EVENT_LIMIT_BYTES};

const FRAME_LIMIT_MESSAGE: &str = "Anthropic Messages SSE frame exceeded the server byte limit";
const JSON_LIMIT_MESSAGE: &str = "Anthropic Messages response exceeded the JSON byte limit";

/// Decode a Messages request under the server's default body byte limit.
pub fn decode_anthropic_messages_request(body: &[u8]) -> Result<DecodedMessagesRequest, Error> {
    check_request_body(body)?;
    decode_messages_request(body)
}

/// Project a canonical response into Anthropic Messages JSON using a public model ID.
///
/// Requires known input and output token counts and enforces the default server
/// limit on the encoded JSON size, including escaping.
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
    encode_messages_json(response, model, MessagesProjectionMode::Strict)
}

/// Project bounded Anthropic Messages JSON with an explicit content omission policy.
pub fn encode_language_response_as_anthropic_json_with_mode(
    response: &LanguageResponse,
    model: &str,
    mode: MessagesProjectionMode,
) -> Result<Value, Error> {
    encode_messages_json(response, model, mode)
}

/// Encode a canonical stream as named Anthropic Messages SSE frames.
///
/// The Messages encoder applies its 1 MiB limit while writing each complete
/// frame. Upstream failures and cancellations become sanitized Anthropic
/// `error` frames. Projection failures are returned as errors on this stream.
pub fn encode_language_stream_as_anthropic_sse(
    stream: LanguageStream,
    model: impl Into<String>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    encode_language_stream_as_anthropic_sse_with_mode(stream, model, MessagesProjectionMode::Strict)
}

/// Encode bounded named Anthropic Messages SSE frames with an explicit content omission policy.
pub fn encode_language_stream_as_anthropic_sse_with_mode(
    stream: LanguageStream,
    model: impl Into<String>,
    mode: MessagesProjectionMode,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    encode_anthropic_sse_with_limit(stream, model, mode, DEFAULT_SSE_EVENT_LIMIT_BYTES)
}

fn encode_anthropic_sse_with_limit(
    mut stream: LanguageStream,
    model: impl Into<String>,
    mode: MessagesProjectionMode,
    frame_limit: usize,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    let model = model.into();
    Box::pin(async_stream::try_stream! {
        let model = public_model(model)?;
        let mut encoder = MessagesSseEncoder::with_mode(mode);
        let mut first = true;
        while let Some(event) = stream.next().await {
            if first && !matches!(event, LanguageStreamEvent::Started { .. } | LanguageStreamEvent::Terminal(_)) {
                for frame in encoder.encode(&LanguageStreamEvent::Started {
                    id: None,
                    model: Some(model.clone()),
                })? {
                    yield bounded_frame_with_limit(frame, frame_limit, FRAME_LIMIT_MESSAGE)?;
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
                yield bounded_frame_with_limit(frame, frame_limit, FRAME_LIMIT_MESSAGE)?;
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
    into_anthropic_messages_sse_response_with_mode(stream, model, MessagesProjectionMode::Strict)
}

/// Turn a canonical stream into an Axum Messages SSE response with the selected projection mode.
#[cfg(feature = "axum")]
pub fn into_anthropic_messages_sse_response_with_mode(
    stream: LanguageStream,
    model: impl Into<String>,
    mode: MessagesProjectionMode,
) -> axum::response::Response {
    into_anthropic_messages_sse_response_with_policy(
        stream,
        model,
        mode,
        crate::GatewayPolicy::default(),
    )
}

/// Turn a canonical stream into an Axum Messages SSE response with explicit projection mode and policy.
#[cfg(feature = "axum")]
pub fn into_anthropic_messages_sse_response_with_policy(
    stream: LanguageStream,
    model: impl Into<String>,
    mode: MessagesProjectionMode,
    policy: crate::GatewayPolicy,
) -> axum::response::Response {
    use serde_json::json;
    use siumai_core::ErrorKind;

    let frame_limit = policy.limits().sse_event_bytes();
    crate::axum::protocol_sse_response_with_policy(
        encode_anthropic_sse_with_limit(stream, model, mode, frame_limit),
        &policy,
        |_, kind, limit| {
            let (error_type, message) = match kind {
                ErrorKind::InvalidInput => ("invalid_request_error", "invalid public model ID"),
                ErrorKind::ResponseLimit => {
                    ("api_error", "response exceeded the SSE frame byte limit")
                }
                ErrorKind::Timeout => ("api_error", "gateway stream idle timeout"),
                _ => ("api_error", "response stream could not be encoded"),
            };
            let data = json!({
                "type": "error",
                "error": {
                    "type": error_type,
                    "message": message,
                }
            });
            let frame = crate::json::bounded_sse_frame(Some("error"), &data, limit).map_or_else(
                |_| {
                    Bytes::from_static(
                        b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"response stream could not be encoded\"}}\n\n",
                    )
                },
                Bytes::from,
            );
            vec![frame]
        },
    )
}

/// Turn a canonical response into bounded Anthropic Messages JSON for Axum.
#[cfg(feature = "axum")]
pub fn into_anthropic_messages_json_response(
    response: &LanguageResponse,
    model: impl Into<String>,
) -> axum::response::Response {
    messages_json_response(response, model, MessagesProjectionMode::Strict)
}

/// Turn a canonical response into bounded Messages JSON for Axum with the selected projection mode.
#[cfg(feature = "axum")]
pub fn into_anthropic_messages_json_response_with_mode(
    response: &LanguageResponse,
    model: &str,
    mode: MessagesProjectionMode,
) -> axum::response::Response {
    messages_json_response(response, model, mode)
}

#[cfg(feature = "axum")]
fn messages_json_response(
    response: &LanguageResponse,
    model: impl Into<String>,
    mode: MessagesProjectionMode,
) -> axum::response::Response {
    use axum::http::StatusCode;

    crate::axum::protocol_json_response(
        model,
        |model| project_messages(response, model, mode),
        |status, message| {
            let kind = if status == StatusCode::BAD_REQUEST {
                "invalid_request_error"
            } else {
                "api_error"
            };
            serde_json::json!({"type": "error", "error": {"type": kind, "message": message}})
        },
    )
}

fn encode_messages_json(
    response: &LanguageResponse,
    model: impl Into<String>,
    mode: MessagesProjectionMode,
) -> Result<Value, Error> {
    bounded_json(
        project_messages(response, &public_model(model)?, mode)?,
        JSON_LIMIT_MESSAGE,
    )
}

fn project_messages(
    response: &LanguageResponse,
    model: &ModelId,
    mode: MessagesProjectionMode,
) -> Result<Value, Error> {
    let mut budget = WireBudget::new(DEFAULT_JSON_RESPONSE_LIMIT_BYTES, JSON_LIMIT_MESSAGE);
    let suppress_content = matches!(
        response.termination(),
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
            | LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter)
    );
    budget.charge(512)?;
    budget.json(model)?;
    budget.json(
        &response
            .id()
            .unwrap_or("msg_00000000000000000000000000000000"),
    )?;
    if !suppress_content
        && matches!(
            response.termination(),
            LanguageTermination::Completed(LanguageCompletionReason::Stop)
        )
        && let Some(sequence) = response
            .provider_metadata()
            .get(PROTOCOL_ID)
            .and_then(|metadata| metadata.get("stop_sequence"))
            .and_then(Value::as_str)
    {
        budget.json(sequence)?;
    }
    for part in response.content() {
        match part {
            ContentPart::Text { text } if !suppress_content => {
                budget.charge(br#"{"type":"text","text":},"#.len())?;
                budget.json(text)?;
            }
            ContentPart::ToolCall(call) if !suppress_content => {
                budget.charge(br#"{"type":"tool_use","id":,"name":,"input":},"#.len())?;
                budget.json(call.id())?;
                budget.json(call.name())?;
                budget.json(call.arguments())?;
            }
            ContentPart::Refusal {
                reason: Some(reason),
            } => {
                budget.charge(128)?;
                budget.json(reason)?;
                budget.json(reason)?;
            }
            _ => {}
        }
    }
    encode_messages_response_with_mode(response, model, mode)
}

fn public_model(model: impl Into<String>) -> Result<ModelId, Error> {
    ModelId::new(model).map_err(|source| {
        Error::invalid_input("invalid public Anthropic Messages model ID").with_source(source)
    })
}
