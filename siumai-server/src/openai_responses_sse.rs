//! Bounded gateway codecs for OpenAI Responses.

use std::{io, pin::Pin};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use siumai_core::{
    Error, LanguageResponse, LanguageStream, LanguageStreamEvent, ModelId, StreamTerminal,
};
pub use siumai_protocol_openai::responses::DecodedResponsesRequest;
use siumai_protocol_openai::responses::{
    ResponsesSseEncoder, decode_responses_request, encode_responses_response,
};

use crate::protocol::{bounded_frame, bounded_json, check_request_body};

const FRAME_LIMIT_MESSAGE: &str = "OpenAI Responses SSE frame exceeded the server byte limit";

/// Decode a Responses request under the server's default body byte limit.
///
/// ```
/// use siumai_core::Message;
/// use siumai_server::decode_openai_responses_request;
///
/// let decoded = decode_openai_responses_request(
///     br#"{"model":"public-model","input":"Hello","stream":true}"#,
/// )?;
/// assert_eq!(decoded.model.as_str(), "public-model");
/// assert!(decoded.stream);
/// assert_eq!(decoded.request.messages, [Message::user("Hello")]);
/// # Ok::<(), siumai_core::Error>(())
/// ```
pub fn decode_openai_responses_request(body: &[u8]) -> Result<DecodedResponsesRequest, Error> {
    check_request_body(body)?;
    decode_responses_request(body)
}

/// Project a canonical response into bounded Responses JSON using the public model ID.
pub fn encode_language_response_as_openai_responses_json(
    response: &LanguageResponse,
    model: &str,
) -> Result<Value, Error> {
    bounded_json(
        encode_responses_response(response, model)?,
        io::sink(),
        "OpenAI Responses response exceeded the JSON byte limit",
    )
}

/// Encode a canonical stream as bounded, named Responses SSE frames.
///
/// Failed and cancelled outcomes use the codec's terminal events without
/// appending content carried only on the failure. Projection failures
/// terminate this stream with an error item.
pub fn encode_language_stream_as_openai_responses_sse(
    mut stream: LanguageStream,
    model: impl Into<String>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    let model = model.into();
    Box::pin(async_stream::try_stream! {
        let model = ModelId::new(model).map_err(|source| {
            Error::invalid_input("invalid public OpenAI Responses model ID").with_source(source)
        })?;
        let mut encoder = ResponsesSseEncoder::new().with_model(model);
        let mut started = false;
        while let Some(event) = stream.next().await {
            match &event {
                LanguageStreamEvent::Started { .. } => started = true,
                LanguageStreamEvent::ProviderOpaque(_) | LanguageStreamEvent::Terminal(_) => {}
                _ if !started => {
                    for frame in encoder.encode(&LanguageStreamEvent::Started { id: None, model: None })? {
                        yield bounded_frame(frame, FRAME_LIMIT_MESSAGE)?;
                    }
                    started = true;
                }
                _ => {}
            }
            let event = match event {
                LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }) => {
                    LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                        error: Error::new(error.kind(), "language stream failed"),
                        partial: None,
                    })
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { .. }) => {
                    LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                        reason: "language stream cancelled".to_owned(),
                        partial: None,
                    })
                }
                event => event,
            };
            for frame in encoder.encode(&event)? {
                yield bounded_frame(frame, FRAME_LIMIT_MESSAGE)?;
            }
            if encoder.terminal_seen() {
                break;
            }
        }
        for frame in encoder.finish()? {
            yield bounded_frame(frame, FRAME_LIMIT_MESSAGE)?;
        }
    })
}

/// Turn a canonical response into bounded OpenAI Responses JSON for Axum.
#[cfg(feature = "axum")]
pub fn into_openai_responses_json_response(
    response: &LanguageResponse,
    model: &str,
) -> axum::response::Response {
    crate::axum::openai_json_response(model, |model| encode_responses_response(response, model))
}

/// Turn a canonical stream into an Axum Responses SSE response with sanitized projection errors.
#[cfg(feature = "axum")]
pub fn into_openai_responses_sse_response(
    stream: LanguageStream,
    model: impl Into<String>,
) -> axum::response::Response {
    use serde_json::json;
    use siumai_core::ErrorKind;

    crate::axum::protocol_sse_response(
        encode_language_stream_as_openai_responses_sse(stream, model),
        |sequence_number, kind| {
            let (code, message) = match kind {
                ErrorKind::InvalidInput => ("invalid_model", "invalid public model ID"),
                ErrorKind::ResponseLimit => (
                    "response_limit",
                    "response exceeded the SSE frame byte limit",
                ),
                _ => ("server_error", "response stream could not be encoded"),
            };
            let data = json!({
                "type": "error",
                "sequence_number": sequence_number,
                "code": code,
                "message": message,
                "param": null,
            });
            Bytes::from(format!("event: error\ndata: {data}\n\n"))
        },
    )
}
