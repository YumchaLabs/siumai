//! Bounded gateway codecs for OpenAI Chat Completions.

use std::{io, pin::Pin};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use siumai_core::{
    Error, LanguageResponse, LanguageStream, LanguageStreamEvent, ModelId, StreamTerminal,
};
pub use siumai_protocol_openai::chat_completions::DecodedChatCompletionsRequest;
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsSseEncoder, decode_chat_completions_request, encode_chat_completions_response,
};

use crate::protocol::{bounded_frame, bounded_json, check_request_body};

const FRAME_LIMIT_MESSAGE: &str = "Chat Completions SSE frame exceeded the server byte limit";

/// Decode a Chat Completions request under the server's default body byte limit.
pub fn decode_openai_chat_request(body: &[u8]) -> Result<DecodedChatCompletionsRequest, Error> {
    check_request_body(body)?;
    decode_chat_completions_request(body)
}

/// Project a canonical response into bounded Chat Completions JSON using the public model ID.
pub fn encode_language_response_as_openai_chat_json(
    response: &LanguageResponse,
    model: &str,
) -> Result<Value, Error> {
    bounded_json(
        encode_chat_completions_response(response, model)?,
        io::sink(),
        "Chat Completions response exceeded the JSON byte limit",
    )
}

/// Encode a canonical language stream using `model` as its public wire model ID.
///
/// Each item is one complete, bounded SSE frame. The codec emits `[DONE]` on a
/// representable terminal event. Encoding and lifecycle errors terminate the
/// stream with an error item.
pub fn encode_language_stream_as_openai_sse(
    mut stream: LanguageStream,
    model: impl Into<String>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    let model = model.into();
    Box::pin(async_stream::try_stream! {
        let model = ModelId::new(model).map_err(|source| {
            Error::invalid_input("invalid public Chat Completions model ID").with_source(source)
        })?;
        let mut encoder = ChatCompletionsSseEncoder::new();
        let mut started = false;

        while let Some(event) = stream.next().await {
            if !started && !matches!(event, LanguageStreamEvent::Started { .. }) {
                let id = match &event {
                    LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                        response.id().map(str::to_owned)
                    }
                    _ => None,
                };
                for frame in encoder.encode(&LanguageStreamEvent::Started {
                    id,
                    model: Some(model.clone()),
                })? {
                    yield bounded_frame(frame, FRAME_LIMIT_MESSAGE)?;
                }
            }
            started = true;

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
                LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }) => {
                    // Digest unrepresentable partial output at the client-facing SSE boundary
                    // so clients still receive a sanitized error frame and `[DONE]`.
                    LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                        error: Error::new(error.kind(), "language stream failed"),
                        partial: None,
                    })
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { .. }) => {
                    LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                        reason: "language stream cancelled".to_string(),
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
        encoder.finish()?;
    })
}

/// Turn a canonical response into bounded Chat Completions JSON for Axum.
#[cfg(feature = "axum")]
pub fn into_openai_chat_json_response(
    response: &LanguageResponse,
    model: &str,
) -> axum::response::Response {
    crate::axum::openai_json_response(model, |model| {
        encode_chat_completions_response(response, model)
    })
}

/// Turn a canonical model stream into an Axum Chat Completions SSE response.
#[cfg(feature = "axum")]
pub fn into_openai_chat_sse_response(
    stream: LanguageStream,
    model: impl Into<String>,
) -> axum::response::Response {
    use axum::body::Body;

    crate::axum::data_sse_response(Body::from_stream(encode_language_stream_as_openai_sse(
        stream, model,
    )))
}
