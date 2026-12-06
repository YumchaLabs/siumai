//! Server projection for OpenAI Chat Completions SSE.

use std::pin::Pin;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use siumai_core::{Error, LanguageStream, LanguageStreamEvent, ModelId, StreamTerminal};
use siumai_protocol_openai::chat_completions::ChatCompletionsSseEncoder;

/// Encode a canonical language stream using `model` as its public wire model ID.
///
/// Each item is one complete SSE frame. The codec emits `[DONE]` on a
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
                    yield frame;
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
                yield frame;
            }
            if encoder.terminal_seen() {
                break;
            }
        }
        encoder.finish()?;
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
