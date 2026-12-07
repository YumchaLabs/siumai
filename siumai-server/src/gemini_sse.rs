//! Bounded gateway codecs for Gemini GenerateContent.

use std::{io, pin::Pin};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use siumai_core::{Error, LanguageResponse, LanguageStream};
pub use siumai_protocol_gemini::generate_content::{
    DecodedGenerateContentRequest, GenerateContentFunctionCallingMode, GenerateContentServiceTier,
};
use siumai_protocol_gemini::generate_content::{
    GenerateContentSseEncoder, decode_generate_content_request, encode_generate_content_response,
};

use crate::protocol::{bounded_frame, bounded_json, check_request_body};

/// Decode a GenerateContent request under the default body byte limit.
///
/// The caller supplies the model and streaming mode from the route.
pub fn decode_gemini_generate_content_request(
    body: &[u8],
    model: &str,
    stream: bool,
) -> Result<DecodedGenerateContentRequest, Error> {
    check_request_body(body)?;
    decode_generate_content_request(body, model, stream)
}

/// Project a canonical response into bounded GenerateContent JSON using the public model ID.
pub fn encode_language_response_as_gemini_json(
    response: &LanguageResponse,
    model: &str,
) -> Result<Value, Error> {
    bounded_json(
        encode_generate_content_response(response, model)?,
        io::sink(),
        "Gemini GenerateContent response exceeded the JSON byte limit",
    )
}

/// Encode a canonical stream as bounded GenerateContent `data:` frames.
///
/// The upstream terminal outcome completes the stream. Projection failures
/// terminate it with an error item.
pub fn encode_language_stream_as_gemini_sse(
    stream: LanguageStream,
    model: impl Into<String>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    encode_frames(stream, GenerateContentSseEncoder::new(&model.into()))
}

fn encode_frames(
    mut stream: LanguageStream,
    encoder: Result<GenerateContentSseEncoder, Error>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    Box::pin(async_stream::try_stream! {
        let mut encoder = encoder?;
        while let Some(event) = stream.next().await {
            for frame in encoder.encode(&event)? {
                yield bounded_frame(frame, "Gemini GenerateContent SSE frame exceeded the server byte limit")?;
            }
            if encoder.terminal_seen() {
                break;
            }
        }
        encoder.finish()?;
    })
}

/// Turn a canonical response into bounded GenerateContent JSON for Axum.
#[cfg(feature = "axum")]
pub fn into_gemini_json_response(
    response: &LanguageResponse,
    model: &str,
) -> axum::response::Response {
    crate::axum::protocol_json_response(
        model,
        |model| encode_generate_content_response(response, model.as_str()),
        error_body,
    )
}

/// Turn a canonical stream into an Axum GenerateContent SSE response using only `data:` frames.
/// Invalid public model IDs produce a Gemini JSON error with HTTP 400.
#[cfg(feature = "axum")]
pub fn into_gemini_sse_response(
    stream: LanguageStream,
    model: impl Into<String>,
) -> axum::response::Response {
    use axum::http::StatusCode;
    use siumai_core::ErrorKind;

    let Ok(encoder) = GenerateContentSseEncoder::new(&model.into()) else {
        return crate::axum::invalid_public_model_response(error_body);
    };
    crate::axum::protocol_sse_response(encode_frames(stream, Ok(encoder)), |_, kind| {
        let (status, message) = match kind {
            ErrorKind::ResponseLimit => (
                StatusCode::BAD_GATEWAY,
                "response exceeded the SSE frame byte limit",
            ),
            _ => (
                StatusCode::BAD_GATEWAY,
                "response stream could not be encoded",
            ),
        };
        let data = error_body(status, message);
        Bytes::from(format!("data: {data}\n\n"))
    })
}

#[cfg(feature = "axum")]
fn error_body(status: axum::http::StatusCode, message: &str) -> Value {
    let kind = if status == axum::http::StatusCode::BAD_REQUEST {
        "INVALID_ARGUMENT"
    } else {
        "INTERNAL"
    };
    serde_json::json!({"error": {"code": status.as_u16(), "status": kind, "message": message}})
}
