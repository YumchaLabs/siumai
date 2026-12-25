//! Bounded gateway codecs for Gemini GenerateContent.

use std::{collections::HashSet, pin::Pin};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use siumai_core::{
    Citation, ContentPart, Error, LanguageResponse, LanguageStream, LanguageStreamEvent, MediaData,
    MediaPart, OpaqueProviderItem, StreamTerminal, ToolCall,
};
pub use siumai_protocol_gemini::generate_content::{
    DecodedGenerateContentRequest, GenerateContentFunctionCallingMode, GenerateContentServiceTier,
};
use siumai_protocol_gemini::generate_content::{
    GENERATE_CONTENT_PART_KIND, GenerateContentSseEncoder, decode_generate_content_request,
    encode_generate_content_response,
};

use crate::protocol::{
    WireBudget, bounded_frame_with_limit, bounded_json, check_request_body, unstreamed_text,
};
use crate::{DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_SSE_EVENT_LIMIT_BYTES};

const FRAME_LIMIT_MESSAGE: &str = "Gemini GenerateContent SSE frame exceeded the server byte limit";
const JSON_LIMIT_MESSAGE: &str = "Gemini GenerateContent response exceeded the JSON byte limit";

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
    bounded_json(project_response(response, model)?, JSON_LIMIT_MESSAGE)
}

/// Encode a canonical stream as bounded GenerateContent `data:` frames.
///
/// The upstream terminal outcome completes the stream. Projection failures
/// terminate it with an error item.
pub fn encode_language_stream_as_gemini_sse(
    stream: LanguageStream,
    model: impl Into<String>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    let model = model.into();
    let encoder = GenerateContentSseEncoder::new(&model);
    encode_frames(stream, encoder, model, DEFAULT_SSE_EVENT_LIMIT_BYTES)
}

fn encode_frames(
    mut stream: LanguageStream,
    encoder: Result<GenerateContentSseEncoder, Error>,
    model: String,
    frame_limit: usize,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    Box::pin(async_stream::try_stream! {
        let mut encoder = encoder?;
        let mut budget = GeminiFrameBudget::new(&model, frame_limit)?;
        while let Some(event) = stream.next().await {
            budget.check(&event)?;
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

fn project_response(response: &LanguageResponse, model: &str) -> Result<Value, Error> {
    let mut budget = WireBudget::new(DEFAULT_JSON_RESPONSE_LIMIT_BYTES, JSON_LIMIT_MESSAGE);
    charge_envelope(&mut budget, model)?;
    charge_response_id(&mut budget, response.id())?;
    let mut grounding = HashSet::new();
    for part in response.content() {
        match part {
            ContentPart::Text { text }
            | ContentPart::Reasoning { text }
            | ContentPart::Refusal { reason: Some(text) } => charge_text(&mut budget, text)?,
            ContentPart::ToolCall(call) => charge_call(&mut budget, call)?,
            ContentPart::Media(media) => charge_media(&mut budget, media)?,
            ContentPart::Citation(citation) => {
                if let Some(source) = grounding_fields(citation)
                    && grounding.insert(source.0)
                {
                    charge_grounding(&mut budget, source)?;
                }
            }
            ContentPart::ProviderOpaque(item) => {
                if let Some(part) = native_part(item) {
                    budget.charge(1)?;
                    budget.json(part)?;
                }
            }
            _ => {}
        }
    }
    encode_generate_content_response(response, model)
}

struct GeminiFrameBudget {
    frame: WireBudget,
    has_id: bool,
    streamed_text_bytes: usize,
    streamed_reasoning_bytes: usize,
    grounding: HashSet<String>,
}

impl GeminiFrameBudget {
    fn new(model: &str, frame_limit: usize) -> Result<Self, Error> {
        let mut frame = WireBudget::new(frame_limit, FRAME_LIMIT_MESSAGE);
        charge_envelope(&mut frame, model)?;
        Ok(Self {
            frame,
            has_id: false,
            streamed_text_bytes: 0,
            streamed_reasoning_bytes: 0,
            grounding: HashSet::new(),
        })
    }

    fn check(&mut self, event: &LanguageStreamEvent) -> Result<(), Error> {
        let mut frame = self.frame;
        if !self.has_id {
            let id = match event {
                LanguageStreamEvent::Started { id, .. } => id.as_deref(),
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    response.id()
                }
                _ => None,
            };
            charge_response_id(&mut frame, id)?;
            if id.is_some() {
                self.frame = frame;
                self.has_id = true;
            }
        }
        match event {
            LanguageStreamEvent::TextDelta { delta, .. }
            | LanguageStreamEvent::Refusal {
                reason: Some(delta),
            } => {
                charge_text(&mut frame, delta)?;
                self.streamed_text_bytes += delta.len();
            }
            LanguageStreamEvent::ReasoningDelta { delta, .. } => {
                charge_text(&mut frame, delta)?;
                self.streamed_reasoning_bytes += delta.len();
            }
            LanguageStreamEvent::ToolCall(call) => charge_call(&mut frame, call)?,
            LanguageStreamEvent::Citation(citation) => {
                if let Some(source) = grounding_fields(citation)
                    && !self.grounding.contains(source.0)
                {
                    charge_grounding(&mut frame, source)?;
                    self.grounding.insert(source.0.to_owned());
                }
            }
            LanguageStreamEvent::ProviderOpaque(item) => {
                if let Some(part) = native_part(item)
                    && part.get("functionCall").is_none()
                {
                    frame.json(part)?;
                }
            }
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                self.check_terminal(frame, response)?
            }
            _ => {}
        }
        Ok(())
    }

    fn check_terminal(&self, frame: WireBudget, response: &LanguageResponse) -> Result<(), Error> {
        let mut text = self.streamed_text_bytes;
        let mut reasoning = self.streamed_reasoning_bytes;
        let mut grounding_budget = frame;
        let mut grounding = HashSet::new();
        let mut previous_call = None::<&ToolCall>;
        for part in response.content() {
            let mut part_budget = frame;
            match part {
                ContentPart::Text { text: part } | ContentPart::Refusal { reason: Some(part) } => {
                    charge_text(&mut part_budget, unstreamed_text(part, &mut text))?;
                }
                ContentPart::Reasoning { text: part } => {
                    charge_text(&mut part_budget, unstreamed_text(part, &mut reasoning))?;
                }
                ContentPart::Media(media) => charge_media(&mut part_budget, media)?,
                ContentPart::ToolCall(call) => charge_call(&mut part_budget, call)?,
                ContentPart::ProviderOpaque(item) => {
                    if let Some(part) = native_part(item) {
                        part_budget.json(part)?;
                        // A native companion can acquire the canonical ID and an empty args object.
                        if part.get("functionCall").is_some()
                            && let Some(call) = previous_call
                        {
                            part_budget.charge(24)?;
                            part_budget.json(call.id())?;
                        }
                    }
                }
                ContentPart::Citation(citation) => {
                    if let Some(source) = grounding_fields(citation)
                        && !self.grounding.contains(source.0)
                        && grounding.insert(source.0)
                    {
                        charge_grounding(&mut grounding_budget, source)?;
                    }
                }
                _ => {}
            }
            previous_call = match part {
                ContentPart::ToolCall(call) => Some(call),
                _ => None,
            };
        }
        Ok(())
    }
}

fn charge_envelope(budget: &mut WireBudget, model: &str) -> Result<(), Error> {
    // Fixed candidate fields, optional finish reason, token counters, and SSE delimiters.
    budget.charge(640)?;
    budget.json(model)
}

fn charge_response_id(budget: &mut WireBudget, id: Option<&str>) -> Result<(), Error> {
    match id {
        Some(id) => budget.json(id),
        None => budget.charge(64),
    }
}

fn charge_text(budget: &mut WireBudget, text: &str) -> Result<(), Error> {
    budget.charge(br#"{"text":,"thought":true},"#.len())?;
    budget.json(text)
}

fn charge_call(budget: &mut WireBudget, call: &ToolCall) -> Result<(), Error> {
    budget.charge(br#"{"functionCall":{"id":,"name":,"args":}},"#.len())?;
    budget.json(call.id())?;
    budget.json(call.name())?;
    budget.json(call.arguments())
}

fn charge_media(budget: &mut WireBudget, media: &MediaPart) -> Result<(), Error> {
    budget.json(&media.media_type)?;
    match &media.data {
        MediaData::Bytes(bytes) => {
            budget.charge(br#"{"inlineData":{"mimeType":,"data":""}},"#.len())?;
            budget.charge(bytes.len().div_ceil(3).saturating_mul(4))
        }
        MediaData::Url(url) => {
            budget.charge(br#"{"fileData":{"mimeType":,"fileUri":}},"#.len())?;
            budget.json(url)
        }
        _ => Ok(()),
    }
}

fn native_part(item: &OpaqueProviderItem) -> Option<&Value> {
    let origin = item.provenance();
    (item.kind() == GENERATE_CONTENT_PART_KIND
        && origin.protocol().as_str() == "gemini-generate-content"
        && matches!(
            origin.provider().as_str(),
            "google" | "google-vertex-gemini"
        ))
    .then(|| item.data())
}

fn grounding_fields(citation: &Citation) -> Option<(&str, Option<&str>)> {
    // Mirror the codec's omission of unrepresentable URI and title fields for accounting.
    let uri = citation.url().filter(|uri| {
        uri.len() <= 16 * 1024
            && !uri.chars().any(|ch| ch.is_control() || ch.is_whitespace())
            && ["https://", "http://"].iter().any(|prefix| {
                uri.strip_prefix(prefix)
                    .is_some_and(|rest| !rest.is_empty())
            })
    })?;
    let title = citation.title.as_deref().filter(|text| {
        !text.is_empty() && text.len() <= 4 * 1024 && !text.chars().any(char::is_control)
    });
    Some((uri, title))
}

fn charge_grounding(
    budget: &mut WireBudget,
    (uri, title): (&str, Option<&str>),
) -> Result<(), Error> {
    budget.charge(br#"{"web":{"uri":,"title":}},"#.len())?;
    budget.json(uri)?;
    budget.json(&title)
}

/// Turn a canonical response into bounded GenerateContent JSON for Axum.
#[cfg(feature = "axum")]
pub fn into_gemini_json_response(
    response: &LanguageResponse,
    model: &str,
) -> axum::response::Response {
    crate::axum::protocol_json_response(
        model,
        |model| project_response(response, model.as_str()),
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
    into_gemini_sse_response_with_policy(stream, model, crate::GatewayPolicy::default())
}

/// Turn a canonical stream into an Axum GenerateContent SSE response with an explicit gateway policy.
/// Invalid public model IDs produce a Gemini JSON error with HTTP 400.
#[cfg(feature = "axum")]
pub fn into_gemini_sse_response_with_policy(
    stream: LanguageStream,
    model: impl Into<String>,
    policy: crate::GatewayPolicy,
) -> axum::response::Response {
    use axum::http::StatusCode;
    use siumai_core::ErrorKind;

    let model = model.into();
    let Ok(encoder) = GenerateContentSseEncoder::new(&model) else {
        return crate::axum::invalid_public_model_response_with_policy(error_body, &policy);
    };
    let frame_limit = policy.limits().sse_event_bytes();
    crate::axum::protocol_sse_response_with_policy(
        encode_frames(stream, Ok(encoder), model, frame_limit),
        &policy,
        |_, kind, limit| {
            let (status, message) = match kind {
                ErrorKind::ResponseLimit => (
                    StatusCode::BAD_GATEWAY,
                    "response exceeded the SSE frame byte limit",
                ),
                ErrorKind::Timeout => (StatusCode::GATEWAY_TIMEOUT, "gateway stream idle timeout"),
                _ => (
                    StatusCode::BAD_GATEWAY,
                    "response stream could not be encoded",
                ),
            };
            let data = error_body(status, message);
            let frame = crate::json::bounded_sse_frame(None, &data, limit).map_or_else(
                |_| {
                    Bytes::from_static(
                        b"data: {\"error\":{\"code\":502,\"status\":\"INTERNAL\"}}\n\n",
                    )
                },
                Bytes::from,
            );
            vec![frame]
        },
    )
}

#[cfg(feature = "axum")]
fn error_body(status: axum::http::StatusCode, message: &str) -> Value {
    let kind = if status == axum::http::StatusCode::BAD_REQUEST {
        "INVALID_ARGUMENT"
    } else if status == axum::http::StatusCode::GATEWAY_TIMEOUT {
        "DEADLINE_EXCEEDED"
    } else {
        "INTERNAL"
    };
    serde_json::json!({"error": {"code": status.as_u16(), "status": kind, "message": message}})
}
