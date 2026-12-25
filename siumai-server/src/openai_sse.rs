//! Bounded gateway codecs for OpenAI Chat Completions.

use std::{collections::BTreeMap, pin::Pin};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use siumai_core::{
    ContentPart, Error, LanguageResponse, LanguageStream, LanguageStreamEvent, ModelId,
    StreamTerminal,
};
pub use siumai_protocol_openai::chat_completions::DecodedChatCompletionsRequest;
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsSseEncoder, decode_chat_completions_request, encode_chat_completions_response,
};

use crate::protocol::{
    TextLanes, WireBudget, bounded_frame_with_limit, bounded_json, check_request_body,
};
use crate::{DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_SSE_EVENT_LIMIT_BYTES};

const FRAME_LIMIT_MESSAGE: &str = "Chat Completions SSE frame exceeded the server byte limit";
const JSON_LIMIT_MESSAGE: &str = "Chat Completions response exceeded the JSON byte limit";

/// Options controlling OpenAI Chat Completions SSE projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenAiChatSseOptions {
    include_usage: bool,
}

impl Default for OpenAiChatSseOptions {
    fn default() -> Self {
        Self {
            include_usage: true,
        }
    }
}

impl OpenAiChatSseOptions {
    /// Create default options (emits usage chunks).
    pub fn new() -> Self {
        Self::default()
    }

    /// Derive SSE projection options from a decoded inbound Chat Completions request.
    pub fn from_request(decoded: &DecodedChatCompletionsRequest) -> Self {
        Self {
            include_usage: decoded.include_usage,
        }
    }

    /// Control whether usage SSE chunks are emitted.
    pub fn with_include_usage(mut self, include_usage: bool) -> Self {
        self.include_usage = include_usage;
        self
    }

    /// Return whether usage SSE chunks are emitted.
    pub const fn include_usage(self) -> bool {
        self.include_usage
    }
}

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
    bounded_json(project_chat_response(response, model)?, JSON_LIMIT_MESSAGE)
}

fn project_chat_response(response: &LanguageResponse, model: &str) -> Result<Value, Error> {
    let mut budget = WireBudget::new(DEFAULT_JSON_RESPONSE_LIMIT_BYTES, JSON_LIMIT_MESSAGE);
    budget.charge(1024)?;
    budget.json(model)?;
    if let Some(id) = response.id() {
        budget.json(id)?;
    }
    for part in response.content() {
        match part {
            ContentPart::Text { text }
            | ContentPart::Reasoning { text }
            | ContentPart::Refusal { reason: Some(text) } => budget.json(text)?,
            ContentPart::ToolCall(call) => {
                budget.charge(384)?;
                budget.json(call.id())?;
                budget.json(call.name())?;
                budget.tool_arguments(call)?;
            }
            _ => {}
        }
    }
    encode_chat_completions_response(response, model)
}

/// Encode a canonical language stream using `model` as its public wire model ID.
///
/// Each item is one complete, bounded SSE frame. The codec emits `[DONE]` on a
/// representable terminal event. Encoding and lifecycle errors terminate the
/// stream with an error item.
pub fn encode_language_stream_as_openai_sse(
    stream: LanguageStream,
    model: impl Into<String>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    encode_language_stream_as_openai_sse_with_options(
        stream,
        model,
        OpenAiChatSseOptions::default(),
    )
}

/// Encode a canonical language stream with explicit OpenAI Chat Completions SSE options.
pub fn encode_language_stream_as_openai_sse_with_options(
    stream: LanguageStream,
    model: impl Into<String>,
    options: OpenAiChatSseOptions,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    encode_openai_sse_with_limit(stream, model, options, DEFAULT_SSE_EVENT_LIMIT_BYTES)
}

fn encode_openai_sse_with_limit(
    mut stream: LanguageStream,
    model: impl Into<String>,
    options: OpenAiChatSseOptions,
    frame_limit: usize,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    let model = model.into();
    Box::pin(async_stream::try_stream! {
        let model = ModelId::new(model).map_err(|source| {
            Error::invalid_input("invalid public Chat Completions model ID").with_source(source)
        })?;
        let mut encoder = ChatCompletionsSseEncoder::new()
            .with_include_usage(options.include_usage());
        let mut budget = ChatFrameBudget::new(&model, frame_limit)?;
        let mut started = false;

        while let Some(event) = stream.next().await {
            if !started && !matches!(event, LanguageStreamEvent::Started { .. }) {
                let id = match &event {
                    LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                        response.id().map(str::to_owned)
                    }
                    _ => None,
                };
                let start = LanguageStreamEvent::Started {
                    id,
                    model: Some(model.clone()),
                };
                budget.check(&start)?;
                for frame in encoder.encode(&start)? {
                    yield bounded_frame_with_limit(frame, frame_limit, FRAME_LIMIT_MESSAGE)?;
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

struct ChatFrameBudget {
    frame: WireBudget,
    text: TextLanes,
    streamed_arguments: BTreeMap<String, bool>,
}

impl ChatFrameBudget {
    fn new(model: &ModelId, frame_limit: usize) -> Result<Self, Error> {
        let mut frame = WireBudget::new(frame_limit, FRAME_LIMIT_MESSAGE);
        // Cover the chunk envelope, field names, usage counters, and SSE framing.
        frame.charge(640)?;
        frame.json(model)?;
        Ok(Self {
            frame,
            text: TextLanes::default(),
            streamed_arguments: BTreeMap::new(),
        })
    }

    fn check(&mut self, event: &LanguageStreamEvent) -> Result<(), Error> {
        let mut frame = self.frame;
        match event {
            LanguageStreamEvent::Started { id, .. } => {
                if let Some(id) = id {
                    self.frame.json(id)?;
                } else {
                    self.frame.charge(64)?;
                }
            }
            LanguageStreamEvent::TextDelta { delta, .. } => {
                frame.json(delta)?;
                self.text.text += delta.len();
            }
            LanguageStreamEvent::ReasoningDelta { delta, .. } => {
                frame.json(delta)?;
                self.text.reasoning += delta.len();
            }
            LanguageStreamEvent::Refusal {
                reason: Some(reason),
            } => {
                frame.json(reason)?;
                self.text.refusal += reason.len();
            }
            LanguageStreamEvent::ToolInputStart { id, name, .. } => {
                frame.json(id)?;
                frame.json(name)?;
                self.streamed_arguments.insert(id.clone(), false);
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => {
                frame.json(id)?;
                frame.json(delta)?;
                if let Some(present) = self.streamed_arguments.get_mut(id) {
                    *present |= !delta.is_empty();
                }
            }
            LanguageStreamEvent::ToolCall(call) => {
                if self.streamed_arguments.get(call.id()) != Some(&true) {
                    check_call(frame, call)?;
                }
                self.streamed_arguments.insert(call.id().to_owned(), true);
            }
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                let mut text = self.text;
                for part in response.content() {
                    if let Some(suffix) = text.remaining_part(part) {
                        frame.json(suffix)?;
                    } else if let ContentPart::ToolCall(call) = part
                        && !self.streamed_arguments.contains_key(call.id())
                    {
                        check_call(frame, call)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn check_call(mut frame: WireBudget, call: &siumai_core::ToolCall) -> Result<(), Error> {
    frame.json(call.id())?;
    frame.json(call.name())?;
    frame.tool_arguments(call)
}

/// Turn a canonical response into bounded Chat Completions JSON for Axum.
#[cfg(feature = "axum")]
pub fn into_openai_chat_json_response(
    response: &LanguageResponse,
    model: &str,
) -> axum::response::Response {
    crate::axum::openai_json_response(model, |model| project_chat_response(response, model))
}

/// Turn a canonical model stream into an Axum Chat Completions SSE response.
#[cfg(feature = "axum")]
pub fn into_openai_chat_sse_response(
    stream: LanguageStream,
    model: impl Into<String>,
) -> axum::response::Response {
    into_openai_chat_sse_response_with_policy(
        stream,
        model,
        OpenAiChatSseOptions::default(),
        crate::GatewayPolicy::default(),
    )
}

/// Turn a canonical model stream into an Axum Chat Completions SSE response with explicit options.
#[cfg(feature = "axum")]
pub fn into_openai_chat_sse_response_with_options(
    stream: LanguageStream,
    model: impl Into<String>,
    options: OpenAiChatSseOptions,
) -> axum::response::Response {
    into_openai_chat_sse_response_with_policy(
        stream,
        model,
        options,
        crate::GatewayPolicy::default(),
    )
}

/// Turn a canonical model stream into an Axum Chat Completions SSE response with explicit options and policy.
#[cfg(feature = "axum")]
pub fn into_openai_chat_sse_response_with_policy(
    stream: LanguageStream,
    model: impl Into<String>,
    options: OpenAiChatSseOptions,
    policy: crate::GatewayPolicy,
) -> axum::response::Response {
    use axum::http::StatusCode;
    use serde_json::json;
    use siumai_core::ErrorKind;

    let model = model.into();
    if ModelId::new(&model).is_err() {
        return crate::axum::invalid_public_model_response_with_policy(
            |status, message| {
                let kind = if status == StatusCode::BAD_REQUEST {
                    "invalid_request_error"
                } else {
                    "server_error"
                };
                json!({"error": {"type": kind, "message": message}})
            },
            &policy,
        );
    }

    let frame_limit = policy.limits().sse_event_bytes();
    crate::axum::protocol_sse_response_with_policy(
        encode_openai_sse_with_limit(stream, model, options, frame_limit),
        &policy,
        |_, kind, limit| {
            let (code, message) = match kind {
                ErrorKind::InvalidInput => ("invalid_model", "invalid public model ID"),
                ErrorKind::ResponseLimit => (
                    "response_limit",
                    "response exceeded the SSE frame byte limit",
                ),
                ErrorKind::Timeout => ("timeout", "gateway stream idle timeout"),
                _ => ("server_error", "response stream could not be encoded"),
            };
            let data = json!({
                "error": {
                    "message": message,
                    "type": "stream_error",
                    "code": code,
                }
            });
            let error_frame = crate::json::bounded_sse_frame(None, &data, limit).map_or_else(
                |_| {
                    Bytes::from_static(
                        b"data: {\"error\":{\"message\":\"response stream could not be encoded\",\"type\":\"stream_error\",\"code\":\"server_error\"}}\n\n",
                    )
                },
                Bytes::from,
            );
            vec![error_frame, Bytes::from_static(b"data: [DONE]\n\n")]
        },
    )
}
