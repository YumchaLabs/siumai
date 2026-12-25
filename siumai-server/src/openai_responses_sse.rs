//! Bounded gateway codecs for OpenAI Responses.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    pin::Pin,
};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use siumai_core::{
    Citation, ContentPart, Error, LanguageResponse, LanguageStream, LanguageStreamEvent, ModelId,
    StreamTerminal, ToolCall,
};
pub use siumai_protocol_openai::responses::DecodedResponsesRequest;
use siumai_protocol_openai::responses::{
    ResponsesSseEncoder, decode_responses_request, encode_responses_response,
};

use crate::protocol::{
    TextLanes, WireBudget, bounded_frame_with_limit, bounded_json, check_request_body,
};
use crate::{DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_SSE_EVENT_LIMIT_BYTES};

const FRAME_LIMIT_MESSAGE: &str = "OpenAI Responses SSE frame exceeded the server byte limit";
const JSON_LIMIT_MESSAGE: &str = "OpenAI Responses response exceeded the JSON byte limit";
// Include the response envelope, status, usage counters, event name, sequence and delimiters.
const RESPONSE_ENVELOPE_BYTES: usize = 768;
// Includes each generated item ID, its fixed fields, and the output-array separator.
const OUTPUT_ITEM_OVERHEAD_BYTES: usize = 256;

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
        project_responses_response(response, model)?,
        JSON_LIMIT_MESSAGE,
    )
}

/// Encode a canonical stream as bounded, named Responses SSE frames.
///
/// Failed and cancelled outcomes use the codec's terminal events without
/// appending content carried only on the failure. Projection failures
/// terminate this stream with an error item.
pub fn encode_language_stream_as_openai_responses_sse(
    stream: LanguageStream,
    model: impl Into<String>,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    encode_responses_sse_with_limit(stream, model, DEFAULT_SSE_EVENT_LIMIT_BYTES)
}

fn encode_responses_sse_with_limit(
    mut stream: LanguageStream,
    model: impl Into<String>,
    frame_limit: usize,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>> {
    let model = model.into();
    Box::pin(async_stream::try_stream! {
        let model = ModelId::new(model).map_err(|source| {
            Error::invalid_input("invalid public OpenAI Responses model ID").with_source(source)
        })?;
        let mut budget = ResponsesFrameBudget::new(model.as_str(), frame_limit)?;
        let mut encoder = ResponsesSseEncoder::new().with_model(model);
        let mut started = false;
        while let Some(event) = stream.next().await {
            match &event {
                LanguageStreamEvent::Started { .. } => started = true,
                LanguageStreamEvent::ProviderOpaque(_) | LanguageStreamEvent::Terminal(_) => {}
                _ if !started => {
                    let start = LanguageStreamEvent::Started { id: None, model: None };
                    budget.check(&start)?;
                    for frame in encoder.encode(&start)? {
                        yield bounded_frame_with_limit(frame, frame_limit, FRAME_LIMIT_MESSAGE)?;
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
            budget.check(&event)?;
            for frame in encoder.encode(&event)? {
                yield bounded_frame_with_limit(frame, frame_limit, FRAME_LIMIT_MESSAGE)?;
            }
            if encoder.terminal_seen() {
                break;
            }
        }
        for frame in encoder.finish()? {
            yield bounded_frame_with_limit(frame, frame_limit, FRAME_LIMIT_MESSAGE)?;
        }
    })
}

fn project_responses_response(response: &LanguageResponse, model: &str) -> Result<Value, Error> {
    let budget = WireBudget::new(DEFAULT_JSON_RESPONSE_LIMIT_BYTES, JSON_LIMIT_MESSAGE);
    let mut frame = response_envelope(budget, model)?;
    charge_response_id(&mut frame, response.id())?;
    ResponsesFrameBudget::empty(frame).check_terminal(frame, response.content())?;
    encode_responses_response(response, model)
}

struct ResponsesFrameBudget {
    frame: WireBudget,
    id_seen: bool,
    streamed: TextLanes,
    text_items: usize,
    last_item_is_refusal: bool,
    tools: BTreeMap<String, ToolSize>,
    annotations: HashSet<UrlAnnotation<'static>>,
    annotation_bytes: usize,
}

impl ResponsesFrameBudget {
    fn new(model: &str, frame_limit: usize) -> Result<Self, Error> {
        let budget = WireBudget::new(frame_limit, FRAME_LIMIT_MESSAGE);
        Ok(Self::empty(response_envelope(budget, model)?))
    }

    fn empty(frame: WireBudget) -> Self {
        Self {
            frame,
            id_seen: false,
            streamed: TextLanes::default(),
            text_items: 0,
            last_item_is_refusal: false,
            tools: BTreeMap::new(),
            annotations: HashSet::new(),
            annotation_bytes: 0,
        }
    }

    fn check(&mut self, event: &LanguageStreamEvent) -> Result<(), Error> {
        let mut frame = self.frame;
        if !self.id_seen {
            charge_response_id(&mut frame, response_id(event))?;
        }
        match event {
            LanguageStreamEvent::Started { .. } => {
                self.frame = frame;
                self.id_seen = true;
            }
            LanguageStreamEvent::TextStart { .. } | LanguageStreamEvent::ReasoningStart { .. } => {
                self.text_items += 1;
                self.last_item_is_refusal = false;
            }
            LanguageStreamEvent::TextDelta { delta, .. } => {
                self.streamed.text += frame.measure(delta)? - 2
            }
            LanguageStreamEvent::ReasoningDelta { delta, .. } => {
                self.streamed.reasoning += frame.measure(delta)? - 2
            }
            LanguageStreamEvent::Refusal { reason } => {
                self.streamed.refusal += frame.measure(reason.as_deref().unwrap_or(""))? - 2;
                if !self.last_item_is_refusal {
                    self.text_items += 1;
                    self.last_item_is_refusal = true;
                }
            }
            LanguageStreamEvent::ToolInputStart { id, name, .. } => {
                let size = ToolSize::new(frame, id, name)?;
                self.tools.insert(id.clone(), size);
                self.last_item_is_refusal = false;
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => {
                let bytes = frame.measure(delta)? - 2;
                if let Some(tool) = self.tools.get_mut(id) {
                    tool.arguments += bytes;
                }
            }
            LanguageStreamEvent::ToolCall(call) => {
                let mut size = ToolSize::completed(frame, call)?;
                if let Some(streamed) = self.tools.get(call.id()) {
                    size = size.max(*streamed);
                } else {
                    self.last_item_is_refusal = false;
                }
                frame.charge(size.total())?;
                self.tools.insert(call.id().to_owned(), size);
            }
            LanguageStreamEvent::Citation(citation) => {
                if let Some(annotation) = UrlAnnotation::new(citation)
                    && !self.annotations.contains(&annotation)
                {
                    let bytes = annotation.size(frame)?;
                    frame.charge(self.annotation_bytes)?;
                    frame.charge(bytes)?;
                    self.annotation_bytes += bytes;
                    self.annotations.insert(annotation.into_owned());
                }
            }
            LanguageStreamEvent::Terminal(terminal) => {
                let content = match terminal {
                    StreamTerminal::Completed { response } => response.content(),
                    // The server strips failed and cancelled partial payloads before encoding.
                    _ => &[],
                };
                self.check_terminal(frame, content)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn check_terminal(&self, mut frame: WireBudget, content: &[ContentPart]) -> Result<(), Error> {
        let mut terminal_text = TextLanes::default();
        let mut terminal_tools = BTreeMap::new();
        let mut accounted_annotations = HashSet::new();
        let mut pending_annotation_bytes = self.annotation_bytes;
        // A refusal can be synthesized when the terminal reason has no refusal content.
        frame.charge((self.text_items + 1).saturating_mul(OUTPUT_ITEM_OVERHEAD_BYTES))?;
        for part in content {
            match part {
                ContentPart::Text { text }
                | ContentPart::Reasoning { text }
                | ContentPart::Refusal { reason: Some(text) } => {
                    frame.charge(OUTPUT_ITEM_OVERHEAD_BYTES)?;
                    let bytes = frame.measure(text)? - 2;
                    match part {
                        ContentPart::Text { .. } => terminal_text.text += bytes,
                        ContentPart::Reasoning { .. } => terminal_text.reasoning += bytes,
                        _ => terminal_text.refusal += bytes,
                    }
                }
                ContentPart::Refusal { reason: None } => {
                    frame.charge(OUTPUT_ITEM_OVERHEAD_BYTES)?
                }
                ContentPart::ToolCall(call) => {
                    let terminal = ToolSize::completed(frame, call)?;
                    let size = self
                        .tools
                        .get(call.id())
                        .map_or(terminal, |streamed| terminal.max(*streamed));
                    frame.charge(size.total())?;
                    terminal_tools.insert(call.id(), ());
                }
                ContentPart::Citation(citation) => {
                    if let Some(annotation) = UrlAnnotation::new(citation) {
                        let bytes = annotation.size(frame)?;
                        if self.annotations.contains(&annotation)
                            && accounted_annotations.insert(annotation)
                        {
                            pending_annotation_bytes -= bytes;
                        }
                        frame.charge(bytes)?;
                    }
                }
                _ => {}
            }
        }
        // The codec rejects additional same-lane items or extensions when it cannot reconcile
        // their streamed prefixes. Thus each lane's escaped content fits the larger account.
        frame.charge(self.streamed.text.max(terminal_text.text))?;
        frame.charge(self.streamed.reasoning.max(terminal_text.reasoning))?;
        frame.charge(self.streamed.refusal.max(terminal_text.refusal))?;
        frame.charge(pending_annotation_bytes)?;
        for (id, size) in &self.tools {
            if !terminal_tools.contains_key(id.as_str()) {
                frame.charge(size.total())?;
            }
        }
        Ok(())
    }
}

fn response_envelope(mut budget: WireBudget, model: &str) -> Result<WireBudget, Error> {
    budget.charge(RESPONSE_ENVELOPE_BYTES)?;
    budget.json(model)?;
    Ok(budget)
}

fn charge_response_id(budget: &mut WireBudget, id: Option<&str>) -> Result<(), Error> {
    match id {
        Some(id) => {
            budget.charge("resp_".len())?;
            budget.json(id)
        }
        None => budget.charge(64),
    }
}

fn response_id(event: &LanguageStreamEvent) -> Option<&str> {
    match event {
        LanguageStreamEvent::Started { id, .. } => id.as_deref(),
        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => response.id(),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct ToolSize {
    identity: usize,
    arguments: usize,
}

impl ToolSize {
    fn new(frame: WireBudget, id: &str, name: &str) -> Result<Self, Error> {
        Ok(Self {
            identity: frame.measure(id)? + frame.measure(name)?,
            arguments: 0,
        })
    }

    fn completed(mut frame: WireBudget, call: &ToolCall) -> Result<Self, Error> {
        let mut tool = Self::new(frame, call.id(), call.name())?;
        let before = frame.remaining();
        frame.tool_arguments(call)?;
        tool.arguments = before - frame.remaining();
        Ok(tool)
    }

    fn max(self, other: Self) -> Self {
        Self {
            identity: self.identity.max(other.identity),
            arguments: self.arguments.max(other.arguments),
        }
    }

    fn total(self) -> usize {
        OUTPUT_ITEM_OVERHEAD_BYTES + self.identity + self.arguments
    }
}

#[derive(PartialEq, Eq, Hash)]
struct UrlAnnotation<'a> {
    url: Cow<'a, str>,
    title: Cow<'a, str>,
    start: u64,
    end: u64,
}

impl<'a> UrlAnnotation<'a> {
    fn new(citation: &'a Citation) -> Option<Self> {
        let start = citation.start.or(citation.end).unwrap_or_default();
        Some(Self {
            url: Cow::Borrowed(citation.url()?),
            title: Cow::Borrowed(citation.title.as_deref().unwrap_or("")),
            start,
            end: citation.end.unwrap_or(start),
        })
    }

    fn size(&self, mut frame: WireBudget) -> Result<usize, Error> {
        // Field names, the citation type, numeric offsets, and one separator.
        const ANNOTATION_OVERHEAD: usize = 124;
        let before = frame.remaining();
        frame.charge(ANNOTATION_OVERHEAD)?;
        frame.json(self.url.as_ref())?;
        frame.json(self.title.as_ref())?;
        Ok(before - frame.remaining())
    }

    fn into_owned(self) -> UrlAnnotation<'static> {
        UrlAnnotation {
            url: Cow::Owned(self.url.into_owned()),
            title: Cow::Owned(self.title.into_owned()),
            start: self.start,
            end: self.end,
        }
    }
}

/// Turn a canonical response into bounded OpenAI Responses JSON for Axum.
#[cfg(feature = "axum")]
pub fn into_openai_responses_json_response(
    response: &LanguageResponse,
    model: &str,
) -> axum::response::Response {
    crate::axum::openai_json_response(model, |model| project_responses_response(response, model))
}

/// Turn a canonical stream into an Axum Responses SSE response with sanitized projection errors.
#[cfg(feature = "axum")]
pub fn into_openai_responses_sse_response(
    stream: LanguageStream,
    model: impl Into<String>,
) -> axum::response::Response {
    into_openai_responses_sse_response_with_policy(stream, model, crate::GatewayPolicy::default())
}

/// Turn a canonical stream into an Axum Responses SSE response with an explicit gateway policy.
#[cfg(feature = "axum")]
pub fn into_openai_responses_sse_response_with_policy(
    stream: LanguageStream,
    model: impl Into<String>,
    policy: crate::GatewayPolicy,
) -> axum::response::Response {
    use serde_json::json;
    use siumai_core::ErrorKind;

    let frame_limit = policy.limits().sse_event_bytes();
    crate::axum::protocol_sse_response_with_policy(
        encode_responses_sse_with_limit(stream, model, frame_limit),
        &policy,
        |sequence_number, kind, limit| {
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
                "type": "error",
                "sequence_number": sequence_number,
                "code": code,
                "message": message,
                "param": null,
            });
            let frame = crate::json::bounded_sse_frame(Some("error"), &data, limit).map_or_else(
                |_| Bytes::from_static(b"event: error\ndata: {\"type\":\"error\"}\n\n"),
                Bytes::from,
            );
            vec![frame]
        },
    )
}
