use serde_json::Value;
use siumai_core::{Error, ErrorKind, LanguageStreamEvent, StreamTerminal};

use super::super::response::protocol_error;
use super::super::video::ResponsesVideoItem;
use super::super::wire::{
    AnnotationWire, OutputItem, ResponseErrorWire, ResponseWire, StreamEventWire,
};
use super::ResponsesReplayStatus;

/// Typed classification for one native Responses streaming event.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResponsesStreamEventKind {
    ResponseCreated,
    ResponseQueued,
    ResponseInProgress,
    OutputItemAdded,
    OutputItemDone,
    OutputTextDelta,
    OutputTextDone,
    RefusalDelta,
    RefusalDone,
    OutputTextAnnotationAdded,
    ReasoningSummaryTextDelta,
    ReasoningSummaryTextDone,
    ReasoningTextDelta,
    ReasoningTextDone,
    FunctionCallArgumentsDelta,
    FunctionCallArgumentsDone,
    CustomToolCallInputDelta,
    CustomToolCallInputDone,
    ResponseCompleted,
    ResponseIncomplete,
    ResponseCancelled,
    ResponseFailed,
    Error,
    Unknown(String),
}

impl ResponsesStreamEventKind {
    fn from_wire(kind: &str) -> Self {
        match kind {
            "response.created" => Self::ResponseCreated,
            "response.queued" => Self::ResponseQueued,
            "response.in_progress" => Self::ResponseInProgress,
            "response.output_item.added" => Self::OutputItemAdded,
            "response.output_item.done" => Self::OutputItemDone,
            "response.output_text.delta" => Self::OutputTextDelta,
            "response.output_text.done" => Self::OutputTextDone,
            "response.refusal.delta" => Self::RefusalDelta,
            "response.refusal.done" => Self::RefusalDone,
            "response.output_text.annotation.added" => Self::OutputTextAnnotationAdded,
            "response.reasoning_summary_text.delta" => Self::ReasoningSummaryTextDelta,
            "response.reasoning_summary_text.done" => Self::ReasoningSummaryTextDone,
            "response.reasoning_text.delta" => Self::ReasoningTextDelta,
            "response.reasoning_text.done" => Self::ReasoningTextDone,
            "response.function_call_arguments.delta" => Self::FunctionCallArgumentsDelta,
            "response.function_call_arguments.done" => Self::FunctionCallArgumentsDone,
            "response.custom_tool_call_input.delta" => Self::CustomToolCallInputDelta,
            "response.custom_tool_call_input.done" => Self::CustomToolCallInputDone,
            "response.completed" => Self::ResponseCompleted,
            "response.incomplete" => Self::ResponseIncomplete,
            "response.cancelled" => Self::ResponseCancelled,
            "response.failed" => Self::ResponseFailed,
            "error" => Self::Error,
            other => Self::Unknown(other.to_string()),
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::ResponseCompleted
                | Self::ResponseIncomplete
                | Self::ResponseCancelled
                | Self::ResponseFailed
                | Self::Error
        )
    }
}

impl std::fmt::Debug for ResponsesStreamEventKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown(kind) => formatter
                .debug_struct("Unknown")
                .field("kind_bytes", &kind.len())
                .finish(),
            known => formatter.write_str(known.debug_name()),
        }
    }
}

impl ResponsesStreamEventKind {
    fn debug_name(&self) -> &'static str {
        match self {
            Self::ResponseCreated => "ResponseCreated",
            Self::ResponseQueued => "ResponseQueued",
            Self::ResponseInProgress => "ResponseInProgress",
            Self::OutputItemAdded => "OutputItemAdded",
            Self::OutputItemDone => "OutputItemDone",
            Self::OutputTextDelta => "OutputTextDelta",
            Self::OutputTextDone => "OutputTextDone",
            Self::RefusalDelta => "RefusalDelta",
            Self::RefusalDone => "RefusalDone",
            Self::OutputTextAnnotationAdded => "OutputTextAnnotationAdded",
            Self::ReasoningSummaryTextDelta => "ReasoningSummaryTextDelta",
            Self::ReasoningSummaryTextDone => "ReasoningSummaryTextDone",
            Self::ReasoningTextDelta => "ReasoningTextDelta",
            Self::ReasoningTextDone => "ReasoningTextDone",
            Self::FunctionCallArgumentsDelta => "FunctionCallArgumentsDelta",
            Self::FunctionCallArgumentsDone => "FunctionCallArgumentsDone",
            Self::CustomToolCallInputDelta => "CustomToolCallInputDelta",
            Self::CustomToolCallInputDone => "CustomToolCallInputDone",
            Self::ResponseCompleted => "ResponseCompleted",
            Self::ResponseIncomplete => "ResponseIncomplete",
            Self::ResponseCancelled => "ResponseCancelled",
            Self::ResponseFailed => "ResponseFailed",
            Self::Error => "Error",
            Self::Unknown(_) => "Unknown",
        }
    }
}

/// One lossless native Responses event with a typed event kind.
#[derive(Clone, PartialEq)]
pub struct ResponsesStreamEvent {
    kind: ResponsesStreamEventKind,
    wire: StreamEventWire,
    payload: ResponsesStreamEventPayload,
}

#[derive(Clone, PartialEq)]
enum ResponsesStreamEventPayload {
    None,
    Response(Box<ResponseWire>),
    Item(Box<OutputItem>),
    Error(ResponseErrorWire),
    Annotation(AnnotationWire),
}

impl std::fmt::Debug for ResponsesStreamEvent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResponsesStreamEvent")
            .field("kind", &self.kind)
            .field("sequence_number", &self.wire.sequence_number)
            .field("field_count", &self.wire.fields.len())
            .finish()
    }
}

impl ResponsesStreamEvent {
    pub(super) fn decode(wire: StreamEventWire) -> Result<Self, Error> {
        let kind = ResponsesStreamEventKind::from_wire(&wire.kind);
        let payload = match &kind {
            ResponsesStreamEventKind::ResponseCreated
            | ResponsesStreamEventKind::ResponseQueued
            | ResponsesStreamEventKind::ResponseInProgress => wire
                .response()
                .map_err(|source| {
                    Error::new(
                        ErrorKind::Protocol,
                        "OpenAI Responses stream event contained a malformed response resource",
                    )
                    .with_source(source)
                })?
                .map(Box::new)
                .map(ResponsesStreamEventPayload::Response)
                .unwrap_or(ResponsesStreamEventPayload::None),
            ResponsesStreamEventKind::ResponseCompleted
            | ResponsesStreamEventKind::ResponseIncomplete
            | ResponsesStreamEventKind::ResponseCancelled
            | ResponsesStreamEventKind::ResponseFailed => ResponsesStreamEventPayload::None,
            ResponsesStreamEventKind::OutputItemAdded
            | ResponsesStreamEventKind::OutputItemDone => wire
                .item()
                .map_err(|source| {
                    Error::new(
                        ErrorKind::Protocol,
                        "OpenAI Responses stream event contained a malformed output item",
                    )
                    .with_source(source)
                })?
                .map(Box::new)
                .map(ResponsesStreamEventPayload::Item)
                .unwrap_or(ResponsesStreamEventPayload::None),
            ResponsesStreamEventKind::OutputTextAnnotationAdded => wire
                .field("annotation")
                .cloned()
                .map(serde_json::from_value::<AnnotationWire>)
                .transpose()
                .map_err(|source| {
                    Error::new(
                        ErrorKind::Protocol,
                        "OpenAI citation event contained a malformed annotation",
                    )
                    .with_source(source)
                })?
                .map(ResponsesStreamEventPayload::Annotation)
                .unwrap_or(ResponsesStreamEventPayload::None),
            ResponsesStreamEventKind::Error => {
                let envelope = wire.to_value().map_err(|source| {
                    Error::new(
                        ErrorKind::Protocol,
                        "failed to preserve an OpenAI Responses stream event",
                    )
                    .with_source(source)
                })?;
                let error = wire.field("error").cloned().unwrap_or(envelope);
                ResponsesStreamEventPayload::Error(serde_json::from_value(error).map_err(
                    |source| {
                        Error::new(
                            ErrorKind::Protocol,
                            "OpenAI Responses error event was malformed",
                        )
                        .with_source(source)
                    },
                )?)
            }
            _ => ResponsesStreamEventPayload::None,
        };
        Ok(Self {
            kind,
            wire,
            payload,
        })
    }

    pub fn kind(&self) -> &ResponsesStreamEventKind {
        &self.kind
    }

    pub fn kind_str(&self) -> &str {
        &self.wire.kind
    }

    pub fn sequence_number(&self) -> Option<u64> {
        self.wire.sequence_number
    }

    /// Return a fully decoded non-terminal response resource.
    pub fn response_resource(&self) -> Option<&ResponseWire> {
        match &self.payload {
            ResponsesStreamEventPayload::Response(response) => Some(response.as_ref()),
            _ => None,
        }
    }

    /// Return the exact response JSON carried by this provider event.
    pub fn raw_response(&self) -> Option<&Value> {
        self.wire.field("response")
    }

    pub fn item(&self) -> Option<&OutputItem> {
        match &self.payload {
            ResponsesStreamEventPayload::Item(item) => Some(item.as_ref()),
            _ => None,
        }
    }

    pub(super) fn set_reconciled_item(&mut self, item: OutputItem) {
        self.payload = ResponsesStreamEventPayload::Item(Box::new(item));
    }

    /// Return a complete video item only from an output-item completion event.
    pub fn video_item(&self) -> Option<&ResponsesVideoItem> {
        if self.kind == ResponsesStreamEventKind::OutputItemDone {
            self.item().and_then(OutputItem::video_item)
        } else {
            None
        }
    }

    pub fn error(&self) -> Option<&ResponseErrorWire> {
        match &self.payload {
            ResponsesStreamEventPayload::Error(error) => Some(error),
            _ => None,
        }
    }

    pub fn annotation(&self) -> Option<&AnnotationWire> {
        match &self.payload {
            ResponsesStreamEventPayload::Annotation(annotation) => Some(annotation),
            _ => None,
        }
    }

    pub fn field(&self, name: &str) -> Option<&Value> {
        self.wire.field(name)
    }

    pub fn item_id(&self) -> Option<&str> {
        self.field("item_id").and_then(Value::as_str)
    }

    pub fn output_index(&self) -> Option<u64> {
        self.field("output_index").and_then(Value::as_u64)
    }

    pub fn content_index(&self) -> Option<u64> {
        self.field("content_index").and_then(Value::as_u64)
    }

    pub fn delta(&self) -> Option<&str> {
        self.field("delta").and_then(Value::as_str)
    }

    /// Explicit access to the complete provider wire event.
    pub fn wire(&self) -> &StreamEventWire {
        &self.wire
    }

    pub fn into_wire(self) -> StreamEventWire {
        self.wire
    }
}

/// A single decoded provider event and every portable event projected from it.
pub struct DecodedResponsesStreamFrame {
    pub(super) native: ResponsesStreamEvent,
    pub(super) portable_events: Vec<LanguageStreamEvent>,
    pub(super) replay_status: ResponsesReplayStatus,
}

impl std::fmt::Debug for DecodedResponsesStreamFrame {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DecodedResponsesStreamFrame")
            .field("native", &self.native)
            .field("portable_event_count", &self.portable_events.len())
            .field("replay_status", &self.replay_status)
            .finish()
    }
}

impl DecodedResponsesStreamFrame {
    pub fn native(&self) -> &ResponsesStreamEvent {
        &self.native
    }

    pub fn portable_events(&self) -> &[LanguageStreamEvent] {
        &self.portable_events
    }

    pub fn replay_status(&self) -> ResponsesReplayStatus {
        self.replay_status
    }

    pub fn terminal(&self) -> Option<&StreamTerminal> {
        self.portable_events
            .iter()
            .find_map(LanguageStreamEvent::terminal)
    }

    pub fn is_terminal(&self) -> bool {
        self.terminal().is_some()
    }

    pub fn into_portable_events(self) -> Vec<LanguageStreamEvent> {
        self.portable_events
    }

    pub fn into_parts(
        self,
    ) -> (
        ResponsesStreamEvent,
        Vec<LanguageStreamEvent>,
        ResponsesReplayStatus,
    ) {
        (self.native, self.portable_events, self.replay_status)
    }
}

pub(super) fn required_delta(event: &StreamEventWire) -> Result<&str, Error> {
    event
        .field("delta")
        .and_then(Value::as_str)
        .ok_or_else(|| protocol_error("OpenAI Responses stream event omitted a string delta"))
}

pub(super) fn required_str<'a>(event: &'a StreamEventWire, field: &str) -> Result<&'a str, Error> {
    event
        .field(field)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| protocol_error("OpenAI Responses stream event omitted a string field"))
}

pub(super) fn required_u64(event: &StreamEventWire, field: &str) -> Result<u64, Error> {
    event
        .field(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| protocol_error("OpenAI Responses stream event omitted an integer field"))
}

pub(super) fn optional_u64(event: &StreamEventWire, field: &str) -> Option<u64> {
    event.field(field).and_then(Value::as_u64)
}

pub(super) fn encode_event_value(event: &StreamEventWire) -> Result<Value, Error> {
    event.to_value().map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "failed to preserve an OpenAI Responses stream event",
        )
        .with_source(source)
    })
}
