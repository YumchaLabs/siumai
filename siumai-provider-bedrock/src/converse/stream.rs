use std::collections::{BTreeMap, BTreeSet, VecDeque};

use base64::{Engine, engine::general_purpose::STANDARD};
use bytes::Bytes;
use futures::{StreamExt, stream};
use serde::Deserialize;
use serde_json::Value;
use siumai_core::{
    Cancellation, ContentPart, DEFAULT_OPAQUE_ITEM_LIMIT, DEFAULT_TOOL_INPUT_BYTE_LIMIT,
    DecoderLifecycle, Error, ErrorKind, ExecutionOwner, LanguageStream, LanguageStreamDecoder,
    LanguageStreamEvent, ModelOperation, StreamTerminal, Usage, UsageUpdate,
    stream::established_stream,
};
use siumai_transport::TransportByteStream;

use crate::{
    eventstream::{Frame, FrameDecoder},
    http,
};

use super::{
    BedrockLanguageModel,
    request::valid_tool_name,
    response::{
        Reasoning, TokenUsage, decode_redacted, finish_response, one_member, tool_call,
        valid_tool_id,
    },
};

const MAX_CONTENT_BLOCKS: usize = 4096;

pub(super) fn establish(
    model: BedrockLanguageModel,
    cancellation: Cancellation,
    request_id: Option<String>,
    body: TransportByteStream,
) -> LanguageStream {
    let limits = model.transport.limits();
    let max_event_bytes = limits.max_event_bytes;
    let state = StreamState {
        frame_decoder: FrameDecoder::new(limits.max_frame_bytes),
        events_remaining: limits.max_events_per_stream,
        decoder: ConverseDecoder::new(model, request_id, max_event_bytes),
        ready: VecDeque::new(),
        chunk: Bytes::new(),
        body,
        finished: false,
    };
    established_stream(cancellation, move |_| {
        stream::unfold(state, |mut state| async {
            if state.finished && state.ready.is_empty() {
                return None;
            }
            let outcome = state.next().await.map_err(|error| {
                http::with_context(error, &state.decoder.model, ModelOperation::Stream)
            });
            match outcome {
                Ok(Some(event)) => Some((Ok(event), state)),
                Ok(None) => None,
                Err(error) => {
                    state.finished = true;
                    Some((Err(error), state))
                }
            }
        })
    })
}

struct StreamState {
    frame_decoder: FrameDecoder,
    events_remaining: usize,
    decoder: ConverseDecoder,
    ready: VecDeque<LanguageStreamEvent>,
    chunk: Bytes,
    body: TransportByteStream,
    finished: bool,
}

impl StreamState {
    async fn next(&mut self) -> Result<Option<LanguageStreamEvent>, Error> {
        loop {
            if let Some(event) = self.ready.pop_front() {
                return Ok(Some(event));
            }
            if self.finished {
                return Ok(None);
            }
            if !self.chunk.is_empty()
                && let Some(frame) = self.frame_decoder.next(&mut self.chunk)?
            {
                self.events_remaining = self
                    .events_remaining
                    .checked_sub(1)
                    .ok_or_else(|| limit("Bedrock stream exceeds its configured event count"))?;
                self.ready.extend(self.decoder.decode(&frame)?);
                continue;
            }
            match self.body.next().await {
                Some(chunk) => self.chunk = chunk?,
                None => {
                    self.frame_decoder.finish()?;
                    self.ready.extend(self.decoder.finish()?);
                    self.finished = true;
                }
            }
        }
    }
}

struct ConverseDecoder {
    model: BedrockLanguageModel,
    request_id: Option<String>,
    lifecycle: DecoderLifecycle,
    max_event_bytes: usize,
    started: bool,
    active: BTreeMap<u32, Block>,
    completed: BTreeMap<u32, Vec<ContentPart>>,
    tools: BTreeSet<String>,
    stop: Option<MessageStop>,
    received_metadata: bool,
    usage: Usage,
}

impl ConverseDecoder {
    fn new(
        model: BedrockLanguageModel,
        request_id: Option<String>,
        max_event_bytes: usize,
    ) -> Self {
        Self {
            model,
            request_id,
            lifecycle: DecoderLifecycle::default(),
            max_event_bytes,
            started: false,
            active: BTreeMap::new(),
            completed: BTreeMap::new(),
            tools: BTreeSet::new(),
            stop: None,
            received_metadata: false,
            usage: Usage::default(),
        }
    }

    fn decode_event(
        &mut self,
        headers: crate::eventstream::EventHeaders<'_>,
        payload: &[u8],
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        self.lifecycle
            .ensure_decode_allowed()
            .map_err(Error::from)?;
        let events = match headers.message_type {
            Some("event") => {
                if headers.content_type.is_some_and(|content_type| {
                    content_type
                        .split(';')
                        .next()
                        .is_some_and(|mime| !mime.trim().eq_ignore_ascii_case("application/json"))
                }) {
                    return Err(Error::protocol_violation(
                        "Bedrock stream event has an unexpected content type",
                    ));
                }
                let kind = headers.event_type.ok_or_else(|| {
                    Error::protocol_violation("Bedrock stream event has no event type")
                })?;
                self.apply_event(kind, payload)?
            }
            Some("exception" | "error") => {
                let kind = headers
                    .exception_type
                    .or(headers.error_code)
                    .or(headers.event_type)
                    .and_then(http::aws_error_kind)
                    .unwrap_or(ErrorKind::Provider);
                return Err(Error::new(
                    kind,
                    "Bedrock ConverseStream reported a service failure",
                ));
            }
            _ => {
                return Err(Error::protocol_violation(
                    "invalid Bedrock stream message type",
                ));
            }
        };
        self.lifecycle.record(&events).map_err(Error::from)?;
        Ok(events)
    }

    fn apply_event(
        &mut self,
        event: &str,
        payload: &[u8],
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        if event == "messageStart" {
            let start: MessageStart = http::decode_json(payload)?;
            if self.started || start.role != "assistant" {
                return Err(Error::protocol_violation("invalid Bedrock messageStart"));
            }
            self.started = true;
            return Ok(vec![LanguageStreamEvent::Started {
                id: self.request_id.clone(),
                model: Some(self.model.descriptor.model().clone()),
            }]);
        }
        if event == "metadata" {
            if !self.started || self.received_metadata {
                return Err(Error::protocol_violation(
                    "invalid Bedrock metadata event order",
                ));
            }
            self.received_metadata = true;
            let metadata: MetadataEvent = http::decode_json(payload)?;
            return Ok(metadata.usage.map_or_else(Vec::new, |usage| {
                self.usage = usage.into_usage();
                vec![LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                    self.usage.clone(),
                ))]
            }));
        }
        if !matches!(
            event,
            "contentBlockStart" | "contentBlockDelta" | "contentBlockStop" | "messageStop"
        ) {
            // An extension event cannot drive the known message state machine.
            return Ok(Vec::new());
        }
        if !self.started || self.stop.is_some() {
            return Err(Error::protocol_violation(
                "Bedrock stream event is outside the open message",
            ));
        }
        match event {
            "contentBlockStart" => self.start(http::decode_json(payload)?),
            "contentBlockDelta" => self.delta(http::decode_json(payload)?),
            "contentBlockStop" => self.stop_block(http::decode_json(payload)?),
            "messageStop" => {
                if !self.active.is_empty() {
                    return Err(Error::protocol_violation(
                        "Bedrock stopped the message with open content blocks",
                    ));
                }
                self.stop = Some(http::decode_json(payload)?);
                Ok(Vec::new())
            }
            _ => Ok(Vec::new()),
        }
    }

    fn check_index(&self, index: u32) -> Result<(), Error> {
        if (index as usize) >= MAX_CONTENT_BLOCKS {
            return Err(limit("Bedrock content block index exceeds its limit"));
        }
        if self.completed.contains_key(&index) {
            return Err(Error::protocol_violation(
                "Bedrock returned content for a closed block",
            ));
        }
        Ok(())
    }

    fn start(&mut self, event: BlockStart) -> Result<Vec<LanguageStreamEvent>, Error> {
        let index = event.content_block_index;
        self.check_index(index)?;
        if self.active.contains_key(&index) {
            return Err(Error::protocol_violation(
                "Bedrock started the same content block twice",
            ));
        }
        let mut events = Vec::new();
        let block = if let Some(start) = event
            .start
            .filter(|start| start.as_object().is_none_or(|object| !object.is_empty()))
        {
            let (kind, value) = one_member(&start)?;
            if kind != "toolUse" {
                return Err(Error::protocol_violation(
                    "unsupported Bedrock content block start",
                ));
            }
            let tool: ToolStart = serde_json::from_value(value.clone()).map_err(|source| {
                Error::protocol_violation("invalid Bedrock tool block start").with_source(source)
            })?;
            if !valid_tool_id(&tool.tool_use_id)
                || !valid_tool_name(&tool.name)
                || !self.tools.insert(tool.tool_use_id.clone())
            {
                return Err(Error::protocol_violation(
                    "Bedrock started a tool block with an invalid or duplicate ID or name",
                ));
            }
            events.push(LanguageStreamEvent::ToolInputStart {
                id: tool.tool_use_id.clone(),
                name: tool.name.clone(),
                owner: ExecutionOwner::Local,
            });
            Block::Tool {
                tool,
                input: String::new(),
            }
        } else {
            Block::Pending
        };
        self.active.insert(index, block);
        Ok(events)
    }

    fn delta(&mut self, event: BlockDelta) -> Result<Vec<LanguageStreamEvent>, Error> {
        let index = event.content_block_index;
        self.check_index(index)?;
        let (kind, delta) = one_member(&event.delta)?;
        let block = self.active.entry(index).or_insert(Block::Pending);
        let mut events = Vec::new();
        match kind {
            "text" => {
                let id = format!("text-{index}");
                if matches!(block, Block::Pending) {
                    *block = Block::Text(String::new());
                    events.push(LanguageStreamEvent::TextStart { id: id.clone() });
                }
                let Block::Text(text) = block else {
                    return Err(mixed_block());
                };
                let delta = delta
                    .as_str()
                    .ok_or_else(|| Error::protocol_violation("invalid Bedrock text delta"))?;
                text.push_str(delta);
                events.push(LanguageStreamEvent::TextDelta {
                    id,
                    delta: delta.to_owned(),
                });
            }
            "reasoningContent" => {
                let id = format!("reasoning-{index}");
                if matches!(block, Block::Pending) {
                    *block = Block::Reasoning(ReasoningBlock::default());
                    events.push(LanguageStreamEvent::ReasoningStart { id: id.clone() });
                }
                let Block::Reasoning(state) = block else {
                    return Err(mixed_block());
                };
                if let Some(delta) = state.append(delta)? {
                    events.push(LanguageStreamEvent::ReasoningDelta { id, delta });
                }
            }
            "toolUse" => {
                let Block::Tool { tool, input } = block else {
                    return Err(mixed_block());
                };
                let delta = delta
                    .get("input")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::protocol_violation("invalid Bedrock tool input delta"))?;
                if input.len().saturating_add(delta.len()) > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
                    return Err(limit("Bedrock tool input exceeds its size limit"));
                }
                input.push_str(delta);
                events.push(LanguageStreamEvent::ToolInputDelta {
                    id: tool.tool_use_id.clone(),
                    delta: delta.to_owned(),
                });
            }
            _ => {
                return Err(Error::protocol_violation(
                    "unsupported Bedrock content block delta",
                ));
            }
        }
        Ok(events)
    }

    fn stop_block(&mut self, event: BlockStop) -> Result<Vec<LanguageStreamEvent>, Error> {
        let index = event.content_block_index;
        self.check_index(index)?;
        let block = self.active.remove(&index).ok_or_else(|| {
            Error::protocol_violation("Bedrock stopped an unopened content block")
        })?;
        let mut events = Vec::new();
        let parts = match block {
            Block::Pending => Vec::new(),
            Block::Text(text) => {
                events.push(LanguageStreamEvent::TextEnd {
                    id: format!("text-{index}"),
                });
                vec![ContentPart::text(text)]
            }
            Block::Reasoning(reasoning) => {
                let parts = reasoning.finish().into_parts(&self.model.descriptor)?;
                events.push(LanguageStreamEvent::ReasoningEnd {
                    id: format!("reasoning-{index}"),
                });
                events.extend(parts.iter().filter_map(|part| match part {
                    ContentPart::ProviderOpaque(item) => {
                        Some(LanguageStreamEvent::ProviderOpaque(item.clone()))
                    }
                    _ => None,
                }));
                parts
            }
            Block::Tool { tool, input } => {
                let input = if input.is_empty() {
                    Value::Object(Default::default())
                } else {
                    http::decode_json(input.as_bytes())?
                };
                let call = tool_call(tool.tool_use_id, tool.name, input)?;
                events.push(LanguageStreamEvent::ToolCall(call.clone()));
                vec![ContentPart::ToolCall(call)]
            }
        };
        self.completed.insert(index, parts);
        Ok(events)
    }
}

// The framing layer verifies message and prelude CRCs before this decoder sees a frame.
impl LanguageStreamDecoder for ConverseDecoder {
    type ProtocolFrame = Frame;

    fn decode(&mut self, frame: &Self::ProtocolFrame) -> Result<Vec<LanguageStreamEvent>, Error> {
        let (headers, payload) = frame.split()?;
        if payload.len() > self.max_event_bytes {
            return Err(limit("Bedrock stream event exceeds its size limit"));
        }
        self.decode_event(headers, payload)
    }

    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        if self.lifecycle.begin_finish().map_err(Error::from)? {
            return Ok(Vec::new());
        }
        let stop = self.stop.take().ok_or_else(Error::unexpected_eof)?;
        let content = std::mem::take(&mut self.completed)
            .into_values()
            .flatten()
            .collect();
        let response = finish_response(
            &self.model.descriptor,
            self.request_id.take(),
            &stop.stop_reason,
            content,
            std::mem::take(&mut self.usage),
            stop.additional_model_response_fields,
        )?;
        let events = vec![LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        })];
        self.lifecycle.record(&events).map_err(Error::from)?;
        Ok(events)
    }

    fn terminal_seen(&self) -> bool {
        self.lifecycle.terminal_seen()
    }
}

#[derive(Deserialize)]
struct MessageStart {
    role: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BlockStart {
    content_block_index: u32,
    start: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BlockDelta {
    content_block_index: u32,
    delta: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BlockStop {
    content_block_index: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolStart {
    tool_use_id: String,
    name: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MessageStop {
    stop_reason: String,
    additional_model_response_fields: Option<Value>,
}

#[derive(Deserialize)]
struct MetadataEvent {
    usage: Option<TokenUsage>,
}

enum Block {
    Pending,
    Text(String),
    Reasoning(ReasoningBlock),
    Tool { tool: ToolStart, input: String },
}

#[derive(Default)]
struct ReasoningBlock {
    text: String,
    signature: String,
    redacted: Vec<u8>,
}

impl ReasoningBlock {
    fn append(&mut self, delta: &Value) -> Result<Option<String>, Error> {
        let (kind, delta) = one_member(delta)?;
        let delta = delta
            .as_str()
            .ok_or_else(|| Error::protocol_violation("invalid Bedrock reasoning delta"))?;
        match kind {
            "text" | "signature" if self.redacted.is_empty() => {
                if self
                    .text
                    .len()
                    .saturating_add(self.signature.len())
                    .saturating_add(delta.len())
                    > DEFAULT_OPAQUE_ITEM_LIMIT
                {
                    return Err(limit("Bedrock reasoning block exceeds its size limit"));
                }
                if kind == "text" {
                    self.text.push_str(delta);
                    Ok(Some(delta.to_owned()))
                } else {
                    self.signature.push_str(delta);
                    Ok(None)
                }
            }
            "redactedContent" if self.text.is_empty() && self.signature.is_empty() => {
                let chunk = decode_redacted(delta)?;
                if self.redacted.len().saturating_add(chunk.len()) > DEFAULT_OPAQUE_ITEM_LIMIT {
                    return Err(limit(
                        "Bedrock redacted reasoning block exceeds its size limit",
                    ));
                }
                self.redacted.extend(chunk);
                Ok(None)
            }
            _ => Err(mixed_block()),
        }
    }

    fn finish(self) -> Reasoning {
        if self.redacted.is_empty() {
            Reasoning::ReasoningText {
                text: self.text,
                signature: (!self.signature.is_empty()).then_some(self.signature),
            }
        } else {
            Reasoning::RedactedContent(STANDARD.encode(self.redacted))
        }
    }
}

fn mixed_block() -> Error {
    Error::protocol_violation("Bedrock stream mixed incompatible content block events")
}

fn limit(message: &'static str) -> Error {
    Error::new(ErrorKind::ResponseLimit, message)
}
