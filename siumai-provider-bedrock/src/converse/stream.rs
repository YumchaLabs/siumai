use std::collections::{BTreeMap, BTreeSet, VecDeque};

use base64::{Engine, engine::general_purpose::STANDARD};
use bytes::Bytes;
use futures::{StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};
use siumai_core::{
    Cancellation, Citation, ContentPart, DEFAULT_OPAQUE_ITEM_LIMIT, DEFAULT_TOOL_INPUT_BYTE_LIMIT,
    DecoderLifecycle, Error, ErrorKind, ExecutionOwner, LanguageStream, LanguageStreamDecoder,
    LanguageStreamEvent, LanguageTermination, ModelOperation, PartialLanguageOutput,
    PartialLanguageOutputPart, PublicDiagnosticText, ResponseDiagnostics, StreamTerminal, ToolCall,
    Usage, UsageUpdate, Warning, stream::established_stream,
};
use siumai_transport::TransportByteStream;

use crate::{
    eventstream::{Frame, FrameDecoder},
    http,
};

use super::{
    BedrockLanguageModel,
    response::{
        CitationWire, Reasoning, ResponseFields, TokenUsage, ToolIdentity, decode_redacted,
        decode_termination, finish_response, native_block_kind, one_member, opaque,
        validate_redacted_reasoning_data,
    },
};

const MAX_CONTENT_BLOCKS: usize = 4096;

pub(super) fn establish(
    model: BedrockLanguageModel,
    cancellation: Cancellation,
    request_id: Option<String>,
    body: TransportByteStream,
    warnings: Vec<Warning>,
) -> LanguageStream {
    let limits = model.transport.limits();
    let state = StreamState {
        frame_decoder: FrameDecoder::new(limits.max_frame_bytes),
        events_remaining: limits.max_events_per_stream,
        decoder: ConverseDecoder::new(model, request_id, warnings),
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
                    self.frame_decoder.finish().map_err(|source| {
                        if self.decoder.fields.is_none() {
                            Error::unexpected_eof().with_source(source)
                        } else {
                            source.into()
                        }
                    })?;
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
    warnings: Vec<Warning>,
    lifecycle: DecoderLifecycle,
    started: bool,
    active: BTreeMap<u32, Block>,
    completed: BTreeMap<u32, Vec<ContentPart>>,
    pending_calls: BTreeMap<u32, Result<ToolCall, Error>>,
    tools: BTreeSet<String>,
    stop: Option<(LanguageTermination, Option<Value>)>,
    fields: Option<ResponseFields>,
    usage: Usage,
}

impl ConverseDecoder {
    fn new(
        model: BedrockLanguageModel,
        request_id: Option<String>,
        warnings: Vec<Warning>,
    ) -> Self {
        Self {
            model,
            request_id,
            warnings,
            lifecycle: DecoderLifecycle::default(),
            started: false,
            active: BTreeMap::new(),
            completed: BTreeMap::new(),
            pending_calls: BTreeMap::new(),
            tools: BTreeSet::new(),
            stop: None,
            fields: None,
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
                let raw_code = headers
                    .exception_type
                    .or(headers.error_code)
                    .or(headers.event_type);
                let kind = raw_code
                    .and_then(http::aws_error_kind)
                    .unwrap_or(ErrorKind::Provider);
                let mut diagnostics = ResponseDiagnostics::default();
                let mut has_diagnostics = false;
                if let Some(code) = raw_code.and_then(http::sanitized_aws_error_code) {
                    diagnostics = diagnostics.with_provider_code(code);
                    has_diagnostics = true;
                }
                if let Some(request_id) = self
                    .request_id
                    .as_deref()
                    .and_then(|id| PublicDiagnosticText::new(id).ok())
                {
                    diagnostics = diagnostics.with_request_id(request_id);
                    has_diagnostics = true;
                }
                let mut error =
                    Error::new(kind, "Bedrock ConverseStream reported a service failure");
                if has_diagnostics {
                    error = error.with_diagnostics(diagnostics);
                }
                error = error.with_optional_partial(self.partial_output());
                return Err(error);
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

    fn partial_output(&self) -> Option<PartialLanguageOutput> {
        let mut parts = Vec::new();
        let mut remaining_total =
            siumai_core::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_TOTAL_BYTE_LIMIT.saturating_sub(4096);
        let max_items = siumai_core::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_COUNT_LIMIT;
        let max_item_text =
            siumai_core::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT.saturating_sub(2048);

        let mut push_part = |part: PartialLanguageOutputPart| {
            if parts.len() >= max_items || remaining_total == 0 {
                return;
            }
            let cap = max_item_text.min(remaining_total);
            let bounded = match part {
                PartialLanguageOutputPart::Text { text } => {
                    let truncated = truncate_utf8_prefix(&text, cap);
                    if truncated.is_empty() {
                        return;
                    }
                    remaining_total = remaining_total.saturating_sub(truncated.len());
                    PartialLanguageOutputPart::Text { text: truncated }
                }
                PartialLanguageOutputPart::Reasoning { text } => {
                    let truncated = truncate_utf8_prefix(&text, cap);
                    if truncated.is_empty() {
                        return;
                    }
                    remaining_total = remaining_total.saturating_sub(truncated.len());
                    PartialLanguageOutputPart::Reasoning { text: truncated }
                }
                PartialLanguageOutputPart::TruncatedToolCall {
                    call_id,
                    name,
                    raw_arguments,
                } => {
                    let overhead = name.len() + call_id.as_ref().map_or(0, String::len) + 64;
                    let arg_cap = cap.saturating_sub(overhead);
                    let truncated = truncate_utf8_prefix(&raw_arguments, arg_cap);
                    remaining_total =
                        remaining_total.saturating_sub(overhead.saturating_add(truncated.len()));
                    PartialLanguageOutputPart::TruncatedToolCall {
                        call_id,
                        name,
                        raw_arguments: truncated,
                    }
                }
                other => other,
            };
            parts.push(bounded);
        };

        let mut indices = BTreeSet::new();
        indices.extend(self.completed.keys().copied());
        indices.extend(self.active.keys().copied());
        for index in indices {
            if let Some(completed_parts) = self.completed.get(&index) {
                for part in completed_parts {
                    match part {
                        ContentPart::Text { text } if !text.is_empty() => {
                            push_part(PartialLanguageOutputPart::Text { text: text.clone() });
                        }
                        ContentPart::Reasoning { text } if !text.is_empty() => {
                            push_part(PartialLanguageOutputPart::Reasoning { text: text.clone() });
                        }
                        _ => {}
                    }
                }
            }
            if let Some(block) = self.active.get(&index) {
                match block {
                    Block::Text {
                        text: Some(text), ..
                    } if !text.is_empty() => {
                        push_part(PartialLanguageOutputPart::Text { text: text.clone() });
                    }
                    Block::Reasoning(reasoning) if !reasoning.text.is_empty() => {
                        push_part(PartialLanguageOutputPart::Reasoning {
                            text: reasoning.text.clone(),
                        });
                    }
                    Block::Tool { tool, input } => {
                        push_part(PartialLanguageOutputPart::TruncatedToolCall {
                            call_id: Some(tool.tool_use_id.clone()),
                            name: tool.name.clone(),
                            raw_arguments: input.clone(),
                        });
                    }
                    _ => {}
                }
            }
        }
        if parts.is_empty() && self.usage == Usage::default() {
            return None;
        }
        PartialLanguageOutput::new(parts, self.usage.clone())
            .or_else(|err| {
                if self.usage != Usage::default() {
                    PartialLanguageOutput::new(Vec::new(), self.usage.clone())
                } else {
                    Err(err)
                }
            })
            .ok()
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
            if self.stop.is_none() || self.fields.is_some() {
                return Err(Error::protocol_violation(
                    "invalid Bedrock metadata event order",
                ));
            }
            let metadata: MetadataEvent = http::decode_json(payload)?;
            self.fields = Some(metadata.fields);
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
                let stop: MessageStop = http::decode_json(payload)?;
                let termination = decode_termination(&stop.stop_reason)?;
                let mut events = Vec::new();
                let calls = std::mem::take(&mut self.pending_calls);
                if matches!(termination, LanguageTermination::Completed(_)) {
                    for (index, call) in calls {
                        let call = call?;
                        events.push(LanguageStreamEvent::ToolCall(call.clone()));
                        self.completed
                            .insert(index, vec![ContentPart::ToolCall(call)]);
                    }
                }
                if stop.stop_reason == "schema_enforcement_failed" {
                    for parts in self.completed.values_mut() {
                        parts.retain(|part| match part {
                            ContentPart::Reasoning { .. } => true,
                            ContentPart::ProviderOpaque(item) => {
                                item.kind() == super::response::REASONING_ITEM
                            }
                            _ => false,
                        });
                    }
                }
                self.stop = Some((termination, stop.additional_model_response_fields));
                Ok(events)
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
            if kind == "toolUse" {
                let tool = ToolIdentity::deserialize(value).map_err(|source| {
                    Error::protocol_violation("invalid Bedrock tool block start")
                        .with_source(source)
                })?;
                tool.validate(&mut self.tools)?;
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
                let kind = native_block_kind(kind).ok_or_else(mixed_block)?;
                Block::Native(NativeBlock::new(kind, Some(value.clone()))?)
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
            "text" | "citation" => {
                if matches!(block, Block::Pending) {
                    *block = Block::Text {
                        text: None,
                        citations: Vec::new(),
                    };
                }
                let Block::Text { text, citations } = block else {
                    return Err(mixed_block());
                };
                if kind == "citation" {
                    let citation = CitationWire::deserialize(delta)
                        .map_err(|source| {
                            Error::protocol_violation("invalid Bedrock citation delta")
                                .with_source(source)
                        })?
                        .project(index as usize, citations.len())?;
                    events.push(LanguageStreamEvent::Citation(citation.clone()));
                    citations.push(citation);
                } else {
                    let delta = delta
                        .as_str()
                        .ok_or_else(|| Error::protocol_violation("invalid Bedrock text delta"))?;
                    if delta.is_empty() {
                        return Ok(events);
                    }
                    let id = format!("text-{index}");
                    if text.is_none() {
                        events.push(LanguageStreamEvent::TextStart { id: id.clone() });
                    }
                    text.get_or_insert_with(String::new).push_str(delta);
                    events.push(LanguageStreamEvent::TextDelta {
                        id,
                        delta: delta.to_owned(),
                    });
                }
            }
            "reasoningContent" => {
                let id = format!("reasoning-{index}");
                if matches!(block, Block::Pending) {
                    *block = Block::Reasoning(ReasoningBlock::default());
                }
                let Block::Reasoning(state) = block else {
                    return Err(mixed_block());
                };
                let first = state.text.is_empty();
                if let Some(delta) = state.append(delta)? {
                    if first {
                        events.push(LanguageStreamEvent::ReasoningStart { id: id.clone() });
                    }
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
            kind => {
                let kind = native_block_kind(kind).ok_or_else(mixed_block)?;
                if matches!(block, Block::Pending) {
                    *block = Block::Native(NativeBlock::new(kind, None)?);
                }
                let Block::Native(native) = block else {
                    return Err(mixed_block());
                };
                if native.kind != kind {
                    return Err(mixed_block());
                }
                native.append(delta)?;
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
            Block::Text { text, citations } => {
                if text.is_some() {
                    events.push(LanguageStreamEvent::TextEnd {
                        id: format!("text-{index}"),
                    });
                }
                text.into_iter()
                    .map(ContentPart::text)
                    .chain(citations.into_iter().map(ContentPart::Citation))
                    .collect()
            }
            Block::Reasoning(reasoning) => {
                if !reasoning.text.is_empty() {
                    events.push(LanguageStreamEvent::ReasoningEnd {
                        id: format!("reasoning-{index}"),
                    });
                }
                let parts = reasoning.finish().into_parts(&self.model.descriptor)?;
                events.extend(parts.iter().filter_map(|part| match part {
                    ContentPart::ProviderOpaque(item) => {
                        Some(LanguageStreamEvent::ProviderOpaque(item.clone()))
                    }
                    _ => None,
                }));
                parts
            }
            Block::Tool { tool, input } => {
                let call = if input.is_empty() {
                    tool.call(Value::Object(Default::default()))
                } else {
                    http::decode_json(input.as_bytes()).and_then(|input| tool.call(input))
                };
                // The service may still mark this call or the whole output malformed.
                self.pending_calls.insert(index, call);
                Vec::new()
            }
            Block::Native(native) => {
                let item = opaque(
                    &self.model.descriptor,
                    native.kind,
                    json!({
                        "start": native.start, "deltas": native.deltas,
                    }),
                )?;
                events.push(LanguageStreamEvent::ProviderOpaque(item.clone()));
                vec![ContentPart::ProviderOpaque(item)]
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
        let limits = self.model.transport.limits();
        let (headers, payload) =
            frame.split(limits.max_header_count, limits.max_header_value_bytes)?;
        if payload.len() > limits.max_event_bytes {
            return Err(limit("Bedrock stream event exceeds its size limit"));
        }
        self.decode_event(headers, payload)
    }

    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        if self.lifecycle.begin_finish().map_err(Error::from)? {
            return Ok(Vec::new());
        }
        let (termination, fields_at_stop) = self
            .stop
            .take()
            .ok_or_else(|| Error::unexpected_eof().with_optional_partial(self.partial_output()))?;
        let mut fields = self
            .fields
            .take()
            .ok_or_else(|| Error::unexpected_eof().with_optional_partial(self.partial_output()))?;
        fields.additional_model_response_fields = fields_at_stop;
        let content = std::mem::take(&mut self.completed)
            .into_values()
            .flatten()
            .collect();
        let response = finish_response(
            &self.model.descriptor,
            self.request_id.take(),
            termination,
            content,
            std::mem::take(&mut self.usage),
            fields,
        )?
        .with_warnings(std::mem::take(&mut self.warnings));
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
struct MessageStop {
    stop_reason: String,
    additional_model_response_fields: Option<Value>,
}

#[derive(Deserialize)]
struct MetadataEvent {
    usage: Option<TokenUsage>,
    #[serde(flatten)]
    fields: ResponseFields,
}

enum Block {
    Pending,
    Text {
        text: Option<String>,
        citations: Vec<Citation>,
    },
    Reasoning(ReasoningBlock),
    Tool {
        tool: ToolIdentity,
        input: String,
    },
    Native(NativeBlock),
}

struct NativeBlock {
    kind: &'static str,
    start: Option<Value>,
    deltas: Vec<Value>,
    remaining: usize,
}

impl NativeBlock {
    fn new(kind: &'static str, start: Option<Value>) -> Result<Self, Error> {
        let mut block = Self {
            kind,
            start: None,
            deltas: Vec::new(),
            remaining: DEFAULT_OPAQUE_ITEM_LIMIT,
        };
        if let Some(start) = start {
            block.consume(&start)?;
            block.start = Some(start);
        }
        Ok(block)
    }

    fn append(&mut self, value: &Value) -> Result<(), Error> {
        self.consume(value)?;
        self.deltas.push(value.clone());
        Ok(())
    }

    fn consume(&mut self, value: &Value) -> Result<(), Error> {
        let size = http::json_len(value, self.remaining).map_err(|source| {
            limit("Bedrock native content block exceeds its size limit").with_source(source)
        })?;
        self.remaining -= size;
        Ok(())
    }
}

#[derive(Default)]
struct ReasoningBlock {
    text: String,
    signature: String,
    redacted: Vec<u8>,
    redacted_reasoning: String,
}

impl ReasoningBlock {
    fn append(&mut self, delta: &Value) -> Result<Option<String>, Error> {
        let (kind, delta) = one_member(delta)?;
        match kind {
            "text" | "signature"
                if self.redacted.is_empty() && self.redacted_reasoning.is_empty() =>
            {
                let delta = delta
                    .as_str()
                    .ok_or_else(|| Error::protocol_violation("invalid Bedrock reasoning delta"))?;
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
                    Ok((!delta.is_empty()).then(|| delta.to_owned()))
                } else {
                    self.signature.push_str(delta);
                    Ok(None)
                }
            }
            "redactedContent"
                if self.text.is_empty()
                    && self.signature.is_empty()
                    && self.redacted_reasoning.is_empty() =>
            {
                let delta = delta
                    .as_str()
                    .ok_or_else(|| Error::protocol_violation("invalid Bedrock reasoning delta"))?;
                let chunk = decode_redacted(delta)?;
                if self.redacted.len().saturating_add(chunk.len()) > DEFAULT_OPAQUE_ITEM_LIMIT {
                    return Err(limit(
                        "Bedrock redacted reasoning block exceeds its size limit",
                    ));
                }
                self.redacted.extend(chunk);
                Ok(None)
            }
            "redactedReasoning"
                if self.text.is_empty()
                    && self.signature.is_empty()
                    && self.redacted.is_empty() =>
            {
                let chunk = delta
                    .as_str()
                    .or_else(|| delta.get("data").and_then(Value::as_str))
                    .ok_or_else(|| {
                        Error::protocol_violation("invalid Bedrock redactedReasoning delta")
                    })?;
                validate_redacted_reasoning_data(chunk)?;
                if self.redacted_reasoning.len().saturating_add(chunk.len())
                    > DEFAULT_OPAQUE_ITEM_LIMIT
                {
                    return Err(limit(
                        "Bedrock redacted reasoning block exceeds its size limit",
                    ));
                }
                self.redacted_reasoning.push_str(chunk);
                Ok(None)
            }
            _ => Err(mixed_block()),
        }
    }

    fn finish(self) -> Reasoning {
        if !self.redacted_reasoning.is_empty() {
            Reasoning::RedactedBlock {
                data: self.redacted_reasoning,
            }
        } else if self.redacted.is_empty() {
            Reasoning::Text {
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

fn truncate_utf8_prefix(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_owned()
}
