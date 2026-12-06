//! Outbound Anthropic Messages response and SSE encoding.
//!
//! Named SSE events and stop details follow the Claude Messages API reference:
//! <https://platform.claude.com/docs/en/build-with-claude/streaming>
//! and <https://platform.claude.com/docs/en/api/messages/create> (checked 2026-12-06).
//! Canonical-only projections omit unknown usage and cannot supply native
//! replay signatures without an authenticated replay scope.

use std::collections::BTreeSet;
use std::fmt;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use serde_json::{Value, json};
use siumai_core::{
    ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind, ExecutionOwner,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse, LanguageStreamEvent,
    LanguageTermination, ModelId, StreamTerminal, ToolCall, Usage, UsageUpdate, UsageUpdateKind,
};

const MAX_ID_BYTES: usize = 512;
const MAX_BLOCKS: usize = 256;
const MAX_CONTENT_BYTES: usize = 8 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = 1024 * 1024;
const MAX_REFUSAL_BYTES: usize = 64 * 1024;
static NEXT_MESSAGE_ID: AtomicU64 = AtomicU64::new(0);

/// Project a canonical response onto Anthropic's Messages JSON shape.
///
/// The caller selects the public model ID. Unknown usage counts are omitted.
/// Reasoning is display content without a native replay signature. Provider
/// opaque blocks require a scoped native projection and are rejected here.
pub fn encode_messages_response(
    response: &LanguageResponse,
    model: &ModelId,
) -> Result<Value, Error> {
    let projection = ResponseContent::new(response)?;
    let id = response_id(response.id())?;
    let mut message = message(&id, model, UsageProjection::from(response.usage()));
    message["content"] = Value::Array(
        projection
            .blocks
            .iter()
            .map(|block| block.value())
            .collect(),
    );
    message["stop_reason"] = json!(projection.stop_reason);
    if let Some(Some(reason)) = projection.refusal {
        message["stop_details"] = refusal_details(reason);
    }
    Ok(message)
}

/// Stateful downstream encoder for one Anthropic Messages SSE stream.
///
/// Supply a `Started` event before incremental events. If its model ID is
/// absent, content is buffered until the completed response supplies it.
/// A terminal-only response can supply its own model ID. Each returned buffer
/// contains one complete named SSE frame. Overlapping canonical parts are
/// buffered in start order until the earlier wire block can close. A failed
/// or cancelled stream emits one `error` frame with a public message and ends
/// immediately.
#[derive(Default)]
pub struct MessagesSseEncoder {
    identity: Option<(Option<String>, Option<ModelId>)>,
    blocks: Vec<SentBlock>,
    next_block: usize,
    open: bool,
    content_bytes: usize,
    usage: UsageProjection,
    refusal: Option<Option<String>>,
    terminal_seen: bool,
}

impl fmt::Debug for MessagesSseEncoder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MessagesSseEncoder")
            .field("started", &self.identity.is_some())
            .field("block_count", &self.blocks.len())
            .field("terminal_seen", &self.terminal_seen)
            .finish_non_exhaustive()
    }
}

impl MessagesSseEncoder {
    /// Create an encoder for one message.
    pub fn new() -> Self {
        Self::default()
    }

    /// Encode one canonical event under the frame and retained-content limits.
    pub fn encode(&mut self, event: &LanguageStreamEvent) -> Result<Vec<Bytes>, Error> {
        if self.terminal_seen {
            return Err(protocol(
                "Anthropic Messages received an event after its terminal",
            ));
        }
        match event {
            LanguageStreamEvent::Started { id, model } => {
                if self.identity.is_some() {
                    return Err(protocol("Anthropic Messages received a duplicate start"));
                }
                if let Some(id) = id {
                    validate_id(id)?;
                }
                let frames = if let Some(model) = model {
                    vec![message_start(
                        &response_id(id.as_deref())?,
                        model,
                        self.usage,
                    )?]
                } else {
                    // Defer message_start until the public model is known.
                    Vec::new()
                };
                self.identity = Some((id.clone(), model.clone()));
                Ok(frames)
            }
            LanguageStreamEvent::Terminal(terminal) => {
                let frames = match terminal {
                    StreamTerminal::Completed { response } => self.completed(response)?,
                    StreamTerminal::Failed { .. } => vec![error_frame("language stream failed")?],
                    StreamTerminal::Cancelled { .. } => {
                        vec![error_frame("language stream was cancelled")?]
                    }
                    _ => return Err(unsupported("unsupported Anthropic Messages terminal")),
                };
                self.terminal_seen = true;
                Ok(frames)
            }
            _ if self.identity.is_none() => Err(protocol(
                "Anthropic Messages content arrived before Started",
            )),
            LanguageStreamEvent::Refusal { reason } => {
                if let Some(reason) = reason {
                    let existing = self.refusal.as_ref().and_then(Option::as_ref);
                    if existing.map_or(0, String::len).saturating_add(reason.len())
                        > MAX_REFUSAL_BYTES
                    {
                        return Err(limit("Anthropic Messages refusal exceeded the byte limit"));
                    }
                    self.refusal
                        .get_or_insert(None)
                        .get_or_insert_default()
                        .push_str(reason);
                } else {
                    self.refusal.get_or_insert(None);
                }
                Ok(Vec::new())
            }
            LanguageStreamEvent::Usage(update) => {
                self.usage.record(update)?;
                Ok(Vec::new())
            }
            LanguageStreamEvent::TextStart { id } => self.start_text(TextKind::Text, id),
            LanguageStreamEvent::TextDelta { id, delta } => {
                self.text_delta(TextKind::Text, id, delta)
            }
            LanguageStreamEvent::TextEnd { id } => self.end_text(TextKind::Text, id),
            LanguageStreamEvent::ReasoningStart { id } => self.start_text(TextKind::Thinking, id),
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                self.text_delta(TextKind::Thinking, id, delta)
            }
            LanguageStreamEvent::ReasoningEnd { id } => self.end_text(TextKind::Thinking, id),
            LanguageStreamEvent::ToolInputStart { id, name, owner } => {
                self.start_tool(id, name, owner)
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => self.tool_delta(id, delta),
            LanguageStreamEvent::ToolCall(call) => self.tool_call(call),
            _ => Err(unsupported(
                "the stream event has no Anthropic Messages projection",
            )),
        }
    }

    /// Whether a canonical terminal event was successfully projected.
    pub fn terminal_seen(&self) -> bool {
        self.terminal_seen
    }

    /// Check that EOF follows an explicit terminal event.
    pub fn finish(&mut self) -> Result<(), Error> {
        if self.terminal_seen {
            Ok(())
        } else {
            Err(Error::unexpected_eof())
        }
    }

    fn start_text(&mut self, kind: TextKind, id: &str) -> Result<Vec<Bytes>, Error> {
        validate_id(id)?;
        if self.blocks.iter().any(|block| block.is_text(kind, id)) {
            return Err(protocol("Anthropic Messages text block ID was reused"));
        }
        self.push_block(SentBlock::Text {
            kind,
            id: id.to_owned(),
            text: String::new(),
            ended: false,
        })
    }

    fn text_delta(&mut self, kind: TextKind, id: &str, delta: &str) -> Result<Vec<Bytes>, Error> {
        let index = self.text_index(kind, id)?;
        let open = self.is_open(index);
        let SentBlock::Text { text, ended, .. } = &mut self.blocks[index] else {
            return Err(unmatched_block());
        };
        if *ended {
            return Err(unmatched_block());
        }
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        let bytes = content_size(self.content_bytes, delta.len())?;
        let frame = kind.delta_frame(index, delta)?;
        text.push_str(delta);
        self.content_bytes = bytes;
        Ok(open.then_some(frame).into_iter().collect())
    }

    fn end_text(&mut self, kind: TextKind, id: &str) -> Result<Vec<Bytes>, Error> {
        let index = self.text_index(kind, id)?;
        let SentBlock::Text { ended, .. } = &mut self.blocks[index] else {
            return Err(unmatched_block());
        };
        if *ended {
            return Err(unmatched_block());
        }
        *ended = true;
        let result = self.flush_ready(Vec::new());
        if result.is_err()
            && let SentBlock::Text { ended, .. } = &mut self.blocks[index]
        {
            *ended = false;
        }
        result
    }

    fn text_index(&self, kind: TextKind, id: &str) -> Result<usize, Error> {
        self.blocks
            .iter()
            .position(|block| block.is_text(kind, id))
            .ok_or_else(unmatched_block)
    }

    fn start_tool(
        &mut self,
        id: &str,
        name: &str,
        owner: &ExecutionOwner,
    ) -> Result<Vec<Bytes>, Error> {
        if !matches!(owner, ExecutionOwner::Local) {
            return Err(unsupported(
                "Anthropic Messages tool_use requires a local tool call",
            ));
        }
        validate_id(id)?;
        // Reuse the canonical name contract before publishing tool_use.
        ToolCall::local(id, name, json!({})).map_err(|source| {
            protocol("invalid Anthropic Messages tool identity").with_source(source)
        })?;
        self.ensure_new_tool(id)?;
        self.push_block(SentBlock::ToolInput {
            id: id.to_owned(),
            name: name.to_owned(),
            json: String::new(),
        })
    }

    fn tool_delta(&mut self, id: &str, delta: &str) -> Result<Vec<Bytes>, Error> {
        let index = self.tool_index(id).ok_or_else(unmatched_block)?;
        let open = self.is_open(index);
        let SentBlock::ToolInput { json, .. } = &mut self.blocks[index] else {
            return Err(unmatched_block());
        };
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        if json.len().saturating_add(delta.len()) > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
            return Err(limit(
                "Anthropic Messages tool input exceeded the byte limit",
            ));
        }
        let bytes = content_size(self.content_bytes, delta.len())?;
        let frame = tool_delta_frame(index, delta)?;
        json.push_str(delta);
        self.content_bytes = bytes;
        Ok(open.then_some(frame).into_iter().collect())
    }

    fn tool_call(&mut self, call: &ToolCall) -> Result<Vec<Bytes>, Error> {
        validate_tool(call)?;
        let Some(index) = self.tool_index(call.id()) else {
            let bytes = content_size(self.content_bytes, call.input().encoded_json_bytes())?;
            let frames = self.push_block(SentBlock::ToolCall(call.clone()))?;
            self.content_bytes = bytes;
            return Ok(frames);
        };
        let SentBlock::ToolInput { name, json, .. } = &self.blocks[index] else {
            return Err(duplicate_tool());
        };
        validate_tool_completion(name, json, call)?;
        let bytes = content_size(
            self.content_bytes - json.len(),
            json.len().max(call.input().encoded_json_bytes()),
        )?;
        let frames = if self.is_open(index) && json.is_empty() {
            tool_input_frames(index, call)?
        } else {
            Vec::new()
        };
        let previous =
            std::mem::replace(&mut self.blocks[index], SentBlock::ToolCall(call.clone()));
        match self.flush_ready(frames) {
            Ok(frames) => {
                self.content_bytes = bytes;
                Ok(frames)
            }
            Err(error) => {
                self.blocks[index] = previous;
                Err(error)
            }
        }
    }

    fn push_block(&mut self, block: SentBlock) -> Result<Vec<Bytes>, Error> {
        if self.blocks.len() >= MAX_BLOCKS {
            return Err(limit("Anthropic Messages exceeded the content block limit"));
        }
        self.blocks.push(block);
        let result = self.flush_ready(Vec::new());
        if result.is_err() {
            self.blocks.pop();
        }
        result
    }

    fn is_open(&self, index: usize) -> bool {
        self.open && self.next_block == index
    }

    // Publish queued parts in order, stopping at the first unfinished block.
    // Commit the wire cursor only after all the returned frames are encoded.
    fn flush_ready(&mut self, frames: Vec<Bytes>) -> Result<Vec<Bytes>, Error> {
        if self
            .identity
            .as_ref()
            .is_none_or(|(_, model)| model.is_none())
        {
            return Ok(Vec::new());
        }
        let mut batch = FrameBatch::new();
        batch.extend(frames)?;
        let mut next = self.next_block;
        let mut open = self.open;
        for block in &self.blocks[next..] {
            if !open {
                batch.extend(block.initial_frames(next)?)?;
            }
            if !block.is_complete() {
                open = true;
                break;
            }
            batch.push(block_stop(next)?)?;
            next += 1;
            open = false;
        }
        self.next_block = next;
        self.open = open;
        Ok(batch.frames)
    }

    fn tool_index(&self, id: &str) -> Option<usize> {
        self.blocks
            .iter()
            .position(|block| block.tool_id() == Some(id))
    }

    fn ensure_new_tool(&self, id: &str) -> Result<(), Error> {
        if self.tool_index(id).is_some() {
            return Err(duplicate_tool());
        }
        Ok(())
    }

    fn completed(&self, response: &LanguageResponse) -> Result<Vec<Bytes>, Error> {
        if let Some(id) = response.id() {
            validate_id(id)?;
        }
        let mut projection = ResponseContent::new(response)?;
        if let Some(streamed_reason) = self.refusal.as_ref() {
            if projection.stop_reason != "refusal" {
                return Err(protocol(
                    "Anthropic Messages refusal requires a refusal terminal",
                ));
            }
            if let Some(reason) = projection.refusal {
                if reason != streamed_reason.as_deref() {
                    return Err(protocol("Anthropic Messages refusal changed at completion"));
                }
            } else {
                projection.refusal = Some(streamed_reason.as_deref());
                projection
                    .blocks
                    .extend(streamed_reason.as_deref().map(OutputBlock::Refusal));
            }
        }

        let mut usage = self.usage;
        usage.overlay(UsageProjection::from(response.usage()));
        let mut batch = FrameBatch::new();
        if let Some((id, model)) = &self.identity
            && (id
                .as_deref()
                .zip(response.id())
                .is_some_and(|(start, end)| start != end)
                || model
                    .as_ref()
                    .zip(response.model())
                    .is_some_and(|(start, end)| start != end))
        {
            return Err(protocol(
                "Anthropic Messages identity changed at completion",
            ));
        }
        if self
            .identity
            .as_ref()
            .is_none_or(|(_, model)| model.is_none())
        {
            let id = response_id(
                response
                    .id()
                    .or_else(|| self.identity.as_ref().and_then(|(id, _)| id.as_deref())),
            )?;
            batch.push(message_start(
                &id,
                required_model(response.model())?,
                usage,
            )?)?;
        }
        self.append_terminal_blocks(&projection.blocks, &mut batch)?;

        let mut delta = json!({"stop_reason": projection.stop_reason, "stop_sequence": null});
        if let Some(Some(reason)) = projection.refusal {
            delta["stop_details"] = refusal_details(reason);
        }
        batch.push(frame(
            "message_delta",
            json!({"delta": delta, "usage": usage.value()}),
        )?)?;
        batch.push(frame("message_stop", json!({}))?)?;
        Ok(batch.frames)
    }

    fn append_terminal_blocks(
        &self,
        blocks: &[OutputBlock<'_>],
        batch: &mut FrameBatch,
    ) -> Result<(), Error> {
        let mut bytes = self.content_bytes;
        for (index, block) in self.blocks.iter().enumerate().skip(self.next_block) {
            if !self.is_open(index) {
                batch.extend(block.initial_frames(index)?)?;
            }
            if let SentBlock::ToolInput { id, name, json } = block {
                let call = blocks
                    .iter()
                    .find_map(|block| match block {
                        OutputBlock::Tool(call) if call.id() == id => Some(*call),
                        _ => None,
                    })
                    .ok_or_else(|| protocol("Anthropic Messages tool input is unfinished"))?;
                validate_tool_completion(name, json, call)?;
                bytes = content_size(
                    bytes - json.len(),
                    json.len().max(call.input().encoded_json_bytes()),
                )?;
                if json.is_empty() {
                    batch.extend(tool_input_frames(index, call)?)?;
                }
            }
            batch.push(block_stop(index)?)?;
        }

        let mut next_sent = 0;
        let mut skipped = Vec::new();
        let mut next_index = self.blocks.len();
        for block in blocks {
            if let Some(offset) = self.blocks[next_sent..]
                .iter()
                .position(|sent| sent.matches_part(*block))
            {
                if next_index != self.blocks.len() {
                    return Err(protocol(
                        "Anthropic Messages terminal content reordered a streamed block",
                    ));
                }
                let matched = next_sent + offset;
                skipped.extend(&self.blocks[next_sent..matched]);
                let sent = &self.blocks[matched];
                match (sent, block) {
                    (SentBlock::ToolCall(previous), OutputBlock::Tool(call))
                        if previous != *call =>
                    {
                        return Err(protocol(
                            "Anthropic Messages tool call changed at completion",
                        ));
                    }
                    (SentBlock::Text { text, .. }, OutputBlock::Text(_, terminal_text))
                        if text != *terminal_text =>
                    {
                        return Err(protocol("Anthropic Messages text changed at completion"));
                    }
                    _ => {}
                }
                next_sent = matched + 1;
                continue;
            }
            if skipped.iter().any(|sent| sent.matches_value(*block)) {
                return Err(protocol(
                    "Anthropic Messages terminal content reordered a streamed block",
                ));
            }
            if let OutputBlock::Tool(call) = block {
                self.ensure_new_tool(call.id())?;
            }
            bytes = content_size(bytes, block.len())?;
            batch.extend(block.frames(next_index)?)?;
            next_index += 1;
        }
        Ok(())
    }
}

enum SentBlock {
    Text {
        kind: TextKind,
        id: String,
        text: String,
        ended: bool,
    },
    ToolInput {
        id: String,
        name: String,
        json: String,
    },
    ToolCall(ToolCall),
}

impl SentBlock {
    fn is_complete(&self) -> bool {
        match self {
            Self::Text { ended, .. } => *ended,
            Self::ToolInput { .. } => false,
            Self::ToolCall(_) => true,
        }
    }

    fn initial_frames(&self, index: usize) -> Result<Vec<Bytes>, Error> {
        match self {
            Self::Text { kind, text, .. } => kind.initial_frames(index, text),
            Self::ToolInput { id, name, json } => {
                let mut frames = vec![block_start(index, tool_block(id, name, &json!({})))?];
                frames.extend(chunked_deltas(json, |delta| {
                    tool_delta_frame(index, delta)
                })?);
                Ok(frames)
            }
            Self::ToolCall(call) => tool_start_frames(index, call),
        }
    }

    fn is_text(&self, kind: TextKind, id: &str) -> bool {
        matches!(self, Self::Text { kind: sent_kind, id: sent_id, .. } if *sent_kind == kind && sent_id == id)
    }

    fn tool_id(&self) -> Option<&str> {
        match self {
            Self::Text { .. } => None,
            Self::ToolInput { id, .. } => Some(id),
            Self::ToolCall(call) => Some(call.id()),
        }
    }

    fn matches_part(&self, block: OutputBlock<'_>) -> bool {
        match (self, block) {
            (Self::Text { kind, .. }, OutputBlock::Text(block_kind, _)) => *kind == block_kind,
            (_, OutputBlock::Tool(call)) => self.tool_id() == Some(call.id()),
            _ => false,
        }
    }

    fn matches_value(&self, block: OutputBlock<'_>) -> bool {
        match (self, block) {
            (Self::Text { kind, text, .. }, OutputBlock::Text(block_kind, block_text)) => {
                *kind == block_kind && text == block_text
            }
            _ => self.matches_part(block),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextKind {
    Text,
    Thinking,
}

impl TextKind {
    fn block(self, text: &str) -> Value {
        match self {
            Self::Text => json!({"type": "text", "text": text}),
            Self::Thinking => json!({"type": "thinking", "thinking": text}),
        }
    }

    fn delta_frame(self, index: usize, text: &str) -> Result<Bytes, Error> {
        ensure_frame_payload(text)?;
        let delta = match self {
            Self::Text => json!({"type": "text_delta", "text": text}),
            Self::Thinking => json!({"type": "thinking_delta", "thinking": text}),
        };
        block_delta(index, delta)
    }

    fn initial_frames(self, index: usize, text: &str) -> Result<Vec<Bytes>, Error> {
        let mut frames = vec![block_start(index, self.block(""))?];
        frames.extend(chunked_deltas(text, |delta| {
            self.delta_frame(index, delta)
        })?);
        Ok(frames)
    }
}

#[derive(Clone, Copy)]
enum OutputBlock<'a> {
    Text(TextKind, &'a str),
    Refusal(&'a str),
    Tool(&'a ToolCall),
}

impl OutputBlock<'_> {
    fn len(self) -> usize {
        match self {
            Self::Text(_, text) | Self::Refusal(text) => text.len(),
            Self::Tool(call) => call.input().encoded_json_bytes(),
        }
    }

    fn value(self) -> Value {
        match self {
            Self::Text(kind, text) => kind.block(text),
            Self::Refusal(text) => TextKind::Text.block(text),
            Self::Tool(call) => tool_block(call.id(), call.name(), call.arguments()),
        }
    }

    fn frames(self, index: usize) -> Result<Vec<Bytes>, Error> {
        let mut frames = match self {
            Self::Text(kind, text) => kind.initial_frames(index, text)?,
            Self::Refusal(text) => TextKind::Text.initial_frames(index, text)?,
            Self::Tool(call) => tool_start_frames(index, call)?,
        };
        frames.push(block_stop(index)?);
        Ok(frames)
    }
}

struct ResponseContent<'a> {
    blocks: Vec<OutputBlock<'a>>,
    stop_reason: &'static str,
    refusal: Option<Option<&'a str>>,
}

impl<'a> ResponseContent<'a> {
    fn new(response: &'a LanguageResponse) -> Result<Self, Error> {
        let stop_reason = match response.termination() {
            LanguageTermination::Completed(LanguageCompletionReason::Stop) => "end_turn",
            LanguageTermination::Completed(LanguageCompletionReason::ToolCalls) => "tool_use",
            LanguageTermination::Completed(LanguageCompletionReason::Refusal)
            | LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter) => "refusal",
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens) => {
                "max_tokens"
            }
            _ => {
                return Err(unsupported(
                    "the termination has no Anthropic Messages projection",
                ));
            }
        };
        if response.content().len() > MAX_BLOCKS {
            return Err(limit("Anthropic Messages exceeded the content block limit"));
        }
        let mut blocks = Vec::new();
        let mut tool_ids = BTreeSet::new();
        let mut refusal = None;
        let mut bytes = 0;
        for part in response.content() {
            let block = match part {
                ContentPart::Text { text } => OutputBlock::Text(TextKind::Text, text),
                ContentPart::Reasoning { text } => OutputBlock::Text(TextKind::Thinking, text),
                ContentPart::ToolCall(call) => {
                    validate_tool(call)?;
                    if !tool_ids.insert(call.id()) {
                        return Err(duplicate_tool());
                    }
                    OutputBlock::Tool(call)
                }
                ContentPart::Refusal { reason } if stop_reason == "refusal" => {
                    validate_refusal(reason.as_deref())?;
                    if refusal.replace(reason.as_deref()).is_some() {
                        return Err(unsupported(
                            "multiple refusals have no Anthropic Messages projection",
                        ));
                    }
                    let Some(reason) = reason else { continue };
                    OutputBlock::Refusal(reason)
                }
                _ => {
                    return Err(unsupported(
                        "the content part has no Anthropic Messages projection",
                    ));
                }
            };
            bytes = content_size(bytes, block.len())?;
            blocks.push(block);
        }
        Ok(Self {
            blocks,
            stop_reason,
            refusal,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct UsageProjection([Option<u64>; 5]);

impl From<&Usage> for UsageProjection {
    fn from(usage: &Usage) -> Self {
        Self([
            usage
                .no_cache_input_tokens()
                .value()
                .or(usage.input_tokens_opt()),
            usage.output_tokens_opt(),
            usage.cache_read_tokens_opt(),
            usage.cache_write_tokens_opt(),
            usage.reasoning_tokens_opt(),
        ])
    }
}

impl UsageProjection {
    fn value(self) -> Value {
        let [input, output, cache_read, cache_write, reasoning] = self.0;
        let mut usage = Value::Object(
            [
                ("input_tokens", input),
                ("output_tokens", output),
                ("cache_read_input_tokens", cache_read),
                ("cache_creation_input_tokens", cache_write),
            ]
            .into_iter()
            .filter_map(|(key, count)| Some((key.to_owned(), Value::from(count?))))
            .collect(),
        );
        if let Some(reasoning) = reasoning {
            usage["output_tokens_details"] = json!({"thinking_tokens": reasoning});
        }
        usage
    }

    fn overlay(&mut self, newer: Self) {
        for (known, observed) in self.0.iter_mut().zip(newer.0) {
            *known = observed.or(*known);
        }
    }

    fn record(&mut self, update: &UsageUpdate) -> Result<(), Error> {
        let projection = Self::from(update.usage());
        match update.kind() {
            UsageUpdateKind::Snapshot => self.overlay(projection),
            UsageUpdateKind::Delta => {
                let mut counts = self.0;
                for (count, delta) in counts.iter_mut().zip(projection.0) {
                    if let Some(delta) = delta {
                        *count = Some(count.unwrap_or_default().checked_add(delta).ok_or_else(
                            || protocol("Anthropic Messages usage delta overflowed"),
                        )?);
                    }
                }
                self.0 = counts;
            }
            _ => return Err(unsupported("unsupported Anthropic Messages usage update")),
        }
        Ok(())
    }
}

fn required_model(model: Option<&ModelId>) -> Result<&ModelId, Error> {
    model.ok_or_else(|| protocol("Anthropic Messages requires a public model ID"))
}

fn response_id(id: Option<&str>) -> Result<String, Error> {
    if let Some(id) = id {
        validate_id(id)?;
        return Ok(id.to_owned());
    }
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let sequence = NEXT_MESSAGE_ID.fetch_add(1, Ordering::Relaxed);
    Ok(format!(
        "msg_{:x}_{time:x}_{sequence:x}",
        std::process::id()
    ))
}

fn message(id: &str, model: &ModelId, usage: UsageProjection) -> Value {
    json!({"id": id, "type": "message", "role": "assistant", "model": model.as_str(),
        "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage.value()})
}

fn message_start(id: &str, model: &ModelId, usage: UsageProjection) -> Result<Bytes, Error> {
    frame(
        "message_start",
        json!({"message": message(id, model, usage)}),
    )
}

fn refusal_details(reason: &str) -> Value {
    json!({"type": "refusal", "category": null, "explanation": reason})
}

fn tool_block(id: &str, name: &str, input: &Value) -> Value {
    json!({"type": "tool_use", "id": id, "name": name, "input": input})
}

fn validate_tool_completion(name: &str, json: &str, call: &ToolCall) -> Result<(), Error> {
    if name != call.name() {
        return Err(protocol(
            "Anthropic Messages tool name changed at completion",
        ));
    }
    if !json.is_empty() {
        let streamed = serde_json::from_str::<Value>(json).map_err(|source| {
            protocol("Anthropic Messages streamed tool input was not valid JSON")
                .with_source(source)
        })?;
        if &streamed != call.arguments() {
            return Err(protocol(
                "Anthropic Messages tool input changed at completion",
            ));
        }
    }
    Ok(())
}

fn tool_start_frames(index: usize, call: &ToolCall) -> Result<Vec<Bytes>, Error> {
    let mut frames = vec![block_start(
        index,
        tool_block(call.id(), call.name(), &json!({})),
    )?];
    frames.extend(tool_input_frames(index, call)?);
    Ok(frames)
}

fn tool_input_frames(index: usize, call: &ToolCall) -> Result<Vec<Bytes>, Error> {
    let input = serde_json::to_string(call.arguments()).map_err(serialization_error)?;
    chunked_deltas(&input, |delta| tool_delta_frame(index, delta))
}

// Leave room for worst-case JSON escaping and SSE metadata when draining an
// assembled block. Every chunk ends on a UTF-8 character boundary.
fn chunked_deltas(
    mut text: &str,
    encode: impl Fn(&str) -> Result<Bytes, Error>,
) -> Result<Vec<Bytes>, Error> {
    let mut batch = FrameBatch::new();
    while !text.is_empty() {
        let mut end = text.len().min(MAX_FRAME_BYTES / 8);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        batch.push(encode(&text[..end])?)?;
        text = &text[end..];
    }
    Ok(batch.frames)
}

fn block_start(index: usize, block: Value) -> Result<Bytes, Error> {
    if index >= MAX_BLOCKS {
        return Err(limit("Anthropic Messages exceeded the content block limit"));
    }
    frame(
        "content_block_start",
        json!({"index": index, "content_block": block}),
    )
}

fn block_stop(index: usize) -> Result<Bytes, Error> {
    frame("content_block_stop", json!({"index": index}))
}

fn block_delta(index: usize, delta: Value) -> Result<Bytes, Error> {
    frame(
        "content_block_delta",
        json!({"index": index, "delta": delta}),
    )
}

fn tool_delta_frame(index: usize, delta: &str) -> Result<Bytes, Error> {
    ensure_frame_payload(delta)?;
    block_delta(
        index,
        json!({"type": "input_json_delta", "partial_json": delta}),
    )
}

fn error_frame(message: &'static str) -> Result<Bytes, Error> {
    frame(
        "error",
        json!({"error": {"type": "api_error", "message": message}}),
    )
}

fn frame(kind: &'static str, mut fields: Value) -> Result<Bytes, Error> {
    fields["type"] = json!(kind);
    let mut buffer = FrameBuffer(format!("event: {kind}\ndata: ").into_bytes());
    serde_json::to_writer(&mut buffer, &fields).map_err(|source| {
        if source.is_io() {
            limit("Anthropic Messages SSE frame exceeded the byte limit")
        } else {
            serialization_error(source)
        }
    })?;
    buffer.0.extend_from_slice(b"\n\n");
    Ok(Bytes::from(buffer.0))
}

struct FrameBuffer(Vec<u8>);

impl Write for FrameBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_FRAME_BYTES - b"\n\n".len() - self.0.len() {
            return Err(io::Error::other(
                "Anthropic Messages SSE frame exceeded the byte limit",
            ));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FrameBatch {
    frames: Vec<Bytes>,
    remaining: usize,
}

impl FrameBatch {
    fn new() -> Self {
        Self {
            frames: Vec::new(),
            remaining: MAX_CONTENT_BYTES,
        }
    }

    fn push(&mut self, frame: Bytes) -> Result<(), Error> {
        self.remaining = self
            .remaining
            .checked_sub(frame.len())
            .ok_or_else(|| limit("Anthropic Messages pending frames exceeded the byte limit"))?;
        self.frames.push(frame);
        Ok(())
    }

    fn extend(&mut self, frames: Vec<Bytes>) -> Result<(), Error> {
        for frame in frames {
            self.push(frame)?;
        }
        Ok(())
    }
}

fn ensure_frame_payload(text: &str) -> Result<(), Error> {
    if text.len() > MAX_FRAME_BYTES {
        return Err(limit(
            "Anthropic Messages SSE frame exceeded the byte limit",
        ));
    }
    Ok(())
}

fn content_size(current: usize, added: usize) -> Result<usize, Error> {
    current
        .checked_add(added)
        .filter(|bytes| *bytes <= MAX_CONTENT_BYTES)
        .ok_or_else(|| limit("Anthropic Messages content exceeded the byte limit"))
}

fn validate_id(id: &str) -> Result<(), Error> {
    if id.len() > MAX_ID_BYTES {
        return Err(limit("Anthropic Messages ID exceeded the byte limit"));
    }
    if id.trim().is_empty() || id.chars().any(char::is_control) {
        return Err(protocol("invalid Anthropic Messages ID"));
    }
    Ok(())
}

fn validate_refusal(reason: Option<&str>) -> Result<(), Error> {
    if reason.is_some_and(|reason| reason.len() > MAX_REFUSAL_BYTES) {
        return Err(limit("Anthropic Messages refusal exceeded the byte limit"));
    }
    Ok(())
}

fn validate_tool(call: &ToolCall) -> Result<(), Error> {
    validate_id(call.id())?;
    if !matches!(call.owner(), ExecutionOwner::Local) || !call.arguments().is_object() {
        return Err(unsupported(
            "Anthropic Messages tool_use requires local object input",
        ));
    }
    Ok(())
}

fn unmatched_block() -> Error {
    protocol("Anthropic Messages event did not match an active content part")
}

fn duplicate_tool() -> Error {
    protocol("Anthropic Messages tool call ID was reused")
}

fn protocol(message: &'static str) -> Error {
    Error::protocol_violation(message)
}

fn limit(message: &'static str) -> Error {
    Error::new(ErrorKind::ResponseLimit, message)
}

fn unsupported(message: &'static str) -> Error {
    Error::unsupported(message)
}

fn serialization_error(source: serde_json::Error) -> Error {
    Error::new(
        ErrorKind::Internal,
        "failed to encode Anthropic Messages JSON",
    )
    .with_source(source)
}
