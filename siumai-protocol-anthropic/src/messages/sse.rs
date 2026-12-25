//! Outbound Anthropic Messages response and SSE encoding.
//!
//! Named SSE events and stop details follow the Claude Messages API reference:
//! <https://platform.claude.com/docs/en/build-with-claude/streaming>
//! and <https://platform.claude.com/docs/en/api/messages/create> (checked 2026-12-06).
//! Canonical-only projections require the wire token counts. Native replay
//! requires a separately configured provider scope.

use std::collections::BTreeSet;
use std::fmt;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind, ExecutionOwner,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse, LanguageStreamEvent,
    LanguageTermination, ModelId, OpaqueProviderItem, StreamTerminal, ToolCall, Usage, UsageUpdate,
    UsageUpdateKind,
};

use super::PROTOCOL_ID;

const MAX_ID_BYTES: usize = 512;
const MAX_BLOCKS: usize = 256;
const MAX_CONTENT_BYTES: usize = 8 * 1024 * 1024;
const MAX_EVENTS_BEFORE_START: usize = 8192;
const MAX_FRAME_BYTES: usize = 1024 * 1024;
const MAX_REFUSAL_BYTES: usize = 64 * 1024;
// Bound the single metadata value copied into the public terminal frame.
const MAX_STOP_SEQUENCE_BYTES: usize = 4096;
static NEXT_MESSAGE_ID: AtomicU64 = AtomicU64::new(0);

/// Controls which upstream content an Anthropic Messages projection may omit.
///
/// Both modes require a known output count and a known or unambiguously
/// derivable uncached input count. They reject usage whose scope cannot be
/// represented by the projected counts, including nonempty usage iterations.
/// Both reject Anthropic-native opaque blocks because this encoder has no
/// authenticated replay scope.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MessagesProjectionMode {
    /// Omit known foreign replay envelopes, and other foreign opaque items
    /// when terminal text, tool calls, or refusals provide the canonical output.
    /// Reject reasoning without a native signature.
    #[default]
    Strict,
    /// Also omit standalone foreign opaque items and unsigned canonical
    /// reasoning, including incremental reasoning events.
    CrossProtocol,
}

/// Project a canonical response onto Anthropic's Messages JSON shape.
///
/// The caller selects the public model ID. Uses [`MessagesProjectionMode::Strict`].
pub fn encode_messages_response(
    response: &LanguageResponse,
    model: &ModelId,
) -> Result<Value, Error> {
    encode_messages_response_with_mode(response, model, MessagesProjectionMode::Strict)
}

/// Project a canonical response using the selected content omission policy.
pub fn encode_messages_response_with_mode(
    response: &LanguageResponse,
    model: &ModelId,
    mode: MessagesProjectionMode,
) -> Result<Value, Error> {
    let projection = ResponseContent::new(response, mode, false)?;
    let id = response_id(response.id())?;
    let mut message = message(
        &id,
        model,
        UsageProjection::read(response.usage())?.value()?,
    );
    message["content"] = Value::Array(
        projection
            .blocks
            .iter()
            .map(|block| block.value())
            .collect(),
    );
    message["stop_reason"] = json!(projection.stop_reason);
    message["stop_sequence"] = json!(projection.stop_sequence);
    if let Some(Some(reason)) = projection.refusal {
        message["stop_details"] = refusal_details(reason);
    }
    Ok(message)
}

/// Stateful downstream encoder for one Anthropic Messages SSE stream.
///
/// Supply `Started` before incremental events. The encoder buffers up to 8,192
/// events and 8 MiB of content while waiting for the model ID and required token
/// counts. A terminal-only response can supply both. Each returned buffer is one
/// named SSE frame. Overlapping parts are buffered in start order, and tool
/// input is withheld until its call is complete. Failures and cancellations
/// emit one sanitized `error` frame.
#[derive(Default)]
pub struct MessagesSseEncoder {
    mode: MessagesProjectionMode,
    identity: Option<(Option<String>, Option<ModelId>)>,
    started_usage: Option<UsageProjection>,
    events_before_start: usize,
    blocks: Vec<SentBlock>,
    next_block: usize,
    open: bool,
    content_bytes: usize,
    usage: UsageProjection,
    refusal: Option<Option<String>>,
    saw_unrecognized_foreign_opaque: bool,
    terminal_seen: bool,
}

impl fmt::Debug for MessagesSseEncoder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MessagesSseEncoder")
            .field("mode", &self.mode)
            .field("started", &self.identity.is_some())
            .field("block_count", &self.blocks.len())
            .field("terminal_seen", &self.terminal_seen)
            .finish_non_exhaustive()
    }
}

impl MessagesSseEncoder {
    /// Create a strict encoder for one message.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an encoder with an explicit content omission policy.
    pub fn with_mode(mode: MessagesProjectionMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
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
                self.identity = Some((id.clone(), model.clone()));
                Ok(Vec::new())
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
            _ => {
                let waiting = self.started_usage.is_none();
                let omitted = self.is_omitted_cross_protocol_event(event);
                if waiting
                    && !omitted
                    && self.events_before_start == MAX_EVENTS_BEFORE_START
                    && !matches!(event, LanguageStreamEvent::Usage(_))
                {
                    return Err(limit(
                        "Anthropic Messages exceeded the event limit before message_start",
                    ));
                }
                let frames = self.incremental(event)?;
                if waiting && !omitted && self.started_usage.is_none() {
                    self.events_before_start =
                        (self.events_before_start + 1).min(MAX_EVENTS_BEFORE_START);
                }
                Ok(frames)
            }
        }
    }

    fn incremental(&mut self, event: &LanguageStreamEvent) -> Result<Vec<Bytes>, Error> {
        match event {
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
                let mut usage = self.usage;
                usage.record(update)?;
                let frames = self.flush_ready(usage)?;
                if self.started_usage.is_none()
                    && self.events_before_start == MAX_EVENTS_BEFORE_START
                {
                    return Err(limit(
                        "Anthropic Messages exceeded the event limit before message_start",
                    ));
                }
                self.usage = usage;
                Ok(frames)
            }
            LanguageStreamEvent::TextStart { id } => self.start_text(id),
            LanguageStreamEvent::TextDelta { id, delta } => self.text_delta(id, delta),
            LanguageStreamEvent::TextEnd { id } => self.end_text(id),
            LanguageStreamEvent::ReasoningStart { .. }
            | LanguageStreamEvent::ReasoningDelta { .. }
            | LanguageStreamEvent::ReasoningEnd { .. } => match self.mode {
                MessagesProjectionMode::Strict => Err(unsigned_reasoning()),
                MessagesProjectionMode::CrossProtocol => Ok(Vec::new()),
            },
            LanguageStreamEvent::Citation(_)
                if self.mode == MessagesProjectionMode::CrossProtocol =>
            {
                Ok(Vec::new())
            }
            LanguageStreamEvent::ProviderOpaque(item) if is_foreign_opaque(item) => {
                self.saw_unrecognized_foreign_opaque |= self.mode == MessagesProjectionMode::Strict
                    && !is_known_foreign_replay_envelope(item);
                Ok(Vec::new())
            }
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

    fn start_text(&mut self, id: &str) -> Result<Vec<Bytes>, Error> {
        validate_id(id)?;
        if self.blocks.iter().any(|block| block.is_text(id)) {
            return Err(protocol("Anthropic Messages text block ID was reused"));
        }
        self.push_block(SentBlock::Text {
            id: id.to_owned(),
            text: String::new(),
            ended: false,
        })
    }

    fn text_delta(&mut self, id: &str, delta: &str) -> Result<Vec<Bytes>, Error> {
        let index = self.text_index(id)?;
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
        let frame = text_delta_frame(index, delta)?;
        text.push_str(delta);
        self.content_bytes = bytes;
        Ok(open.then_some(frame).into_iter().collect())
    }

    fn end_text(&mut self, id: &str) -> Result<Vec<Bytes>, Error> {
        let index = self.text_index(id)?;
        let SentBlock::Text { ended, .. } = &mut self.blocks[index] else {
            return Err(unmatched_block());
        };
        if *ended {
            return Err(unmatched_block());
        }
        *ended = true;
        let result = self.flush_ready(self.usage);
        if result.is_err()
            && let SentBlock::Text { ended, .. } = &mut self.blocks[index]
        {
            *ended = false;
        }
        result
    }

    fn text_index(&self, id: &str) -> Result<usize, Error> {
        self.blocks
            .iter()
            .position(|block| block.is_text(id))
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
        json.push_str(delta);
        self.content_bytes = bytes;
        Ok(Vec::new())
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
            call.input().encoded_json_bytes(),
        )?;
        let previous =
            std::mem::replace(&mut self.blocks[index], SentBlock::ToolCall(call.clone()));
        match self.flush_ready(self.usage) {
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
        let result = self.flush_ready(self.usage);
        if result.is_err() {
            self.blocks.pop();
        }
        result
    }

    fn is_omitted_cross_protocol_event(&self, event: &LanguageStreamEvent) -> bool {
        self.mode == MessagesProjectionMode::CrossProtocol
            && matches!(
                event,
                LanguageStreamEvent::ReasoningStart { .. }
                    | LanguageStreamEvent::ReasoningDelta { .. }
                    | LanguageStreamEvent::ReasoningEnd { .. }
                    | LanguageStreamEvent::Citation(_)
            )
            || matches!(
                event,
                LanguageStreamEvent::ProviderOpaque(item)
                    if self.mode == MessagesProjectionMode::CrossProtocol && is_foreign_opaque(item)
            )
    }

    fn is_open(&self, index: usize) -> bool {
        self.open && self.next_block == index
    }

    // Publish queued parts in order, stopping at the first unfinished block.
    // Commit the wire cursor only after all the returned frames are encoded.
    fn flush_ready(&mut self, usage: UsageProjection) -> Result<Vec<Bytes>, Error> {
        let mut batch = FrameBatch::new();
        let mut started_usage = self.started_usage;
        if started_usage.is_none() {
            let Some((id, Some(model))) = &self.identity else {
                return Ok(Vec::new());
            };
            let exact_start = usage
                .input_tokens()
                .zip(usage.output)
                .filter(|(input_tokens, _)| usage.validate_scope(*input_tokens).is_ok());
            if let Some((input_tokens, output_tokens)) = exact_start {
                batch.push(message_start(
                    &response_id(id.as_deref())?,
                    model,
                    usage.value_with_counts(input_tokens, output_tokens),
                )?)?;
                started_usage = Some(usage);
            } else if self.mode == MessagesProjectionMode::CrossProtocol && !self.blocks.is_empty()
            {
                let placeholder = UsageProjection {
                    input: Some(0),
                    uncached_input: Some(0),
                    output: Some(0),
                    ..UsageProjection::default()
                };
                batch.push(message_start(
                    &response_id(id.as_deref())?,
                    model,
                    placeholder.value_with_counts(0, 0),
                )?)?;
                started_usage = Some(placeholder);
            } else {
                return Ok(Vec::new());
            }
        }
        let mut next = self.next_block;
        let mut open = self.open;
        for block in &self.blocks[next..] {
            if matches!(block, SentBlock::ToolInput { .. }) {
                break;
            }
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
        self.started_usage = started_usage;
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
        let has_streamed_stop_text = matches!(
            response.termination(),
            LanguageTermination::Completed(LanguageCompletionReason::Stop)
        ) && self
            .blocks
            .iter()
            .any(|block| matches!(block, SentBlock::Text { text, .. } if !text.is_empty()));
        if self.saw_unrecognized_foreign_opaque
            && !has_canonical_output(response.content())
            && !has_streamed_stop_text
        {
            return Err(unprojectable_content());
        }
        let mut projection = ResponseContent::new(response, self.mode, has_streamed_stop_text)?;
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
        let terminal_usage = UsageProjection::read(response.usage())?;
        terminal_usage.validate_input_scope()?;
        terminal_usage.validate_text_scope()?;
        usage.overlay(terminal_usage);
        let input_tokens = usage.required_input_tokens()?;
        usage.validate_scope(input_tokens)?;
        if self
            .started_usage
            .and_then(UsageProjection::input_tokens)
            .is_some_and(|start| input_tokens < start)
        {
            return Err(protocol(
                "Anthropic Messages input usage changed after message_start",
            ));
        }
        let output_tokens = usage.required_output_tokens()?;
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
        if self.started_usage.is_none() {
            let (start_id, start_model) = self
                .identity
                .as_ref()
                .map_or((None, None), |(id, model)| (id.as_deref(), model.as_ref()));
            let id = response_id(response.id().or(start_id))?;
            batch.push(message_start(
                &id,
                required_model(start_model.or(response.model()))?,
                usage.value_with_counts(input_tokens, output_tokens),
            )?)?;
        }
        if matches!(
            response.termination(),
            LanguageTermination::Completed(LanguageCompletionReason::Refusal)
        ) {
            // This terminal explicitly invalidates all provisional output.
            if self.open {
                batch.push(block_stop(self.next_block)?)?;
            }
            let first_index = self.next_block + usize::from(self.open);
            // Refusal details carry the explanation even when the wire block
            // budget has already been consumed by provisional output.
            for (index, block) in projection
                .blocks
                .iter()
                .take(MAX_BLOCKS - first_index)
                .enumerate()
            {
                batch.extend(block.frames(first_index + index)?)?;
            }
        } else {
            self.append_terminal_blocks(&projection, &mut batch)?;
        }

        let mut delta = json!({"stop_reason": projection.stop_reason, "stop_sequence": projection.stop_sequence});
        if let Some(Some(reason)) = projection.refusal {
            delta["stop_details"] = refusal_details(reason);
        }
        batch.push(frame(
            "message_delta",
            json!({"delta": delta, "usage": usage.delta_value(input_tokens, output_tokens, self.started_usage)}),
        )?)?;
        batch.push(frame("message_stop", json!({}))?)?;
        Ok(batch.frames)
    }

    fn append_terminal_blocks(
        &self,
        projection: &ResponseContent<'_>,
        batch: &mut FrameBatch,
    ) -> Result<(), Error> {
        let blocks = &projection.blocks;
        let discard_pending = matches!(
            projection.stop_reason,
            "refusal" | "max_tokens" | "schema_enforcement_failed"
        );
        let allow_omitted_text = matches!(projection.stop_reason, "end_turn" | "stop_sequence");
        let mut retained = Vec::with_capacity(self.blocks.len());
        let mut bytes = self.content_bytes;
        for block in &self.blocks {
            if discard_pending && let SentBlock::ToolInput { json, .. } = block {
                bytes -= json.len();
            } else {
                retained.push(block);
            }
        }
        for (index, block) in retained.iter().enumerate().skip(self.next_block) {
            if let SentBlock::ToolInput { id, name, json } = *block {
                let call = blocks
                    .iter()
                    .find_map(|block| match block {
                        OutputBlock::Tool(call) if call.id() == id => Some(*call),
                        _ => None,
                    })
                    .ok_or_else(|| protocol("Anthropic Messages tool input is unfinished"))?;
                validate_tool_completion(name, json, call)?;
                bytes = content_size(bytes - json.len(), call.input().encoded_json_bytes())?;
                batch.extend(tool_start_frames(index, call)?)?;
            } else if !self.is_open(index) {
                batch.extend(block.initial_frames(index)?)?;
            }
            batch.push(block_stop(index)?)?;
        }

        let mut next_sent = 0;
        let mut skipped = Vec::new();
        let mut next_index = retained.len();
        for block in blocks {
            if discard_pending
                && let OutputBlock::Tool(call) = block
                && self
                    .tool_index(call.id())
                    .is_some_and(|index| matches!(self.blocks[index], SentBlock::ToolInput { .. }))
            {
                continue;
            }
            let remaining = &retained[next_sent..];
            let exact_text = (allow_omitted_text && matches!(block, OutputBlock::Text(_)))
                .then(|| remaining.iter().position(|sent| sent.matches_value(*block)))
                .flatten();
            if let Some(offset) =
                exact_text.or_else(|| remaining.iter().position(|sent| sent.matches_part(*block)))
            {
                if next_index != retained.len() {
                    return Err(protocol(
                        "Anthropic Messages terminal content reordered a streamed block",
                    ));
                }
                let matched = next_sent + offset;
                ensure_no_omitted_tools(&retained[next_sent..matched])?;
                skipped.extend_from_slice(&retained[next_sent..matched]);
                let sent = retained[matched];
                match (sent, block) {
                    (SentBlock::ToolCall(previous), OutputBlock::Tool(call))
                        if previous != *call =>
                    {
                        return Err(protocol(
                            "Anthropic Messages tool call changed at completion",
                        ));
                    }
                    (SentBlock::Text { text, .. }, OutputBlock::Text(terminal_text))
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
        ensure_no_omitted_tools(&retained[next_sent..])
    }
}

fn ensure_no_omitted_tools(blocks: &[&SentBlock]) -> Result<(), Error> {
    if blocks.iter().any(|block| block.tool_id().is_some()) {
        return Err(protocol(
            "Anthropic Messages terminal omitted or reordered a streamed tool call",
        ));
    }
    Ok(())
}

enum SentBlock {
    Text {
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
            Self::Text { text, .. } => text_start_frames(index, text),
            Self::ToolInput { .. } => Err(protocol("Anthropic Messages tool input is unfinished")),
            Self::ToolCall(call) => tool_start_frames(index, call),
        }
    }

    fn is_text(&self, id: &str) -> bool {
        matches!(self, Self::Text { id: sent_id, .. } if sent_id == id)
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
            (Self::Text { .. }, OutputBlock::Text(_)) => true,
            (_, OutputBlock::Tool(call)) => self.tool_id() == Some(call.id()),
            _ => false,
        }
    }

    fn matches_value(&self, block: OutputBlock<'_>) -> bool {
        match (self, block) {
            (Self::Text { text, .. }, OutputBlock::Text(block_text)) => text == block_text,
            _ => self.matches_part(block),
        }
    }
}

#[derive(Clone, Copy)]
enum OutputBlock<'a> {
    Text(&'a str),
    Refusal(&'a str),
    Tool(&'a ToolCall),
}

impl OutputBlock<'_> {
    fn len(self) -> usize {
        match self {
            Self::Text(text) | Self::Refusal(text) => text.len(),
            Self::Tool(call) => call.input().encoded_json_bytes(),
        }
    }

    fn value(self) -> Value {
        match self {
            Self::Text(text) | Self::Refusal(text) => text_block(text),
            Self::Tool(call) => tool_block(call.id(), call.name(), call.arguments()),
        }
    }

    fn frames(self, index: usize) -> Result<Vec<Bytes>, Error> {
        let mut frames = match self {
            Self::Text(text) | Self::Refusal(text) => text_start_frames(index, text)?,
            Self::Tool(call) => tool_start_frames(index, call)?,
        };
        frames.push(block_stop(index)?);
        Ok(frames)
    }
}

struct ResponseContent<'a> {
    blocks: Vec<OutputBlock<'a>>,
    stop_reason: &'static str,
    stop_sequence: Option<&'a str>,
    refusal: Option<Option<&'a str>>,
}

impl<'a> ResponseContent<'a> {
    fn new(
        response: &'a LanguageResponse,
        mode: MessagesProjectionMode,
        has_streamed_stop_text: bool,
    ) -> Result<Self, Error> {
        if response.content().len() > MAX_BLOCKS {
            return Err(limit("Anthropic Messages exceeded the content block limit"));
        }
        let cross_protocol = mode == MessagesProjectionMode::CrossProtocol;
        let allows_foreign_opaque =
            cross_protocol || has_streamed_stop_text || has_canonical_output(response.content());
        let parts = response.content().iter().filter(|part| match part {
            ContentPart::Reasoning { .. } | ContentPart::Citation(_) | ContentPart::Media(_) => {
                !cross_protocol
            }
            ContentPart::ProviderOpaque(item) => {
                !(is_foreign_opaque(item)
                    && (allows_foreign_opaque || is_known_foreign_replay_envelope(item)))
            }
            _ => true,
        });
        let mut stop_sequence = None;
        let stop_reason = match response.termination() {
            LanguageTermination::Completed(LanguageCompletionReason::Stop) => {
                if parts
                    .clone()
                    .any(|part| matches!(part, ContentPart::Refusal { .. }))
                    && parts.clone().all(|part| match part {
                        ContentPart::Refusal { .. } => true,
                        ContentPart::Text { text } => text.is_empty(),
                        _ => false,
                    })
                {
                    "refusal"
                } else {
                    stop_sequence = projected_stop_sequence(response)?;
                    if stop_sequence.is_some() {
                        "stop_sequence"
                    } else {
                        "end_turn"
                    }
                }
            }
            LanguageTermination::Completed(LanguageCompletionReason::ToolCalls) => "tool_use",
            LanguageTermination::Completed(LanguageCompletionReason::Refusal)
            | LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter) => "refusal",
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens) => {
                "max_tokens"
            }
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(reason))
                if reason == "model_context_window_exceeded" =>
            {
                "model_context_window_exceeded"
            }
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(reason))
                if reason == "schema_enforcement_failed" =>
            {
                "schema_enforcement_failed"
            }
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(reason))
                if reason == "pause_turn" =>
            {
                "pause_turn"
            }
            _ => {
                return Err(unsupported(
                    "the termination has no Anthropic Messages projection",
                ));
            }
        };
        let mut blocks = Vec::new();
        let mut tool_ids = BTreeSet::new();
        let mut refusal = None;
        let mut bytes = 0;
        for part in parts {
            let block = match part {
                ContentPart::Reasoning { .. } => return Err(unsigned_reasoning()),
                ContentPart::Text { .. } | ContentPart::ToolCall(_)
                    if matches!(stop_reason, "refusal" | "schema_enforcement_failed") =>
                {
                    continue;
                }
                ContentPart::Text { text } => OutputBlock::Text(text),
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
                _ => return Err(unprojectable_content()),
            };
            bytes = content_size(bytes, block.len())?;
            blocks.push(block);
        }
        if stop_reason == "tool_use" && tool_ids.is_empty() {
            return Err(unsupported(
                "Anthropic Messages tool_use termination requires a visible tool call",
            ));
        }
        Ok(Self {
            blocks,
            stop_reason,
            stop_sequence,
            refusal,
        })
    }
}

fn has_canonical_output(parts: &[ContentPart]) -> bool {
    parts.iter().any(|part| {
        matches!(
            part,
            ContentPart::Text { .. } | ContentPart::ToolCall(_) | ContentPart::Refusal { .. }
        )
    })
}

fn is_foreign_opaque(item: &OpaqueProviderItem) -> bool {
    item.provenance().protocol().as_str() != PROTOCOL_ID
}

fn is_known_foreign_replay_envelope(item: &OpaqueProviderItem) -> bool {
    matches!(
        (item.provenance().protocol().as_str(), item.kind()),
        ("openai.responses", "response.output_item")
            | ("gemini-generate-content", "google.generate_content.part")
            | ("bedrock-converse", "bedrock-converse-trace")
    )
}

fn projected_stop_sequence(response: &LanguageResponse) -> Result<Option<&str>, Error> {
    let Some(value) = response
        .provider_metadata()
        .get(PROTOCOL_ID)
        .and_then(|metadata| metadata.get("stop_sequence"))
        .filter(|value| !value.is_null())
    else {
        return Ok(None);
    };
    let sequence = value
        .as_str()
        .filter(|sequence| !sequence.is_empty())
        .ok_or_else(|| protocol("Anthropic Messages stop_sequence must be a non-empty string"))?;
    if sequence.len() > MAX_STOP_SEQUENCE_BYTES {
        return Err(limit(
            "Anthropic Messages stop_sequence exceeded the byte limit",
        ));
    }
    Ok(Some(sequence))
}

#[derive(Clone, Copy, Default)]
struct UsageProjection {
    input: Option<u64>,
    uncached_input: Option<u64>,
    output: Option<u64>,
    text_output: Option<u64>,
    cache_read: Option<u64>,
    cache_write: Option<u64>,
    reasoning: Option<u64>,
}

impl UsageProjection {
    fn read(usage: &Usage) -> Result<Self, Error> {
        Ok(Self {
            input: usage.input_tokens_opt(),
            uncached_input: usage.no_cache_input_tokens().value(),
            output: usage.output_tokens_opt(),
            text_output: usage.text_output_tokens().value(),
            cache_read: usage.cache_read_tokens_opt(),
            cache_write: usage.cache_write_tokens_opt(),
            reasoning: usage.reasoning_tokens_opt(),
        })
    }

    fn validate_input_scope(self) -> Result<(), Error> {
        if self.input.is_none() && self.uncached_input.is_some() {
            return Err(protocol(
                "Anthropic Messages projection would infer unknown total input usage",
            ));
        }
        Ok(())
    }

    fn validate_scope(self, input: u64) -> Result<(), Error> {
        self.validate_input_scope()?;
        let projected_input = input
            .checked_add(self.cache_read.unwrap_or_default())
            .and_then(|count| count.checked_add(self.cache_write.unwrap_or_default()));
        if projected_input != self.input {
            return Err(protocol(
                "Anthropic Messages projection would change total input usage",
            ));
        }
        self.validate_text_scope()
    }

    fn validate_text_scope(self) -> Result<(), Error> {
        if let Some(text) = self
            .output
            .zip(self.reasoning)
            .and_then(|(output, reasoning)| output.checked_sub(reasoning))
            && self.text_output != Some(text)
        {
            return Err(protocol(
                "Anthropic Messages projection would change text output usage",
            ));
        }
        Ok(())
    }

    fn input_tokens(self) -> Option<u64> {
        self.uncached_input.or_else(|| {
            let input = self.input?;
            match (self.cache_read, self.cache_write) {
                (None, None) => Some(input),
                (Some(read), Some(write)) => input.checked_sub(read)?.checked_sub(write),
                _ => None,
            }
        })
    }

    fn required_input_tokens(self) -> Result<u64, Error> {
        self.input_tokens().ok_or_else(|| {
            protocol("Anthropic Messages requires known, unambiguous uncached input_tokens")
        })
    }

    fn value(self) -> Result<Value, Error> {
        let input = self.required_input_tokens()?;
        self.validate_scope(input)?;
        Ok(self.value_with_counts(input, self.required_output_tokens()?))
    }

    fn required_output_tokens(self) -> Result<u64, Error> {
        self.output
            .ok_or_else(|| protocol("Anthropic Messages requires known output_tokens"))
    }

    fn value_with_counts(self, input: u64, output: u64) -> Value {
        self.wire_fields(Some(input), output, self.cache_read, self.cache_write)
    }

    fn delta_value(self, input: u64, output: u64, started: Option<Self>) -> Value {
        let start = started.unwrap_or(self);
        self.wire_fields(
            Some(input).filter(|count| Some(*count) != start.input_tokens()),
            output,
            self.cache_read
                .filter(|read| Some(*read) != start.cache_read),
            self.cache_write
                .filter(|write| Some(*write) != start.cache_write),
        )
    }

    fn wire_fields(
        self,
        input: Option<u64>,
        output: u64,
        read: Option<u64>,
        write: Option<u64>,
    ) -> Value {
        let mut usage = [
            ("input_tokens", input),
            ("output_tokens", Some(output)),
            ("cache_read_input_tokens", read),
            ("cache_creation_input_tokens", write),
        ]
        .into_iter()
        .filter_map(|(key, count)| Some((key.to_owned(), Value::from(count?))))
        .collect::<Map<_, _>>();
        if let Some(reasoning) = self.reasoning {
            usage.insert(
                "output_tokens_details".to_owned(),
                json!({"thinking_tokens": reasoning}),
            );
        }
        Value::Object(usage)
    }

    fn overlay(&mut self, newer: Self) {
        self.input = self.input.max(newer.input);
        self.uncached_input = self.uncached_input.max(newer.uncached_input);
        self.output = self.output.max(newer.output);
        self.text_output = self.text_output.max(newer.text_output);
        self.cache_read = self.cache_read.max(newer.cache_read);
        self.cache_write = self.cache_write.max(newer.cache_write);
        self.reasoning = self.reasoning.max(newer.reasoning);
    }

    fn record(&mut self, update: &UsageUpdate) -> Result<(), Error> {
        let projection = Self::read(update.usage())?;
        match update.kind() {
            UsageUpdateKind::Snapshot => self.overlay(projection),
            UsageUpdateKind::Delta => {
                *self = Self {
                    input: add_usage_delta(self.input, projection.input)?,
                    uncached_input: add_usage_delta(
                        self.uncached_input,
                        projection.uncached_input,
                    )?,
                    output: add_usage_delta(self.output, projection.output)?,
                    text_output: add_usage_delta(self.text_output, projection.text_output)?,
                    cache_read: add_usage_delta(self.cache_read, projection.cache_read)?,
                    cache_write: add_usage_delta(self.cache_write, projection.cache_write)?,
                    reasoning: add_usage_delta(self.reasoning, projection.reasoning)?,
                };
            }
            _ => return Err(unsupported("unsupported Anthropic Messages usage update")),
        }
        Ok(())
    }
}

fn add_usage_delta(count: Option<u64>, delta: Option<u64>) -> Result<Option<u64>, Error> {
    match delta {
        Some(delta) => count
            .unwrap_or_default()
            .checked_add(delta)
            .map(Some)
            .ok_or_else(|| protocol("Anthropic Messages usage delta overflowed")),
        None => Ok(count),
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

fn message(id: &str, model: &ModelId, usage: Value) -> Value {
    json!({"id": id, "type": "message", "role": "assistant", "model": model.as_str(),
        "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage})
}

fn message_start(id: &str, model: &ModelId, usage: Value) -> Result<Bytes, Error> {
    frame(
        "message_start",
        json!({"message": message(id, model, usage)}),
    )
}

fn text_block(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn text_delta_frame(index: usize, text: &str) -> Result<Bytes, Error> {
    ensure_frame_payload(text)?;
    block_delta(index, json!({"type": "text_delta", "text": text}))
}

fn text_start_frames(index: usize, text: &str) -> Result<Vec<Bytes>, Error> {
    let mut frames = vec![block_start(index, text_block(""))?];
    frames.extend(chunked_deltas(text, |delta| {
        text_delta_frame(index, delta)
    })?);
    Ok(frames)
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

fn unprojectable_content() -> Error {
    unsupported("the content part has no Anthropic Messages projection")
}

fn unsigned_reasoning() -> Error {
    unsupported("Anthropic Messages thinking requires a native signature")
}

fn serialization_error(source: serde_json::Error) -> Error {
    Error::new(
        ErrorKind::Internal,
        "failed to encode Anthropic Messages JSON",
    )
    .with_source(source)
}
