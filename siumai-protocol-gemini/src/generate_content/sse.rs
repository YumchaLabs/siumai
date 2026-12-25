use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use serde::Serialize;
use serde_json::{Map, Value, json};
use siumai_core::{
    Citation, ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind, ExecutionOwner,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse, LanguageStreamEvent,
    LanguageTermination, ModelId, OpaqueProviderItem, StreamTerminal, ToolCall, Usage, UsageUpdate,
    UsageUpdateKind,
};

use super::language::{
    GENERATE_CONTENT_PART_KIND, InlineMedia, MAX_METADATA_TEXT_BYTES, MAX_MODALITY_ENTRIES,
    MAX_PARTS_PER_CONTENT, MAX_PROVIDER_METADATA_BYTES, MAX_RESPONSE_BODY_BYTES,
    MAX_RESPONSE_ID_BYTES, ModalityTokenCountWire, compatible_text_part, decode_media,
    encode_media, encoded_json_size, is_code_part, project_response_part, valid_bounded_text,
    valid_grounding_uri, validate_modality_entries,
};
use super::stream::MAX_STREAM_FRAME_BYTES;

const MAX_BUFFERED_TOOL_BYTES: usize = 8 * 1024 * 1024;
const MAX_PROJECTED_PART_DEPTH: usize = 112;
static NEXT_RESPONSE_ID: AtomicU64 = AtomicU64::new(0);

/// Project a canonical response into one Gemini Generate Content candidate.
///
/// `model` is the downstream model name. Foreign provider replay items are
/// omitted. Gemini replay companions replace matching portable parts so their
/// metadata is carried once. Citations with HTTP(S) URLs become grounding chunks.
pub fn encode_generate_content_response(
    response: &LanguageResponse,
    model: &str,
) -> Result<Value, Error> {
    let model = checked_model(model)?;
    let id = checked_response_id(response.id())?.unwrap_or_else(generate_response_id);
    let output = project_output(response, false)?;
    let value = payload(
        &model,
        &id,
        output.parts,
        output.grounding.chunks,
        Some(finish_reason(response.termination())),
        UsageProjection::from_usage(response.usage())?,
    );
    check_size(json_size(&value)?, MAX_RESPONSE_BODY_BYTES)?;
    Ok(value)
}

/// Encodes one canonical language stream as Gemini Generate Content SSE frames.
///
/// Construct with the model name exposed on the downstream route. The response
/// ID stays fixed after the first frame. Function calls are projected as atomic
/// parts at the terminal event, where native Gemini signatures can be attached.
pub struct GenerateContentSseEncoder {
    model: ModelId,
    id: Option<String>,
    started: bool,
    terminal: bool,
    parts: Vec<Value>,
    buffered_from: Option<(usize, PartBudget)>,
    awaiting_text: bool,
    native_delta_pending: bool,
    budget: PartBudget,
    grounding: Grounding,
    pending: Vec<PendingCall>,
    pending_bytes: usize,
    committed_calls: Vec<Value>,
    committed_budget: PartBudget,
    usage: UsageProjection,
}

impl fmt::Debug for GenerateContentSseEncoder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GenerateContentSseEncoder")
            .field("started", &self.started)
            .field("terminal", &self.terminal)
            .field("part_count", &self.parts.len())
            .field("grounding_count", &self.grounding.chunks.len())
            .field("pending_call_count", &self.pending.len())
            .field("committed_call_count", &self.committed_calls.len())
            .finish_non_exhaustive()
    }
}

impl GenerateContentSseEncoder {
    /// Create an encoder for one downstream response stream.
    pub fn new(model: &str) -> Result<Self, Error> {
        Ok(Self {
            model: checked_model(model)?,
            id: None,
            started: false,
            terminal: false,
            parts: Vec::new(),
            buffered_from: None,
            awaiting_text: false,
            native_delta_pending: false,
            budget: PartBudget::default(),
            grounding: Grounding::default(),
            pending: Vec::new(),
            pending_bytes: 0,
            committed_calls: Vec::new(),
            committed_budget: PartBudget::default(),
            usage: UsageProjection::default(),
        })
    }

    /// Encode an event into complete `data:` frames, including their trailing blank lines.
    ///
    /// Terminal events append any remaining output and the finish reason. An
    /// authoritative response that contradicts a committed call or already-streamed
    /// content is a protocol error. Input deltas without a confirmed call are discarded.
    pub fn encode(&mut self, event: &LanguageStreamEvent) -> Result<Vec<Bytes>, Error> {
        if self.terminal {
            return Err(Error::protocol_violation(
                "Gemini SSE encoder received an event after its terminal event",
            ));
        }
        match event {
            LanguageStreamEvent::Started { id, .. } => {
                if self.started || self.id.is_some() {
                    return Err(Error::protocol_violation(
                        "Gemini SSE encoder received a late or duplicate start event",
                    ));
                }
                self.id = checked_response_id(id.as_deref())?;
                self.started = true;
            }
            LanguageStreamEvent::TextStart { .. } | LanguageStreamEvent::ReasoningStart { .. } => {
                self.awaiting_text = true;
                self.native_delta_pending = false;
            }
            LanguageStreamEvent::TextEnd { .. } | LanguageStreamEvent::ReasoningEnd { .. } => {
                self.awaiting_text = false;
                self.native_delta_pending = false;
            }
            LanguageStreamEvent::TextDelta { delta, .. } => return self.emit_text(delta, false),
            LanguageStreamEvent::ReasoningDelta { delta, .. } => {
                return self.emit_text(delta, true);
            }
            LanguageStreamEvent::Refusal {
                reason: Some(reason),
            } => {
                return self.emit_text(reason, false);
            }
            LanguageStreamEvent::ToolInputStart { id, name, owner } => {
                self.start_tool(id, name, owner)?;
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => self.tool_delta(id, delta)?,
            LanguageStreamEvent::ToolCall(call) => self.commit_call(call)?,
            LanguageStreamEvent::Citation(citation) => return self.emit_citation(citation),
            LanguageStreamEvent::ProviderOpaque(item) => {
                if let Some(part) = native_part(item)?
                    && part.get("functionCall").is_none()
                {
                    let has_text = text_content(part).is_some_and(|(text, _)| !text.is_empty());
                    if self.awaiting_text && has_text {
                        let frames = self.emit_part(part.clone())?;
                        self.native_delta_pending = true;
                        return Ok(frames);
                    }
                    if !self.emitted_companion(part) {
                        return self.emit_part(part.clone());
                    }
                }
            }
            LanguageStreamEvent::Usage(update) => self.usage.update(update)?,
            LanguageStreamEvent::Terminal(terminal) => return self.encode_terminal(terminal),
            _ => {}
        }
        Ok(Vec::new())
    }

    /// Whether a terminal event has been encoded.
    pub fn terminal_seen(&self) -> bool {
        self.terminal
    }

    /// Verify the upstream stream supplied a terminal event before clean EOF.
    pub fn finish(&self) -> Result<(), Error> {
        if self.terminal_seen() {
            Ok(())
        } else {
            Err(Error::unexpected_eof())
        }
    }

    fn emit_text(&mut self, text: &str, thought: bool) -> Result<Vec<Bytes>, Error> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        self.awaiting_text = false;
        if std::mem::take(&mut self.native_delta_pending)
            && self.parts.last().and_then(text_content) == Some((text, thought))
        {
            return Ok(Vec::new());
        }
        check_size(text.len(), MAX_PROVIDER_METADATA_BYTES)?;
        self.emit_part(text_part(text, thought))
    }

    fn emit_part(&mut self, part: Value) -> Result<Vec<Bytes>, Error> {
        let mut budget = self.budget;
        let merge = budget.record(&part)?;
        budget.check_combined(self.committed_budget)?;
        let frame = if self.buffered_from.is_none() {
            let id = self.id.clone().unwrap_or_else(generate_response_id);
            let frame = self.part_frame(&id, part.clone())?;
            self.id = Some(id);
            Some(frame)
        } else {
            None
        };
        if merge {
            let previous = self.parts.last_mut().and_then(|part| part.get_mut("text"));
            match (previous, part.get("text").and_then(Value::as_str)) {
                (Some(Value::String(previous)), Some(text)) => previous.push_str(text),
                _ => {
                    return Err(Error::new(
                        ErrorKind::Internal,
                        "Gemini SSE text state is invalid",
                    ));
                }
            }
        } else {
            self.parts.push(part);
        }
        self.budget = budget;
        Ok(frame.into_iter().collect())
    }

    fn emit_citation(&mut self, citation: &Citation) -> Result<Vec<Bytes>, Error> {
        let Some(chunk) = grounding_chunk(citation) else {
            return Ok(Vec::new());
        };
        if self.grounding.contains(&chunk) {
            return Ok(Vec::new());
        }
        let id = self.id.clone().unwrap_or_else(generate_response_id);
        let frame = data_frame(payload(
            &self.model,
            &id,
            Vec::new(),
            vec![chunk.clone()],
            None,
            UsageProjection::default(),
        ))?;
        self.grounding.push(chunk)?;
        self.id = Some(id);
        Ok(vec![frame])
    }

    fn start_tool(&mut self, id: &str, name: &str, owner: &ExecutionOwner) -> Result<(), Error> {
        if !matches!(owner, ExecutionOwner::Local) {
            return Err(Error::unsupported(
                "Gemini SSE function calls require local execution",
            ));
        }
        if self.pending.iter().any(|call| call.id == id) || self.committed_call(id).is_some() {
            return Err(duplicate_call());
        }
        if self.pending.len() == MAX_PARTS_PER_CONTENT {
            return Err(output_limit());
        }
        ToolCall::local(id, name, json!({})).map_err(|source| {
            Error::protocol_violation("Gemini SSE function call identity is invalid")
                .with_source(source)
        })?;
        self.pending.push(PendingCall {
            id: id.into(),
            name: name.into(),
            input: String::new(),
        });
        Ok(())
    }

    fn tool_delta(&mut self, id: &str, delta: &str) -> Result<(), Error> {
        let call = self
            .pending
            .iter_mut()
            .find(|call| call.id == id)
            .ok_or_else(|| {
                Error::protocol_violation("Gemini SSE tool input delta has no pending call")
            })?;
        check_size(
            call.input.len() + delta.len(),
            DEFAULT_TOOL_INPUT_BYTE_LIMIT,
        )?;
        check_size(self.pending_bytes + delta.len(), MAX_BUFFERED_TOOL_BYTES)?;
        call.input.push_str(delta);
        self.pending_bytes += delta.len();
        Ok(())
    }

    fn committed_call(&self, id: &str) -> Option<&Value> {
        self.committed_calls
            .iter()
            .find(|part| call_id(part) == Some(id))
    }

    fn emitted_companion(&self, part: &Value) -> bool {
        self.parts
            .last()
            .is_some_and(|last| match (text_content(last), text_content(part)) {
                (Some((observed, observed_thought)), Some((text, thought))) if !text.is_empty() => {
                    observed_thought == thought && observed.ends_with(text)
                }
                _ => is_companion(last, part),
            })
    }

    fn commit_call(&mut self, call: &ToolCall) -> Result<(), Error> {
        if self.committed_call(call.id()).is_some() {
            return Err(duplicate_call());
        }
        let pending = self
            .pending
            .iter()
            .position(|pending| pending.id == call.id());
        let part = function_part(call)?;
        if let Some(index) = pending {
            self.pending[index].check_completion(&part, false)?;
        }
        let mut budget = self.committed_budget;
        budget.record(&part)?;
        budget.check_combined(self.budget)?;
        self.committed_budget = budget;
        self.committed_calls.push(part);
        self.buffered_from
            .get_or_insert((self.parts.len(), self.budget));
        self.budget.previous_text = None;
        if let Some(index) = pending {
            self.pending_bytes -= self.pending.remove(index).input.len();
        }
        Ok(())
    }

    fn encode_terminal(&mut self, terminal: &StreamTerminal) -> Result<Vec<Bytes>, Error> {
        let frames = match terminal {
            StreamTerminal::Completed { response } => self.completed(response)?,
            StreamTerminal::Failed { error, .. } => vec![failure_frame(error.kind())?],
            StreamTerminal::Cancelled { .. } => vec![failure_frame(ErrorKind::Cancelled)?],
            _ => {
                return Err(Error::unsupported(
                    "Gemini SSE terminal outcome is unsupported",
                ));
            }
        };
        self.terminal = true;
        self.pending.clear();
        self.committed_calls.clear();
        Ok(frames)
    }

    fn completed(&self, response: &LanguageResponse) -> Result<Vec<Bytes>, Error> {
        let id = self
            .id
            .clone()
            .or(checked_response_id(response.id())?)
            .unwrap_or_else(generate_response_id);
        let Output { parts, grounding } = project_output(response, true)?;
        let (sent_count, mut budget) = self
            .buffered_from
            .unwrap_or((self.parts.len(), self.budget));
        let mut sent = SentParts::new(&self.parts[..sent_count]);
        let mut observed = self.buffered_from.map(|_| SentParts::new(&self.parts));
        let mut frames = Vec::new();
        let mut matched_calls = 0;
        for part in parts {
            if let Some(id) = call_id(&part) {
                if let Some(call) = self.committed_call(id) {
                    if !is_companion(call, &part) {
                        return Err(terminal_mismatch());
                    }
                    matched_calls += 1;
                }
                if let Some(pending) = self.pending.iter().find(|pending| pending.id == id) {
                    pending.check_completion(&part, true)?;
                }
            }
            if let Some(observed) = &mut observed {
                observed.remaining(part.clone())?;
            }
            if let Some(part) = sent.remaining(part)? {
                budget.record(&part)?;
                frames.push(self.part_frame(&id, part)?);
            }
        }
        sent.finish()?;
        if let Some(observed) = observed {
            observed.finish()?;
        }
        if matched_calls != self.committed_calls.len() {
            return Err(terminal_mismatch());
        }
        let mut observed = self.grounding.clone();
        let mut chunks = Vec::new();
        for chunk in grounding.chunks {
            if !observed.contains(&chunk) {
                observed.push(chunk.clone())?;
                chunks.push(chunk);
            }
        }
        frames.push(data_frame(payload(
            &self.model,
            &id,
            Vec::new(),
            chunks,
            Some(finish_reason(response.termination())),
            self.usage.with_terminal(response.usage())?,
        ))?);
        Ok(frames)
    }

    fn part_frame(&self, id: &str, part: Value) -> Result<Bytes, Error> {
        data_frame(payload(
            &self.model,
            id,
            vec![part],
            Vec::new(),
            None,
            UsageProjection::default(),
        ))
    }
}

#[derive(Default)]
struct Output {
    parts: Vec<Value>,
    grounding: Grounding,
}

fn project_output(
    response: &LanguageResponse,
    require_canonical_calls: bool,
) -> Result<Output, Error> {
    let mut output = Output::default();
    let mut budget = PartBudget::default();
    let mut calls = HashSet::new();
    let mut content = response.content().iter().peekable();
    while let Some(part) = content.next() {
        let wire = match part {
            ContentPart::Text { text } | ContentPart::Refusal { reason: Some(text) } => {
                check_size(text.len(), MAX_RESPONSE_BODY_BYTES)?;
                text_part(text, false)
            }
            ContentPart::Reasoning { text } => {
                check_size(text.len(), MAX_RESPONSE_BODY_BYTES)?;
                text_part(text, true)
            }
            ContentPart::ToolCall(call) => function_part(call)?,
            ContentPart::Media(media) => encode_media(media, &mut InlineMedia::Base64)?,
            ContentPart::Citation(citation) => {
                if let Some(chunk) = grounding_chunk(citation)
                    && !output.grounding.contains(&chunk)
                {
                    output.grounding.push(chunk)?;
                }
                continue;
            }
            ContentPart::ProviderOpaque(item) => match native_part(item)? {
                Some(part) if !require_canonical_calls || part.get("functionCall").is_none() => {
                    part.clone()
                }
                _ => continue,
            },
            _ => continue,
        };
        let wire = if let Some(ContentPart::ProviderOpaque(item)) = content.peek()
            && let Some(native) = native_part(item)?
            && is_companion(&wire, native)
        {
            content.next();
            let mut native = native.clone();
            if let Some(call) = native
                .get_mut("functionCall")
                .and_then(Value::as_object_mut)
            {
                call.insert("id".into(), wire["functionCall"]["id"].clone());
                call.insert("args".into(), wire["functionCall"]["args"].clone());
            }
            native
        } else {
            wire
        };
        if let Some(id) = call_id(&wire)
            && !calls.insert(id.to_owned())
        {
            return Err(duplicate_call());
        }
        if compatible_text_part(&wire)
            && let Some((mut text, thought)) = text_content(&wire)
            && json_size(&wire)? > MAX_PROVIDER_METADATA_BYTES
        {
            while !text.is_empty() {
                let (chunk, rest) = text.split_at(wire_text_prefix(text));
                let chunk = text_part(chunk, thought);
                budget.record(&chunk)?;
                check_size(output.parts.len() + 1, MAX_PARTS_PER_CONTENT)?;
                output.parts.push(chunk);
                text = rest;
            }
        } else {
            budget.record(&wire)?;
            check_size(output.parts.len() + 1, MAX_PARTS_PER_CONTENT)?;
            output.parts.push(wire);
        }
    }
    Ok(output)
}

fn wire_text_prefix(text: &str) -> usize {
    // Reserve space for the JSON part wrapper and for separators between parts.
    let mut remaining = MAX_PROVIDER_METADATA_BYTES - 32;
    for (index, byte) in text.bytes().enumerate() {
        let bytes = match byte {
            b'"' | b'\\' | b'\t' | b'\n' | b'\r' | 8 | 12 => 2,
            0..=31 => 6,
            _ => 1,
        };
        if bytes > remaining {
            return text.floor_char_boundary(index);
        }
        remaining -= bytes;
    }
    text.len()
}

fn native_part(item: &OpaqueProviderItem) -> Result<Option<&Value>, Error> {
    let origin = item.provenance();
    if item.kind() != GENERATE_CONTENT_PART_KIND
        || origin.protocol().as_str() != "gemini-generate-content"
        || !matches!(
            origin.provider().as_str(),
            "google" | "google-vertex-gemini"
        )
    {
        return Ok(None);
    }
    if !item.data().is_object() {
        return Err(Error::protocol_violation(
            "Gemini native response part is malformed",
        ));
    }
    checked_part_size(item.data())?;
    project_response_part(
        item.data(),
        origin.scope(),
        origin.model(),
        Some("gemini"),
        0,
        0,
        &mut Vec::new(),
        &mut Vec::new(),
    )?;
    Ok(Some(item.data()))
}

fn is_companion(portable: &Value, native: &Value) -> bool {
    if is_code_part(native) {
        return false;
    }
    if let Some(call) = native.get("functionCall") {
        return portable.get("functionCall").is_some_and(|portable| {
            call.get("id")
                .is_none_or(|id| Some(id) == portable.get("id"))
                && call.get("name") == portable.get("name")
                && call.get("args").map_or_else(
                    || {
                        portable
                            .get("args")
                            .and_then(Value::as_object)
                            .is_some_and(Map::is_empty)
                    },
                    |args| Some(args) == portable.get("args"),
                )
        });
    }
    if let Some((text, thought)) = text_content(portable) {
        return text_content(native) == Some((text, thought));
    }
    if (portable.get("inlineData").is_some() || portable.get("fileData").is_some())
        && (native.get("inlineData").is_some() || native.get("fileData").is_some())
    {
        return decode_media(portable)
            .is_ok_and(|media| decode_media(native).is_ok_and(|native| media == native));
    }
    false
}

fn text_part(text: &str, thought: bool) -> Value {
    if thought {
        json!({"text": text, "thought": true})
    } else {
        json!({"text": text})
    }
}

fn text_content(part: &Value) -> Option<(&str, bool)> {
    if is_code_part(part) {
        return None;
    }
    let text = part.get("text")?.as_str()?;
    Some((
        text,
        part.get("thought").and_then(Value::as_bool) == Some(true),
    ))
}

fn function_part(call: &ToolCall) -> Result<Value, Error> {
    if !call.arguments().is_object() {
        return Err(Error::unsupported(
            "Gemini function-call arguments require a JSON object",
        ));
    }
    if call.id().trim().is_empty() {
        return Err(Error::protocol_violation(
            "Gemini function call ID is invalid",
        ));
    }
    if !bounded_depth(call.arguments(), MAX_PROJECTED_PART_DEPTH - 2) {
        return Err(output_limit());
    }
    Ok(json!({"functionCall": {"id": call.id(), "name": call.name(), "args": call.arguments()}}))
}

fn call_id(part: &Value) -> Option<&str> {
    part.get("functionCall")?.get("id")?.as_str()
}

struct PendingCall {
    id: String,
    name: String,
    input: String,
}

impl PendingCall {
    fn arguments(&self) -> Result<Map<String, Value>, serde_json::Error> {
        serde_json::from_str(&self.input)
    }

    fn check_completion(&self, part: &Value, allow_truncated: bool) -> Result<(), Error> {
        let call = &part["functionCall"];
        let mismatch =
            || Error::protocol_violation("Gemini function call disagrees with its buffered input");
        if call["name"].as_str() != Some(&self.name) {
            return Err(mismatch());
        }
        if self.input.is_empty() {
            return Ok(());
        }
        match self.arguments() {
            Ok(args) if call["args"].as_object() == Some(&args) => Ok(()),
            Ok(_) => Err(mismatch()),
            Err(source) if allow_truncated && source.is_eof() => Ok(()),
            Err(source) => Err(invalid_tool_arguments(source)),
        }
    }
}

fn invalid_tool_arguments(source: serde_json::Error) -> Error {
    Error::protocol_violation("Gemini buffered function input is not a JSON object")
        .with_source(source)
}

struct SentParts<'a> {
    text: VecDeque<&'a str>,
    reasoning: VecDeque<&'a str>,
    other: Vec<&'a Value>,
}

impl<'a> SentParts<'a> {
    fn new(parts: &'a [Value]) -> Self {
        let mut sent = Self {
            text: VecDeque::new(),
            reasoning: VecDeque::new(),
            other: Vec::new(),
        };
        for part in parts {
            match text_content(part) {
                Some(("", _)) if compatible_text_part(part) => {}
                Some(("", _)) => sent.other.push(part),
                Some((text, thought)) => {
                    if thought {
                        sent.reasoning.push_back(text);
                    } else {
                        sent.text.push_back(text);
                    }
                    if !compatible_text_part(part) {
                        sent.other.push(part);
                    }
                }
                None => sent.other.push(part),
            }
        }
        sent
    }

    fn remaining(&mut self, mut part: Value) -> Result<Option<Value>, Error> {
        if let Some((text, thought)) = text_content(&part)
            && !text.is_empty()
        {
            let sent = if thought {
                &mut self.reasoning
            } else {
                &mut self.text
            };
            let suffix = consume_prefix(sent, text)?;
            if suffix.is_empty() && (compatible_text_part(&part) || self.consume_exact(&part)) {
                return Ok(None);
            }
            if suffix.len() != text.len() {
                // A signature received after its text can travel on an empty text part.
                part["text"] = Value::from(suffix);
            }
            return Ok(Some(part));
        }

        Ok((!self.consume_exact(&part)).then_some(part))
    }

    fn consume_exact(&mut self, part: &Value) -> bool {
        if let Some(index) = self.other.iter().position(|other| *other == part) {
            self.other.swap_remove(index);
            true
        } else {
            false
        }
    }

    fn finish(self) -> Result<(), Error> {
        if self.text.is_empty() && self.reasoning.is_empty() && self.other.is_empty() {
            Ok(())
        } else {
            Err(terminal_mismatch())
        }
    }
}

fn consume_prefix<'text>(
    sent: &mut VecDeque<&str>,
    mut text: &'text str,
) -> Result<&'text str, Error> {
    while let Some(observed) = sent.pop_front() {
        if let Some(suffix) = text.strip_prefix(observed) {
            text = suffix;
        } else if let Some(rest) = observed.strip_prefix(text) {
            sent.push_front(rest);
            return Ok("");
        } else {
            return Err(terminal_mismatch());
        }
    }
    Ok(text)
}

#[derive(Clone, Copy, Default)]
struct PartBudget {
    count: usize,
    bytes: usize,
    previous_text: Option<bool>,
}

impl PartBudget {
    fn check_combined(self, other: Self) -> Result<(), Error> {
        check_size(self.count + other.count, MAX_PARTS_PER_CONTENT)?;
        check_size(self.bytes + other.bytes, MAX_RESPONSE_BODY_BYTES)
    }

    fn record(&mut self, part: &Value) -> Result<bool, Error> {
        let part_bytes = checked_part_size(part)?;
        let plain = text_content(part).filter(|_| compatible_text_part(part));
        if let Some((text, thought)) = plain
            && self.previous_text == Some(thought)
        {
            let added = json_size(&text)? - 2;
            check_size(self.bytes + added, MAX_RESPONSE_BODY_BYTES)?;
            self.bytes += added;
            return Ok(true);
        }
        check_size(self.count + 1, MAX_PARTS_PER_CONTENT)?;
        check_size(self.bytes + part_bytes, MAX_RESPONSE_BODY_BYTES)?;
        self.count += 1;
        self.bytes += part_bytes;
        self.previous_text = plain.map(|(_, thought)| thought);
        Ok(false)
    }
}

#[derive(Clone, Default)]
struct Grounding {
    chunks: Vec<Value>,
    bytes: usize,
}

impl Grounding {
    fn contains(&self, chunk: &Value) -> bool {
        self.chunks
            .iter()
            .any(|existing| existing["web"]["uri"] == chunk["web"]["uri"])
    }

    fn push(&mut self, chunk: Value) -> Result<(), Error> {
        let bytes = self.bytes + json_size(&chunk)? + 1;
        check_size(bytes + 128, MAX_PROVIDER_METADATA_BYTES)?;
        check_size(self.chunks.len() + 1, MAX_PARTS_PER_CONTENT)?;
        self.chunks.push(chunk);
        self.bytes = bytes;
        Ok(())
    }
}

fn grounding_chunk(citation: &Citation) -> Option<Value> {
    let uri = citation.url().filter(|uri| valid_grounding_uri(uri))?;
    let mut web = Map::from_iter([("uri".into(), Value::from(uri))]);
    if let Some(title) = citation
        .title
        .as_deref()
        .filter(|title| valid_bounded_text(title, MAX_METADATA_TEXT_BYTES))
    {
        web.insert("title".into(), Value::from(title));
    }
    Some(json!({"web": web}))
}

const USAGE_FIELDS: [&str; 6] = [
    "promptTokenCount",
    "candidatesTokenCount",
    "totalTokenCount",
    "cachedContentTokenCount",
    "thoughtsTokenCount",
    "toolUsePromptTokenCount",
];

type Modalities = BTreeMap<String, u64>;

#[derive(Clone, Default)]
struct UsageProjection {
    counts: [Option<u64>; USAGE_FIELDS.len()],
    prompt: Option<Modalities>,
    candidates: Option<Modalities>,
}

impl UsageProjection {
    fn from_usage(usage: &Usage) -> Result<Self, Error> {
        let text = usage.text_output_tokens().value();
        let audio = usage.audio_output_tokens.value();
        let prompt = usage_modalities(
            usage,
            "google.prompt_tokens_by_modality",
            None,
            usage.audio_input_tokens.value(),
        )?;
        let candidates = usage_modalities(usage, "google.output_tokens_by_modality", text, audio)?;
        let output = if candidates.is_some() {
            usage.output_tokens_opt()
        } else if let Some(text) = text {
            Some(text)
        } else if usage.reasoning_tokens_opt().is_none() {
            usage.output_tokens_opt()
        } else {
            None
        };
        Ok(Self {
            counts: [
                usage.input_tokens_opt(),
                output,
                usage.total_tokens_opt(),
                usage.cache_read_tokens_opt(),
                usage.reasoning_tokens_opt(),
                usage.orchestration_tokens.value(),
            ],
            prompt,
            candidates,
        })
    }

    fn update(&mut self, update: &UsageUpdate) -> Result<(), Error> {
        let mut next = self.clone();
        let incoming = Self::from_usage(update.usage())?;
        for (slot, count) in next.counts.iter_mut().zip(incoming.counts) {
            *slot = merge_usage_count(update.kind(), *slot, count)?;
        }
        merge_modalities(&mut next.prompt, incoming.prompt, update.kind())?;
        merge_modalities(&mut next.candidates, incoming.candidates, update.kind())?;
        *self = next;
        Ok(())
    }

    fn with_terminal(&self, usage: &Usage) -> Result<Self, Error> {
        let mut next = self.clone();
        let terminal = Self::from_usage(usage)?;
        for (slot, count) in next.counts.iter_mut().zip(terminal.counts) {
            *slot = count.or(*slot);
        }
        next.prompt = terminal.prompt.or(next.prompt);
        next.candidates = terminal.candidates.or(next.candidates);
        Ok(next)
    }

    fn into_fields(self) -> Map<String, Value> {
        let mut fields: Map<String, Value> = USAGE_FIELDS
            .into_iter()
            .zip(self.counts)
            .filter_map(|(name, count)| count.map(|count| (name.into(), Value::from(count))))
            .collect();
        for (name, modalities) in [
            ("promptTokensDetails", self.prompt),
            ("candidatesTokensDetails", self.candidates),
        ] {
            if let Some(modalities) = modalities {
                fields.insert(
                    name.into(),
                    Value::Array(modalities.into_iter().map(|(modality, count)| {
                        json!({"modality": modality, "tokenCount": count})
                    }).collect()),
                );
            }
        }
        fields
    }
}

fn usage_modalities(
    usage: &Usage,
    key: &str,
    text: Option<u64>,
    audio: Option<u64>,
) -> Result<Option<Modalities>, Error> {
    let details = usage
        .provider
        .get(key)
        .filter(|value| {
            value
                .as_array()
                .is_some_and(|entries| entries.len() <= MAX_MODALITY_ENTRIES)
        })
        .and_then(|value| serde_json::from_value::<Vec<ModalityTokenCountWire>>(value.clone()).ok())
        .filter(|details| validate_modality_entries(Some(details)).is_ok());
    if details.is_none() && audio.is_none() {
        return Ok(None);
    }
    let mut counts = Modalities::new();
    for entry in details.into_iter().flatten() {
        let count = counts.entry(entry.modality).or_default();
        *count = count
            .checked_add(entry.token_count)
            .ok_or_else(usage_overflow)?;
    }
    for (modality, count) in [("TEXT", text), ("AUDIO", audio)] {
        if let Some(count) = count {
            counts.insert(modality.into(), count);
        }
    }
    check_size(counts.len(), MAX_MODALITY_ENTRIES)?;
    Ok(Some(counts))
}

fn merge_modalities(
    slot: &mut Option<Modalities>,
    incoming: Option<Modalities>,
    kind: UsageUpdateKind,
) -> Result<(), Error> {
    if let Some(incoming) = incoming {
        let current = slot.get_or_insert_with(Modalities::new);
        for (modality, count) in incoming {
            let merged = merge_usage_count(kind, current.get(&modality).copied(), Some(count))?;
            if let Some(merged) = merged {
                current.insert(modality, merged);
            }
        }
        check_size(current.len(), MAX_MODALITY_ENTRIES)?;
    }
    Ok(())
}

fn merge_usage_count(
    kind: UsageUpdateKind,
    current: Option<u64>,
    incoming: Option<u64>,
) -> Result<Option<u64>, Error> {
    match (kind, current, incoming) {
        (UsageUpdateKind::Snapshot, current, incoming) => Ok(current.max(incoming)),
        (UsageUpdateKind::Delta, Some(current), Some(incoming)) => Ok(Some(
            current.checked_add(incoming).ok_or_else(usage_overflow)?,
        )),
        (UsageUpdateKind::Delta, current, incoming) => Ok(incoming.or(current)),
        _ => Err(Error::unsupported("Gemini SSE usage update is unsupported")),
    }
}

fn usage_overflow() -> Error {
    Error::protocol_violation("Gemini SSE usage count overflowed")
}

fn finish_reason(termination: &LanguageTermination) -> &'static str {
    match termination {
        LanguageTermination::Completed(
            LanguageCompletionReason::Stop | LanguageCompletionReason::ToolCalls,
        ) => "STOP",
        LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens) => "MAX_TOKENS",
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
        | LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter) => "SAFETY",
        _ => "OTHER",
    }
}

fn payload(
    model: &ModelId,
    id: &str,
    parts: Vec<Value>,
    citations: Vec<Value>,
    finish: Option<&str>,
    usage: UsageProjection,
) -> Value {
    let mut candidate = json!({"index": 0, "content": {"role": "model", "parts": parts}});
    if !citations.is_empty() {
        candidate["groundingMetadata"] = json!({"groundingChunks": citations});
    }
    if let Some(finish) = finish {
        candidate["finishReason"] = Value::from(finish);
    }
    let mut body =
        json!({"modelVersion": model.as_str(), "responseId": id, "candidates": [candidate]});
    let usage = usage.into_fields();
    if !usage.is_empty() {
        body["usageMetadata"] = Value::Object(usage);
    }
    body
}

fn data_frame(value: Value) -> Result<Bytes, Error> {
    let mut bytes = b"data: ".to_vec();
    serde_json::to_writer(&mut bytes, &value).map_err(encoding_error)?;
    check_size(bytes.len() - b"data: ".len(), MAX_STREAM_FRAME_BYTES)?;
    bytes.extend_from_slice(b"\n\n");
    Ok(Bytes::from(bytes))
}

fn failure_frame(kind: ErrorKind) -> Result<Bytes, Error> {
    let (code, status) = match kind {
        ErrorKind::Cancelled => (499, "CANCELLED"),
        ErrorKind::InvalidInput => (400, "INVALID_ARGUMENT"),
        ErrorKind::Authentication => (401, "UNAUTHENTICATED"),
        ErrorKind::Authorization => (403, "PERMISSION_DENIED"),
        ErrorKind::RateLimited | ErrorKind::QuotaExceeded => (429, "RESOURCE_EXHAUSTED"),
        ErrorKind::Timeout => (504, "DEADLINE_EXCEEDED"),
        ErrorKind::Unavailable => (503, "UNAVAILABLE"),
        _ => (500, "INTERNAL"),
    };
    data_frame(
        json!({"error": {"code": code, "status": status, "message": "Upstream generation failed"}}),
    )
}

fn checked_model(model: &str) -> Result<ModelId, Error> {
    ModelId::new(model).map_err(|source| {
        Error::invalid_input("Gemini response model is invalid").with_source(source)
    })
}

fn checked_response_id(id: Option<&str>) -> Result<Option<String>, Error> {
    if id.is_some_and(|id| !valid_bounded_text(id, MAX_RESPONSE_ID_BYTES)) {
        return Err(Error::protocol_violation("Gemini response ID is invalid"));
    }
    Ok(id.map(str::to_owned))
}

fn generate_response_id() -> String {
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let sequence = NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed);
    format!("gemini-{:x}-{time:x}-{sequence:x}", std::process::id())
}

fn checked_part_size(part: &Value) -> Result<usize, Error> {
    if !bounded_depth(part, MAX_PROJECTED_PART_DEPTH) {
        return Err(output_limit());
    }
    let bytes = json_size(part)?;
    check_size(bytes, MAX_PROVIDER_METADATA_BYTES)?;
    Ok(bytes)
}

fn bounded_depth(value: &Value, remaining: usize) -> bool {
    match value {
        Value::Object(fields) => {
            remaining > 0
                && fields
                    .values()
                    .all(|value| bounded_depth(value, remaining - 1))
        }
        Value::Array(values) => {
            remaining > 0
                && values
                    .iter()
                    .all(|value| bounded_depth(value, remaining - 1))
        }
        _ => true,
    }
}

fn json_size(value: &impl Serialize) -> Result<usize, Error> {
    encoded_json_size(value).map_err(encoding_error)
}

fn encoding_error(source: serde_json::Error) -> Error {
    Error::new(
        ErrorKind::Internal,
        "Gemini response could not be encoded as JSON",
    )
    .with_source(source)
}

fn check_size(size: usize, max: usize) -> Result<(), Error> {
    if size > max {
        Err(output_limit())
    } else {
        Ok(())
    }
}

fn output_limit() -> Error {
    Error::new(
        ErrorKind::ResponseLimit,
        "Gemini response exceeded an encoder size limit",
    )
}

fn duplicate_call() -> Error {
    Error::protocol_violation("Gemini response repeated a function call ID")
}

fn terminal_mismatch() -> Error {
    Error::protocol_violation("Gemini terminal response disagrees with streamed content")
}

#[cfg(test)]
#[path = "sse_tests.rs"]
mod tests;
