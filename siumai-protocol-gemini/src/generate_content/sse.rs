use std::collections::{HashSet, VecDeque};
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
    GENERATE_CONTENT_PART_KIND, InlineMedia, MAX_METADATA_TEXT_BYTES, MAX_PARTS_PER_CONTENT,
    MAX_PROVIDER_METADATA_BYTES, MAX_RESPONSE_BODY_BYTES, MAX_RESPONSE_ID_BYTES,
    compatible_text_part, decode_media, encode_media, encoded_json_size, is_code_part,
    project_response_part, valid_bounded_text, valid_grounding_uri,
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
    let output = project_output(response)?;
    let value = payload(
        &model,
        &id,
        output.parts,
        output.grounding.chunks,
        Some(finish_reason(response.termination())),
        UsageProjection::from_usage(response.usage()),
    );
    check_size(json_size(&value)?, MAX_RESPONSE_BODY_BYTES)?;
    Ok(value)
}

/// Encodes one canonical language stream as Gemini Generate Content SSE frames.
///
/// Construct with the model name exposed on the downstream route. The response
/// ID stays fixed after the first frame. Gemini uses `ToolCall` as the complete
/// projection of buffered `ToolInputDelta` events and settles at clean EOF.
pub struct GenerateContentSseEncoder {
    model: ModelId,
    id: Option<String>,
    started: bool,
    terminal: bool,
    parts: Vec<Value>,
    budget: PartBudget,
    grounding: Grounding,
    pending: Vec<PendingCall>,
    pending_bytes: usize,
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
            budget: PartBudget::default(),
            grounding: Grounding::default(),
            pending: Vec::new(),
            pending_bytes: 0,
            usage: UsageProjection::default(),
        })
    }

    /// Encode an event into complete `data:` frames, including their trailing blank lines.
    ///
    /// Terminal events append any remaining output and the finish reason. An
    /// authoritative response that contradicts already-streamed content is a
    /// protocol error. Native metadata that accompanies an already-emitted
    /// portable part cannot be retroactively attached to that part.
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
            LanguageStreamEvent::ToolCall(call) => return self.emit_call(call),
            LanguageStreamEvent::Citation(citation) => return self.emit_citation(citation),
            LanguageStreamEvent::ProviderOpaque(item) => {
                if let Some(part) = native_part(item)?
                    && !self.emitted_companion(item, part)
                {
                    return self.emit_part(part.clone());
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
        check_size(text.len(), MAX_PROVIDER_METADATA_BYTES)?;
        self.emit_part(text_part(text, thought))
    }

    fn emit_part(&mut self, part: Value) -> Result<Vec<Bytes>, Error> {
        let mut budget = self.budget;
        let merge = budget.record(&part)?;
        let id = self.id.clone().unwrap_or_else(generate_response_id);
        let frame = data_frame(payload(
            &self.model,
            &id,
            vec![part.clone()],
            Vec::new(),
            None,
            UsageProjection::default(),
        ))?;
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
        self.id = Some(id);
        Ok(vec![frame])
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
        if self.pending.iter().any(|call| call.id == id) || self.sent_call(id) {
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

    fn sent_call(&self, id: &str) -> bool {
        self.parts.iter().any(|part| call_id(part) == Some(id))
    }

    fn emitted_companion(&self, item: &OpaqueProviderItem, part: &Value) -> bool {
        let related = item
            .relations()
            .iter()
            .find(|relation| relation.kind() == "call")
            .map(|relation| relation.target_id())
            .or_else(|| call_id(part));
        if let Some(id) = related
            && self
                .parts
                .iter()
                .any(|previous| call_id(previous) == Some(id) && is_companion(previous, part))
        {
            return true;
        }
        self.parts
            .last()
            .is_some_and(|last| match (text_content(last), text_content(part)) {
                (Some((observed, observed_thought)), Some((text, thought))) if !text.is_empty() => {
                    observed_thought == thought && observed.ends_with(text)
                }
                _ => is_companion(last, part),
            })
    }

    fn emit_call(&mut self, call: &ToolCall) -> Result<Vec<Bytes>, Error> {
        if self.sent_call(call.id()) {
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
        let frames = self.emit_part(part)?;
        if let Some(index) = pending {
            self.pending_bytes -= self.pending.remove(index).input.len();
        }
        Ok(frames)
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
        Ok(frames)
    }

    fn completed(&self, response: &LanguageResponse) -> Result<Vec<Bytes>, Error> {
        let id = self
            .id
            .clone()
            .or(checked_response_id(response.id())?)
            .unwrap_or_else(generate_response_id);
        let Output { parts, grounding } = project_output(response)?;
        let mut sent = SentParts::new(&self.parts);
        let mut budget = self.budget;
        let mut frames = Vec::new();
        let mut settled_calls = HashSet::new();
        for part in parts {
            if let Some(id) = call_id(&part) {
                if let Some(pending) = self.pending.iter().find(|pending| pending.id == id) {
                    pending.check_completion(&part, true)?;
                }
                settled_calls.insert(id.to_owned());
            }
            if let Some(part) = sent.remaining(part)? {
                self.append_final_part(&id, part, &mut budget, &mut frames)?;
            }
        }
        sent.finish()?;

        for pending in &self.pending {
            if settled_calls.contains(&pending.id) {
                continue;
            }
            let args = match pending.arguments() {
                Ok(args) => args,
                Err(source)
                    if source.is_eof() && finish_reason(response.termination()) != "STOP" =>
                {
                    continue;
                }
                Err(source) => return Err(invalid_tool_arguments(source)),
            };
            let part =
                json!({"functionCall": {"id": pending.id, "name": pending.name, "args": args}});
            self.append_final_part(&id, part, &mut budget, &mut frames)?;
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
            self.usage.with_terminal(response.usage()),
        ))?);
        Ok(frames)
    }

    fn append_final_part(
        &self,
        id: &str,
        part: Value,
        budget: &mut PartBudget,
        frames: &mut Vec<Bytes>,
    ) -> Result<(), Error> {
        budget.record(&part)?;
        frames.push(data_frame(payload(
            &self.model,
            id,
            vec![part],
            Vec::new(),
            None,
            UsageProjection::default(),
        ))?);
        Ok(())
    }
}

#[derive(Default)]
struct Output {
    parts: Vec<Value>,
    grounding: Grounding,
}

fn project_output(response: &LanguageResponse) -> Result<Output, Error> {
    let mut output = Output::default();
    let mut budget = PartBudget::default();
    let mut calls = HashSet::new();
    let mut content = response.content().iter().peekable();
    while let Some(part) = content.next() {
        let wire = match part {
            ContentPart::Text { text } | ContentPart::Refusal { reason: Some(text) } => {
                check_size(text.len(), MAX_PROVIDER_METADATA_BYTES)?;
                text_part(text, false)
            }
            ContentPart::Reasoning { text } => {
                check_size(text.len(), MAX_PROVIDER_METADATA_BYTES)?;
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
                Some(part) => part.clone(),
                None => continue,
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
        budget.record(&wire)?;
        check_size(output.parts.len() + 1, MAX_PARTS_PER_CONTENT)?;
        output.parts.push(wire);
    }
    Ok(output)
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
    if let Some((text, thought)) = text_content(portable) {
        return text_content(native) == Some((text, thought));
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
                Some((text, false)) => sent.text.push_back(text),
                Some((text, true)) => sent.reasoning.push_back(text),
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
            if suffix.is_empty() {
                return Ok(None);
            }
            if suffix.len() != text.len() {
                part = text_part(suffix, thought);
            }
            return Ok(Some(part));
        }

        let previous = match call_id(&part) {
            Some(id) => self
                .other
                .iter()
                .position(|other| call_id(other) == Some(id)),
            None => self.other.iter().position(|other| **other == part),
        };
        if let Some(index) = previous {
            let observed = self.other.swap_remove(index);
            if *observed != part && !is_companion(observed, &part) {
                return Err(terminal_mismatch());
            }
            return Ok(None);
        }
        Ok(Some(part))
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
    previous_text: Option<(bool, usize)>,
}

impl PartBudget {
    fn record(&mut self, part: &Value) -> Result<bool, Error> {
        let part_bytes = checked_part_size(part)?;
        let plain = text_content(part).filter(|_| compatible_text_part(part));
        if let Some((text, thought)) = plain
            && let Some((previous_thought, previous_bytes)) = self.previous_text
            && thought == previous_thought
        {
            let added = json_size(&text)? - 2;
            check_size(previous_bytes + added, MAX_PROVIDER_METADATA_BYTES)?;
            check_size(self.bytes + added, MAX_RESPONSE_BODY_BYTES)?;
            self.previous_text = Some((thought, previous_bytes + added));
            self.bytes += added;
            return Ok(true);
        }
        check_size(self.count + 1, MAX_PARTS_PER_CONTENT)?;
        check_size(self.bytes + part_bytes, MAX_RESPONSE_BODY_BYTES)?;
        self.count += 1;
        self.bytes += part_bytes;
        self.previous_text = plain.map(|(_, thought)| (thought, part_bytes));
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

const USAGE_FIELDS: [&str; 5] = [
    "promptTokenCount",
    "candidatesTokenCount",
    "totalTokenCount",
    "cachedContentTokenCount",
    "thoughtsTokenCount",
];

#[derive(Clone, Copy, Default)]
struct UsageProjection([Option<u64>; USAGE_FIELDS.len()]);

impl UsageProjection {
    fn from_usage(usage: &Usage) -> Self {
        Self([
            usage.input_tokens_opt(),
            usage.output_tokens_opt(),
            usage.total_tokens_opt(),
            usage.cache_read_tokens_opt(),
            usage.reasoning_tokens_opt(),
        ])
    }

    fn update(&mut self, update: &UsageUpdate) -> Result<(), Error> {
        let mut next = *self;
        for (slot, count) in next.0.iter_mut().zip(Self::from_usage(update.usage()).0) {
            *slot = match (update.kind(), *slot, count) {
                (UsageUpdateKind::Snapshot, current, count) => current.max(count),
                (UsageUpdateKind::Delta, Some(current), Some(count)) => {
                    Some(current.checked_add(count).ok_or_else(|| {
                        Error::protocol_violation("Gemini SSE usage count overflowed")
                    })?)
                }
                (UsageUpdateKind::Delta, current, count) => count.or(current),
                _ => return Err(Error::unsupported("Gemini SSE usage update is unsupported")),
            };
        }
        *self = next;
        Ok(())
    }

    fn with_terminal(mut self, usage: &Usage) -> Self {
        for (slot, count) in self.0.iter_mut().zip(Self::from_usage(usage).0) {
            *slot = count.or(*slot);
        }
        self
    }

    fn into_fields(self) -> Map<String, Value> {
        USAGE_FIELDS
            .into_iter()
            .zip(self.0)
            .filter_map(|(name, count)| count.map(|count| (name.into(), Value::from(count))))
            .collect()
    }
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
