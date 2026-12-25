//! Outbound OpenAI Chat Completions SSE encoding.
//!
//! This module projects canonical [`LanguageStreamEvent`] values onto the Chat Completions wire
//! format. It owns no transport, provider, endpoint, credential, or inbound-decoding behavior.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use bytes::Bytes;
use serde_json::{Map, Value};
use siumai_core::{
    Citation, ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageResponse, LanguageStreamEvent, LanguageTermination,
    StreamTerminal, ToolCall, Usage, UsageUpdate, UsageUpdateKind,
};

use super::response::output_token_limit_reached;
use crate::bounds::is_http_url;
use crate::openai_error::SanitizedJsonError;
use crate::outbound::{
    MAX_OUTPUT_BYTES, MAX_TOOL_CALLS, charge_bytes, generated_identity, json_size,
    serialize_tool_arguments, sse_frame,
};
use crate::usage::merge_observed_count;

const MAX_RESPONSE_ID_BYTES: usize = 512;
const MAX_TEXT_PART_ID_BYTES: usize = 512;
const MAX_TEXT_DELTA_BYTES: usize = 1024 * 1024;
const MAX_REFUSAL_BYTES: usize = 64 * 1024;
const MAX_TOOL_CALL_ID_BYTES: usize = 512;
const MAX_TOOL_NAME_BYTES: usize = 128;
const MAX_TOOL_ARGUMENT_BYTES: usize = 1024 * 1024;
const MAX_TOTAL_TOOL_ARGUMENT_BYTES: usize = 8 * 1024 * 1024;
const MAX_TERMINAL_DELTA_BYTES: usize = 8 * 1024 * 1024;
const MAX_CITATIONS: usize = 128;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum EncoderLifecycle {
    #[default]
    Fresh,
    Started,
    Terminal,
}

#[derive(Debug)]
struct ToolCallState {
    index: u32,
    name: String,
    arguments: String,
    completed: bool,
}

impl ToolCallState {
    fn validate_completion(&self, call: &ToolCall) -> Result<(), Error> {
        if self.name != call.name() {
            return Err(protocol_violation(
                "Chat Completions tool name changed during streaming",
            ));
        }
        if !self.arguments.is_empty() {
            let streamed_arguments =
                serde_json::from_str::<Value>(&self.arguments).map_err(|source| {
                    Error::new(
                        ErrorKind::ProtocolViolation,
                        "streamed Chat Completions tool arguments did not form complete JSON",
                    )
                    .with_source(SanitizedJsonError::from(source))
                })?;
            if &streamed_arguments != call.arguments() {
                return Err(protocol_violation(
                    "streamed Chat Completions tool arguments changed at completion",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct UsageProjection {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    prompt_audio_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    completion_audio_tokens: Option<u64>,
}

impl UsageProjection {
    fn from_usage(usage: &Usage) -> Self {
        Self {
            prompt_tokens: usage.input_tokens.value(),
            completion_tokens: usage.output_tokens.value(),
            total_tokens: usage.total_tokens.value(),
            cached_tokens: usage.cache_read_tokens.value(),
            prompt_audio_tokens: usage.audio_input_tokens.value(),
            reasoning_tokens: usage.reasoning_tokens.value(),
            completion_audio_tokens: usage.audio_output_tokens.value(),
        }
    }

    fn is_empty(self) -> bool {
        self.prompt_tokens.is_none()
            && self.completion_tokens.is_none()
            && self.total_tokens.is_none()
            && self.cached_tokens.is_none()
            && self.prompt_audio_tokens.is_none()
            && self.reasoning_tokens.is_none()
            && self.completion_audio_tokens.is_none()
    }

    fn merge(self, incoming: &Usage, kind: UsageUpdateKind) -> Self {
        let incoming = Self::from_usage(incoming);
        let merge = |current, incoming| merge_observed_count(current, incoming, kind);
        Self {
            prompt_tokens: merge(self.prompt_tokens, incoming.prompt_tokens),
            completion_tokens: merge(self.completion_tokens, incoming.completion_tokens),
            total_tokens: merge(self.total_tokens, incoming.total_tokens),
            cached_tokens: merge(self.cached_tokens, incoming.cached_tokens),
            prompt_audio_tokens: merge(self.prompt_audio_tokens, incoming.prompt_audio_tokens),
            reasoning_tokens: merge(self.reasoning_tokens, incoming.reasoning_tokens),
            completion_audio_tokens: merge(
                self.completion_audio_tokens,
                incoming.completion_audio_tokens,
            ),
        }
    }

    fn into_value(self) -> Value {
        let mut usage = Map::new();
        insert_optional_u64(&mut usage, "prompt_tokens", self.prompt_tokens);
        insert_optional_u64(&mut usage, "completion_tokens", self.completion_tokens);
        insert_optional_u64(&mut usage, "total_tokens", self.total_tokens);

        let mut prompt_details = Map::new();
        insert_optional_u64(&mut prompt_details, "cached_tokens", self.cached_tokens);
        insert_optional_u64(
            &mut prompt_details,
            "audio_tokens",
            self.prompt_audio_tokens,
        );
        if !prompt_details.is_empty() {
            usage.insert(
                "prompt_tokens_details".to_string(),
                Value::Object(prompt_details),
            );
        }

        let mut completion_details = Map::new();
        insert_optional_u64(
            &mut completion_details,
            "reasoning_tokens",
            self.reasoning_tokens,
        );
        insert_optional_u64(
            &mut completion_details,
            "audio_tokens",
            self.completion_audio_tokens,
        );
        if !completion_details.is_empty() {
            usage.insert(
                "completion_tokens_details".to_string(),
                Value::Object(completion_details),
            );
        }

        Value::Object(usage)
    }
}

/// Stateful encoder for one outbound OpenAI Chat Completions SSE stream.
///
/// The encoder is intentionally mutable and non-cloneable: one value owns one stream lifecycle.
/// A fresh encoder must be constructed for each independent response. The encoder never infers a
/// successful terminal from EOF; callers must provide exactly one canonical terminal event.
pub struct ChatCompletionsSseEncoder {
    lifecycle: EncoderLifecycle,
    response_id: Option<String>,
    fallback_id: String,
    created: u64,
    model: Option<String>,
    active_text_id: Option<String>,
    active_reasoning_id: Option<String>,
    text: String,
    reasoning: String,
    refusal: String,
    emitted_refusal: bool,
    tool_calls: BTreeMap<String, ToolCallState>,
    total_tool_argument_bytes: usize,
    emitted_citations: Vec<Value>,
    include_usage: bool,
    usage: UsageProjection,
}

impl fmt::Debug for ChatCompletionsSseEncoder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ChatCompletionsSseEncoder")
            .field("lifecycle", &self.lifecycle)
            .field("include_usage", &self.include_usage)
            .field("tool_calls", &self.tool_calls.len())
            .finish_non_exhaustive()
    }
}

impl Default for ChatCompletionsSseEncoder {
    fn default() -> Self {
        let (fallback_id, created) = generated_identity("chatcmpl-");
        Self {
            lifecycle: EncoderLifecycle::Fresh,
            response_id: None,
            fallback_id,
            created,
            model: None,
            active_text_id: None,
            active_reasoning_id: None,
            text: String::new(),
            reasoning: String::new(),
            refusal: String::new(),
            emitted_refusal: false,
            tool_calls: BTreeMap::new(),
            total_tool_argument_bytes: 0,
            emitted_citations: Vec::new(),
            include_usage: true,
            usage: UsageProjection::default(),
        }
    }
}

impl ChatCompletionsSseEncoder {
    /// Construct an encoder for one logical response stream.
    pub fn new() -> Self {
        Self::default()
    }

    /// Control whether usage SSE chunks are emitted (defaults to `true`).
    ///
    /// Server integrations can pass an inbound request's `include_usage` flag here.
    pub fn with_include_usage(mut self, include_usage: bool) -> Self {
        self.include_usage = include_usage;
        self
    }

    /// Return whether this encoder emits usage SSE chunks.
    pub const fn include_usage(&self) -> bool {
        self.include_usage
    }

    /// Encode one canonical stream event into zero or more complete SSE frames.
    ///
    /// Each returned [`Bytes`] value contains exactly one `data:` frame, including its trailing
    /// blank line. A terminal event can emit pending content and usage alongside its finish
    /// frame and ends with exactly one `[DONE]` frame. Later events are rejected.
    pub fn encode(&mut self, event: &LanguageStreamEvent) -> Result<Vec<Bytes>, Error> {
        if self.lifecycle == EncoderLifecycle::Terminal {
            return Err(protocol_violation(
                "Chat Completions encoder received an event after its terminal event",
            ));
        }

        match event {
            LanguageStreamEvent::Started { id, model } => {
                self.encode_started(id.as_deref(), model.as_ref().map(|model| model.as_str()))
            }
            LanguageStreamEvent::ProviderOpaque(_) => Ok(Vec::new()),
            _ if self.lifecycle == EncoderLifecycle::Fresh => Err(protocol_violation(
                "Chat Completions encoder requires Started as its first event",
            )),
            LanguageStreamEvent::TextStart { id } => self.encode_text_start(id),
            LanguageStreamEvent::TextDelta { id, delta } => self.encode_text_delta(id, delta),
            LanguageStreamEvent::TextEnd { id } => self.encode_text_end(id),
            LanguageStreamEvent::ToolInputStart { id, name, owner } => {
                self.encode_tool_input_start(id, name, owner)
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => {
                self.encode_tool_input_delta(id, delta)
            }
            LanguageStreamEvent::ToolCall(call) => self.encode_tool_call(call),
            LanguageStreamEvent::Refusal { reason } => self.encode_refusal(reason.as_deref()),
            LanguageStreamEvent::Usage(usage) => self.encode_usage(usage),
            LanguageStreamEvent::Terminal(terminal) => self.encode_terminal(terminal),
            LanguageStreamEvent::ReasoningStart { id } => self.encode_reasoning_start(id),
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                self.encode_reasoning_delta(id, delta)
            }
            LanguageStreamEvent::ReasoningEnd { id } => self.encode_reasoning_end(id),
            LanguageStreamEvent::ToolResult(_) => Err(unsupported_projection(
                "tool result events are not assistant Chat Completions output",
            )),
            LanguageStreamEvent::Citation(citation) => self.encode_citation(citation),
            LanguageStreamEvent::ProviderDeferred { .. } => Err(unsupported_projection(
                "provider-owned stream state cannot be projected into Chat Completions SSE",
            )),
            _ => Err(unsupported_projection(
                "the canonical stream event has no audited Chat Completions projection",
            )),
        }
    }

    /// Whether this encoder has emitted its unique terminal marker.
    pub fn terminal_seen(&self) -> bool {
        self.lifecycle == EncoderLifecycle::Terminal
    }

    /// Validate that the upstream canonical stream ended with its required terminal event.
    ///
    /// This method never emits or synthesizes a successful terminal. Integrations should call it
    /// when the upstream stream reaches clean EOF.
    pub fn finish(&self) -> Result<(), Error> {
        if self.terminal_seen() {
            Ok(())
        } else {
            Err(Error::unexpected_eof())
        }
    }

    fn encode_started(
        &mut self,
        response_id: Option<&str>,
        model: Option<&str>,
    ) -> Result<Vec<Bytes>, Error> {
        if self.lifecycle != EncoderLifecycle::Fresh {
            return Err(protocol_violation(
                "Chat Completions encoder received more than one Started event",
            ));
        }
        if let Some(response_id) = response_id {
            validate_identifier(
                response_id,
                MAX_RESPONSE_ID_BYTES,
                "Chat Completions response ID",
            )?;
        }

        let frame = data_frame(&chunk_payload(
            response_id.unwrap_or(&self.fallback_id),
            self.created,
            model,
            serde_json::json!([{
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": Value::Null,
            }]),
            None,
        ))?;

        self.response_id = response_id.map(ToOwned::to_owned);
        self.model = model.map(ToOwned::to_owned);
        self.lifecycle = EncoderLifecycle::Started;
        Ok(vec![frame])
    }

    fn encode_text_start(&mut self, id: &str) -> Result<Vec<Bytes>, Error> {
        validate_identifier(id, MAX_TEXT_PART_ID_BYTES, "canonical text part ID")?;
        if self.active_text_id.is_some() {
            return Err(protocol_violation(
                "Chat Completions encoder received overlapping text parts",
            ));
        }
        self.active_text_id = Some(id.to_string());
        Ok(Vec::new())
    }

    fn encode_text_delta(&mut self, id: &str, delta: &str) -> Result<Vec<Bytes>, Error> {
        if self.active_text_id.as_deref() != Some(id) {
            return Err(protocol_violation(
                "Chat Completions encoder received a text delta outside its matching text part",
            ));
        }
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        self.check_content_bytes(delta.len())?;
        let frame = self.text_frame(self.model.as_deref(), delta)?;
        self.text.push_str(delta);
        Ok(vec![frame])
    }

    fn text_frame(&self, model: Option<&str>, text: &str) -> Result<Bytes, Error> {
        if text.len() > MAX_TEXT_DELTA_BYTES {
            return Err(response_limit(
                "Chat Completions text delta exceeded the encoder byte limit",
            ));
        }
        self.delta_frame(model, serde_json::json!({"content": text}))
    }

    fn encode_text_end(&mut self, id: &str) -> Result<Vec<Bytes>, Error> {
        if self.active_text_id.as_deref() != Some(id) {
            return Err(protocol_violation(
                "Chat Completions encoder received a text end outside its matching text part",
            ));
        }
        self.active_text_id = None;
        Ok(Vec::new())
    }

    fn encode_reasoning_start(&mut self, id: &str) -> Result<Vec<Bytes>, Error> {
        validate_identifier(id, MAX_TEXT_PART_ID_BYTES, "canonical text part ID")?;
        if self.active_reasoning_id.is_some() {
            return Err(protocol_violation(
                "Chat Completions encoder received overlapping reasoning parts",
            ));
        }
        self.active_reasoning_id = Some(id.to_owned());
        Ok(Vec::new())
    }

    fn encode_reasoning_delta(&mut self, id: &str, delta: &str) -> Result<Vec<Bytes>, Error> {
        if self.active_reasoning_id.as_deref() != Some(id) {
            return Err(protocol_violation(
                "Chat Completions reasoning delta did not match its part",
            ));
        }
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        self.check_content_bytes(delta.len())?;
        let frame = self.reasoning_frame(self.model.as_deref(), delta)?;
        self.reasoning.push_str(delta);
        Ok(vec![frame])
    }

    fn encode_reasoning_end(&mut self, id: &str) -> Result<Vec<Bytes>, Error> {
        if self.active_reasoning_id.as_deref() != Some(id) {
            return Err(protocol_violation(
                "Chat Completions reasoning end did not match its part",
            ));
        }
        self.active_reasoning_id = None;
        Ok(Vec::new())
    }

    fn reasoning_frame(&self, model: Option<&str>, text: &str) -> Result<Bytes, Error> {
        if text.len() > MAX_TEXT_DELTA_BYTES {
            return Err(response_limit(
                "Chat Completions reasoning delta exceeded the encoder byte limit",
            ));
        }
        self.delta_frame(model, serde_json::json!({"reasoning_content": text}))
    }

    fn content_bytes(&self) -> usize {
        self.text.len() + self.reasoning.len() + self.refusal.len()
    }

    fn check_content_bytes(&self, additional: usize) -> Result<(), Error> {
        charge_bytes(self.content_bytes(), additional, MAX_OUTPUT_BYTES).map(|_| ())
    }

    fn encode_refusal(&mut self, reason: Option<&str>) -> Result<Vec<Bytes>, Error> {
        let reason = reason.unwrap_or("");
        self.check_content_bytes(reason.len())?;
        let frame = self.refusal_frame(self.model.as_deref(), reason)?;
        self.refusal.push_str(reason);
        self.emitted_refusal = true;
        Ok(vec![frame])
    }

    fn refusal_frame(&self, model: Option<&str>, reason: &str) -> Result<Bytes, Error> {
        if reason.len() > MAX_REFUSAL_BYTES {
            return Err(response_limit(
                "Chat Completions refusal text exceeded the encoder byte limit",
            ));
        }
        self.delta_frame(model, serde_json::json!({"refusal": reason}))
    }

    fn encode_citation(&mut self, citation: &Citation) -> Result<Vec<Bytes>, Error> {
        let Some(annotation) = encode_url_citation(citation) else {
            return Ok(Vec::new());
        };
        if self.emitted_citations.len() >= MAX_CITATIONS {
            return Err(response_limit(
                "Chat Completions citation count exceeded the encoder limit",
            ));
        }
        let frame = self.delta_frame(
            self.model.as_deref(),
            serde_json::json!({ "annotations": [annotation.clone()] }),
        )?;
        self.check_content_bytes(frame.len())?;
        self.emitted_citations.push(annotation);
        Ok(vec![frame])
    }

    fn encode_usage(&mut self, update: &UsageUpdate) -> Result<Vec<Bytes>, Error> {
        let projection = self.usage.merge(update.usage(), update.kind());
        let frames = if self.include_usage && !projection.is_empty() && projection != self.usage {
            vec![self.usage_frame(projection)?]
        } else {
            Vec::new()
        };
        self.usage = projection;
        Ok(frames)
    }

    fn encode_tool_input_start(
        &mut self,
        id: &str,
        name: &str,
        owner: &ExecutionOwner,
    ) -> Result<Vec<Bytes>, Error> {
        ensure_local_owner(owner)?;
        validate_tool_identity(id, name)?;
        if self.tool_calls.contains_key(id) {
            return Err(protocol_violation(
                "Chat Completions encoder received a duplicate tool call ID",
            ));
        }
        let index = self.next_tool_call_index()?;
        let frame = self.tool_delta_frame(self.model.as_deref(), index, id, Some(name), None)?;
        self.tool_calls.insert(
            id.to_string(),
            ToolCallState {
                index,
                name: name.to_string(),
                arguments: String::new(),
                completed: false,
            },
        );
        Ok(vec![frame])
    }

    fn encode_tool_input_delta(&mut self, id: &str, delta: &str) -> Result<Vec<Bytes>, Error> {
        let state = self.tool_calls.get(id).ok_or_else(|| {
            protocol_violation(
                "Chat Completions encoder received tool arguments before their tool start",
            )
        })?;
        if state.completed {
            return Err(protocol_violation(
                "Chat Completions encoder received tool arguments after tool completion",
            ));
        }
        let call_argument_bytes =
            state
                .arguments
                .len()
                .checked_add(delta.len())
                .ok_or_else(|| {
                    response_limit(
                        "Chat Completions tool arguments exceeded the encoder byte limit",
                    )
                })?;
        if call_argument_bytes > MAX_TOOL_ARGUMENT_BYTES {
            return Err(response_limit(
                "Chat Completions tool arguments exceeded the per-call byte limit",
            ));
        }
        let total_argument_bytes =
            checked_tool_argument_bytes(self.total_tool_argument_bytes, delta.len())?;
        if delta.is_empty() {
            return Ok(Vec::new());
        }

        let index = state.index;
        let frame = self.tool_delta_frame(self.model.as_deref(), index, id, None, Some(delta))?;
        let state = self.tool_calls.get_mut(id).ok_or_else(missing_tool_state)?;
        state.arguments.push_str(delta);
        self.total_tool_argument_bytes = total_argument_bytes;
        Ok(vec![frame])
    }

    fn encode_tool_call(&mut self, call: &ToolCall) -> Result<Vec<Bytes>, Error> {
        let final_arguments = serialize_tool_arguments(call)?;

        if let Some(state) = self.tool_calls.get(call.id()) {
            if state.completed {
                return Err(protocol_violation(
                    "Chat Completions encoder received a duplicate completed tool call",
                ));
            }
            state.validate_completion(call)?;
            if state.arguments.is_empty() {
                let total_argument_bytes = checked_tool_argument_bytes(
                    self.total_tool_argument_bytes,
                    final_arguments.len(),
                )?;

                let frame = self.tool_delta_frame(
                    self.model.as_deref(),
                    state.index,
                    call.id(),
                    None,
                    Some(&final_arguments),
                )?;
                let state = self
                    .tool_calls
                    .get_mut(call.id())
                    .ok_or_else(missing_tool_state)?;
                state.arguments = final_arguments;
                state.completed = true;
                self.total_tool_argument_bytes = total_argument_bytes;
                return Ok(vec![frame]);
            }

            self.tool_calls
                .get_mut(call.id())
                .ok_or_else(missing_tool_state)?
                .completed = true;
            return Ok(Vec::new());
        }

        let index = self.next_tool_call_index()?;
        let total_argument_bytes =
            checked_tool_argument_bytes(self.total_tool_argument_bytes, final_arguments.len())?;

        let frame = self.tool_delta_frame(
            self.model.as_deref(),
            index,
            call.id(),
            Some(call.name()),
            Some(&final_arguments),
        )?;
        self.tool_calls.insert(
            call.id().to_owned(),
            ToolCallState {
                index,
                name: call.name().to_owned(),
                arguments: final_arguments,
                completed: true,
            },
        );
        self.total_tool_argument_bytes = total_argument_bytes;
        Ok(vec![frame])
    }

    fn encode_terminal(&mut self, terminal: &StreamTerminal) -> Result<Vec<Bytes>, Error> {
        match terminal {
            StreamTerminal::Completed { response } => self.encode_completed(response),
            StreamTerminal::Failed { error, partial } => {
                if partial.is_some() {
                    return Err(unsupported_projection(
                        "partial failed output has no faithful Chat Completions SSE projection",
                    ));
                }
                let frames = vec![
                    error_frame("upstream generation failed", error_code(error))?,
                    done_frame(),
                ];
                self.lifecycle = EncoderLifecycle::Terminal;
                Ok(frames)
            }
            StreamTerminal::Cancelled { partial, .. } => {
                if partial.is_some() {
                    return Err(unsupported_projection(
                        "partial cancelled output has no faithful Chat Completions SSE projection",
                    ));
                }
                let frames = vec![
                    error_frame("language stream was cancelled", "cancelled")?,
                    done_frame(),
                ];
                self.lifecycle = EncoderLifecycle::Terminal;
                Ok(frames)
            }
            _ => Err(unsupported_projection(
                "the terminal outcome has no audited Chat Completions projection",
            )),
        }
    }

    fn encode_completed(&mut self, response: &LanguageResponse) -> Result<Vec<Bytes>, Error> {
        if self.active_text_id.is_some() || self.active_reasoning_id.is_some() {
            return Err(protocol_violation(
                "completed Chat Completions stream ended with an open content part",
            ));
        }
        let finish_reason = finish_reason_value(response.termination())?;
        let truncated = output_token_limit_reached(response.termination());
        if self.tool_calls.values().any(|state| {
            !state.completed
                && (!truncated || serde_json::from_str::<Value>(&state.arguments).is_ok())
        }) {
            return Err(protocol_violation(
                "completed Chat Completions stream ended with unfinished tool input",
            ));
        }
        let model = self.resolve_response_model(response)?;
        let projection = self
            .usage
            .merge(response.usage(), UsageUpdateKind::Snapshot);

        let mut frames = self.terminal_content_frames(response, model, truncated)?;
        frames.push(data_frame(&chunk_payload(
            self.wire_id(),
            self.created,
            model,
            serde_json::json!([{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }]),
            None,
        ))?);
        if self.include_usage && !projection.is_empty() && self.usage != projection {
            frames.push(data_frame(&chunk_payload(
                self.wire_id(),
                self.created,
                model,
                Value::Array(Vec::new()),
                Some(projection.into_value()),
            ))?);
        }
        frames.push(done_frame());

        self.lifecycle = EncoderLifecycle::Terminal;
        Ok(frames)
    }

    fn terminal_content_frames(
        &self,
        response: &LanguageResponse,
        model: Option<&str>,
        truncated: bool,
    ) -> Result<Vec<Bytes>, Error> {
        let mut frames = Vec::new();
        let mut tool_ids = BTreeSet::new();
        let mut tool_count = self.tool_calls.len();
        let mut tool_argument_bytes = self.total_tool_argument_bytes;
        let mut frame_bytes = 0;
        let mut content_bytes = self.content_bytes();
        let mut text_prefix = None;
        let mut reasoning_prefix = None;
        let mut refusal_prefix = None;
        let mut emitted_refusal = self.emitted_refusal;
        let mut remaining_emitted_citations = self.emitted_citations.clone();
        let mut total_citations = self.emitted_citations.len();
        for part in response.content() {
            let frame = match part {
                ContentPart::ProviderOpaque(_) => continue,
                ContentPart::Citation(citation) => {
                    let Some(annotation) = encode_url_citation(citation) else {
                        continue;
                    };
                    if let Some(pos) = remaining_emitted_citations
                        .iter()
                        .position(|existing| existing == &annotation)
                    {
                        remaining_emitted_citations.remove(pos);
                        continue;
                    }
                    if total_citations >= MAX_CITATIONS {
                        return Err(response_limit(
                            "Chat Completions citation count exceeded the encoder limit",
                        ));
                    }
                    total_citations += 1;
                    let frame = self
                        .delta_frame(model, serde_json::json!({ "annotations": [annotation] }))?;
                    content_bytes = charge_bytes(content_bytes, frame.len(), MAX_OUTPUT_BYTES)?;
                    frame
                }
                ContentPart::Text { text } => {
                    let suffix = unstreamed_suffix(text_prefix.get_or_insert(&self.text), text)?;
                    if suffix.is_empty() {
                        continue;
                    }
                    content_bytes = charge_bytes(content_bytes, suffix.len(), MAX_OUTPUT_BYTES)?;
                    self.text_frame(model, suffix)?
                }
                ContentPart::Reasoning { text } => {
                    let suffix =
                        unstreamed_suffix(reasoning_prefix.get_or_insert(&self.reasoning), text)?;
                    if suffix.is_empty() {
                        continue;
                    }
                    content_bytes = charge_bytes(content_bytes, suffix.len(), MAX_OUTPUT_BYTES)?;
                    self.reasoning_frame(model, suffix)?
                }
                ContentPart::Refusal { reason } => {
                    let suffix = match reason {
                        Some(reason) => {
                            unstreamed_suffix(refusal_prefix.get_or_insert(&self.refusal), reason)?
                        }
                        None => "",
                    };
                    if suffix.is_empty() && emitted_refusal {
                        continue;
                    }
                    content_bytes = charge_bytes(content_bytes, suffix.len(), MAX_OUTPUT_BYTES)?;
                    emitted_refusal = true;
                    self.refusal_frame(model, suffix)?
                }
                ContentPart::ToolCall(call) => {
                    if !tool_ids.insert(call.id()) {
                        return Err(protocol_violation(
                            "Chat Completions terminal response contained a duplicate tool call ID",
                        ));
                    }
                    let state = self.tool_calls.get(call.id());
                    if truncated && state.is_some_and(|state| !state.completed) {
                        continue;
                    }
                    let arguments = serialize_tool_arguments(call)?;
                    if let Some(state) = state {
                        state.validate_completion(call)?;
                        continue;
                    }
                    let index = tool_call_index(tool_count)?;
                    tool_count += 1;
                    tool_argument_bytes =
                        checked_tool_argument_bytes(tool_argument_bytes, arguments.len())?;
                    self.tool_delta_frame(
                        model,
                        index,
                        call.id(),
                        Some(call.name()),
                        Some(&arguments),
                    )?
                }
                _ => {
                    return Err(unsupported_projection(
                        "the terminal content part has no audited Chat Completions projection",
                    ));
                }
            };
            frame_bytes = charge_bytes(frame_bytes, frame.len(), MAX_TERMINAL_DELTA_BYTES)?;
            frames.push(frame);
        }
        if [text_prefix, reasoning_prefix, refusal_prefix]
            .into_iter()
            .flatten()
            .any(|remaining| !remaining.is_empty())
        {
            return Err(protocol_violation(
                "Chat Completions terminal content ended before its streamed deltas",
            ));
        }
        validate_tool_termination(response.termination(), tool_count > 0)?;
        if !emitted_refusal && is_refusal(response.termination()) {
            let frame = self.refusal_frame(model, "")?;
            charge_bytes(frame_bytes, frame.len(), MAX_TERMINAL_DELTA_BYTES)?;
            frames.push(frame);
        }
        Ok(frames)
    }

    fn resolve_response_model<'a>(
        &'a self,
        response: &'a LanguageResponse,
    ) -> Result<Option<&'a str>, Error> {
        if let Some(response_id) = response.id() {
            validate_identifier(
                response_id,
                MAX_RESPONSE_ID_BYTES,
                "Chat Completions response ID",
            )?;
            if self
                .response_id
                .as_deref()
                .is_some_and(|existing| existing != response_id)
            {
                return Err(protocol_violation(
                    "Chat Completions response ID changed before completion",
                ));
            }
        }
        if let Some(model) = response.model()
            && self
                .model
                .as_deref()
                .is_some_and(|existing| existing != model.as_str())
        {
            return Err(protocol_violation(
                "Chat Completions model ID changed before completion",
            ));
        }

        Ok(self
            .model
            .as_deref()
            .or_else(|| response.model().map(|model| model.as_str())))
    }

    fn wire_id(&self) -> &str {
        self.response_id.as_deref().unwrap_or(&self.fallback_id)
    }

    fn next_tool_call_index(&self) -> Result<u32, Error> {
        tool_call_index(self.tool_calls.len())
    }

    fn usage_frame(&self, projection: UsageProjection) -> Result<Bytes, Error> {
        data_frame(&chunk_payload(
            self.wire_id(),
            self.created,
            self.model.as_deref(),
            Value::Array(Vec::new()),
            Some(projection.into_value()),
        ))
    }

    fn tool_delta_frame(
        &self,
        model: Option<&str>,
        index: u32,
        id: &str,
        name: Option<&str>,
        arguments: Option<&str>,
    ) -> Result<Bytes, Error> {
        let mut function = Map::new();
        if let Some(name) = name {
            function.insert("name".to_string(), Value::String(name.to_string()));
        }
        if let Some(arguments) = arguments {
            function.insert(
                "arguments".to_string(),
                Value::String(arguments.to_string()),
            );
        }

        self.delta_frame(
            model,
            serde_json::json!({
                "tool_calls": [{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": Value::Object(function),
                }],
            }),
        )
    }

    fn delta_frame(&self, model: Option<&str>, delta: Value) -> Result<Bytes, Error> {
        data_frame(&chunk_payload(
            self.wire_id(),
            self.created,
            model,
            serde_json::json!([{"index": 0, "delta": delta, "finish_reason": Value::Null}]),
            None,
        ))
    }
}

fn tool_call_index(count: usize) -> Result<u32, Error> {
    if count >= MAX_TOOL_CALLS {
        return Err(response_limit(
            "Chat Completions tool call count exceeded the encoder limit",
        ));
    }
    u32::try_from(count)
        .map_err(|_| response_limit("Chat Completions tool call index exceeded the wire range"))
}

fn checked_tool_argument_bytes(current: usize, additional: usize) -> Result<usize, Error> {
    current
        .checked_add(additional)
        .filter(|&total| total <= MAX_TOTAL_TOOL_ARGUMENT_BYTES)
        .ok_or_else(|| {
            response_limit("Chat Completions tool state exceeded the aggregate byte limit")
        })
}

fn unstreamed_suffix<'a>(prefix: &mut &str, part: &'a str) -> Result<&'a str, Error> {
    if let Some(suffix) = part.strip_prefix(*prefix) {
        *prefix = "";
        return Ok(suffix);
    }
    if let Some(remaining) = prefix.strip_prefix(part) {
        *prefix = remaining;
        return Ok("");
    }
    Err(protocol_violation(
        "Chat Completions terminal content disagreed with its streamed deltas",
    ))
}

fn validate_tool_identity(id: &str, name: &str) -> Result<(), Error> {
    validate_identifier(id, MAX_TOOL_CALL_ID_BYTES, "Chat Completions tool call ID")?;
    if name.len() > MAX_TOOL_NAME_BYTES {
        return Err(response_limit(
            "Chat Completions tool name exceeded the encoder byte limit",
        ));
    }
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(protocol_violation(
            "Chat Completions tool name was not a valid function name",
        ));
    }
    Ok(())
}

fn validate_identifier(value: &str, maximum: usize, label: &'static str) -> Result<(), Error> {
    if value.len() > maximum {
        return Err(response_limit(match label {
            "Chat Completions response ID" => {
                "Chat Completions response ID exceeded the encoder byte limit"
            }
            "canonical text part ID" => "canonical text part ID exceeded the encoder byte limit",
            "Chat Completions tool call ID" => {
                "Chat Completions tool call ID exceeded the encoder byte limit"
            }
            _ => "Chat Completions identifier exceeded the encoder byte limit",
        }));
    }
    if value.is_empty() || value.chars().any(char::is_control) {
        return Err(protocol_violation(match label {
            "Chat Completions response ID" => "Chat Completions response ID was invalid",
            "canonical text part ID" => "canonical text part ID was invalid",
            "Chat Completions tool call ID" => "Chat Completions tool call ID was invalid",
            _ => "Chat Completions identifier was invalid",
        }));
    }
    Ok(())
}

fn ensure_local_owner(owner: &ExecutionOwner) -> Result<(), Error> {
    match owner {
        ExecutionOwner::Local => Ok(()),
        ExecutionOwner::Provider { .. } => Err(unsupported_projection(
            "provider-owned tools cannot be represented as client-executed function calls",
        )),
        _ => Err(unsupported_projection(
            "the tool execution owner has no audited Chat Completions projection",
        )),
    }
}

fn finish_reason_value(termination: &LanguageTermination) -> Result<Value, Error> {
    let value = match termination {
        LanguageTermination::Completed(LanguageCompletionReason::Stop) => "stop",
        LanguageTermination::Completed(LanguageCompletionReason::ToolCalls) => "tool_calls",
        LanguageTermination::Completed(LanguageCompletionReason::Refusal) => "stop",
        LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens) => "length",
        LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter) => {
            "content_filter"
        }
        _ => {
            return Err(unsupported_projection(
                "the language termination has no audited Chat Completions projection",
            ));
        }
    };
    Ok(Value::String(value.to_string()))
}

fn insert_optional_u64(map: &mut Map<String, Value>, key: &str, value: Option<u64>) {
    if let Some(value) = value {
        map.insert(key.to_string(), Value::from(value));
    }
}

fn chunk_payload(
    response_id: &str,
    created: u64,
    model: Option<&str>,
    choices: Value,
    usage: Option<Value>,
) -> Value {
    let mut payload = Map::new();
    payload.insert("id".to_string(), Value::from(response_id));
    payload.insert("created".to_string(), Value::from(created));
    payload.insert(
        "object".to_string(),
        Value::String("chat.completion.chunk".to_string()),
    );
    if let Some(model) = model {
        payload.insert("model".to_string(), Value::String(model.to_string()));
    }
    payload.insert("choices".to_string(), choices);
    if let Some(usage) = usage {
        payload.insert("usage".to_string(), usage);
    }
    Value::Object(payload)
}

fn data_frame(value: &Value) -> Result<Bytes, Error> {
    sse_frame(None, value)
}

/// Encode one terminal canonical response as an OpenAI Chat Completions JSON response.
///
/// Text, refusal, and reasoning fragments are concatenated within their respective message
/// fields. Reasoning uses the `reasoning_content` extension, and URL citations are emitted in
/// `message.annotations`. Provider-native opaque items are omitted. The supplied model is the
/// downstream wire model.
pub fn encode_chat_completions_response(
    response: &LanguageResponse,
    model: &str,
) -> Result<Value, Error> {
    let model = crate::outbound::model(model)?;
    let (fallback_id, created) = generated_identity("chatcmpl-");
    let id = response.id().unwrap_or(&fallback_id);
    validate_identifier(id, MAX_RESPONSE_ID_BYTES, "Chat Completions response ID")?;
    let mut content = None::<String>;
    let mut reasoning = None::<String>;
    let mut refusal = None::<String>;
    let mut annotations = Vec::new();
    let mut tool_calls = Vec::new();
    let mut tool_ids = BTreeSet::new();
    let mut bytes = 0;
    for part in response.content() {
        let (field, text) = match part {
            ContentPart::Text { text } => (&mut content, text.as_str()),
            ContentPart::Reasoning { text } => (&mut reasoning, text.as_str()),
            ContentPart::Refusal { reason } => (&mut refusal, reason.as_deref().unwrap_or("")),
            ContentPart::ProviderOpaque(_) => continue,
            ContentPart::Citation(citation) => {
                if let Some(annotation) = encode_url_citation(citation) {
                    if annotations.len() >= MAX_CITATIONS {
                        return Err(response_limit(
                            "Chat Completions citation count exceeded the encoder limit",
                        ));
                    }
                    annotations.push(annotation);
                }
                continue;
            }
            ContentPart::ToolCall(call) => {
                if !tool_ids.insert(call.id()) {
                    return Err(protocol_violation(
                        "Chat Completions response contained a duplicate tool call ID",
                    ));
                }
                tool_call_index(tool_calls.len())?;
                let arguments = serialize_tool_arguments(call)?;
                bytes = charge_bytes(bytes, arguments.len(), MAX_OUTPUT_BYTES)?;
                tool_calls.push(serde_json::json!({
                    "id": call.id(), "type": "function", "function": {"name": call.name(), "arguments": arguments},
                }));
                continue;
            }
            _ => {
                return Err(unsupported_projection(
                    "canonical content has no Chat Completions output projection",
                ));
            }
        };
        bytes = charge_bytes(bytes, text.len(), MAX_OUTPUT_BYTES)?;
        field.get_or_insert_with(String::new).push_str(text);
    }
    let mut message = serde_json::json!({"role": "assistant", "content": content});
    if let Some(text) = reasoning {
        message["reasoning_content"] = text.into();
    }
    if let Some(reason) = refusal {
        message["refusal"] = reason.into();
    } else if is_refusal(response.termination()) {
        message["refusal"] = "".into();
    }
    if !annotations.is_empty() {
        message["annotations"] = Value::Array(annotations);
    }
    validate_tool_termination(response.termination(), !tool_calls.is_empty())?;
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls);
    }
    let mut value = serde_json::json!({
        "id": id, "object": "chat.completion", "created": created, "model": model.as_str(),
        "choices": [{"index": 0, "message": message, "logprobs": null, "finish_reason": finish_reason_value(response.termination())?}],
    });
    let usage = UsageProjection::from_usage(response.usage());
    if !usage.is_empty() {
        value["usage"] = usage.into_value();
    }
    json_size(&value, MAX_OUTPUT_BYTES)?;
    Ok(value)
}

fn encode_url_citation(citation: &Citation) -> Option<Value> {
    let url = citation.url().filter(|url| is_http_url(url))?;
    let mut inner = Map::new();
    inner.insert("url".to_string(), Value::String(url.to_owned()));
    if let Some(title) = citation.title.as_deref() {
        inner.insert("title".to_string(), Value::String(title.to_owned()));
    }
    if let (Some(start), Some(end)) = (citation.start, citation.end)
        && start <= end
    {
        inner.insert("start_index".to_string(), Value::from(start));
        inner.insert("end_index".to_string(), Value::from(end));
    }
    Some(serde_json::json!({
        "type": "url_citation",
        "url_citation": Value::Object(inner),
    }))
}

fn is_refusal(termination: &LanguageTermination) -> bool {
    matches!(
        termination,
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    )
}

fn validate_tool_termination(
    termination: &LanguageTermination,
    has_tool_call: bool,
) -> Result<(), Error> {
    if matches!(
        termination,
        LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    ) && !has_tool_call
    {
        return Err(protocol_violation(
            "Chat Completions tool termination omitted its function call",
        ));
    }
    Ok(())
}

fn error_frame(message: &str, code: &str) -> Result<Bytes, Error> {
    data_frame(&serde_json::json!({
        "error": {
            "message": message,
            "type": "stream_error",
            "code": code,
        },
    }))
}

fn done_frame() -> Bytes {
    Bytes::from_static(b"data: [DONE]\n\n")
}

fn error_code(error: &Error) -> &'static str {
    match error.kind() {
        ErrorKind::InvalidInput => "invalid_input",
        ErrorKind::Configuration => "configuration_error",
        ErrorKind::Authentication => "authentication_error",
        ErrorKind::Authorization => "authorization_error",
        ErrorKind::Unsupported => "unsupported_operation",
        ErrorKind::RateLimited => "rate_limited",
        ErrorKind::QuotaExceeded => "quota_exceeded",
        ErrorKind::ContextWindowExceeded => "context_window_exceeded",
        ErrorKind::Timeout => "timeout",
        ErrorKind::Unavailable => crate::openai_error::unavailable_stream_error_code(error),
        ErrorKind::Cancelled => "cancelled",
        ErrorKind::Transport => "transport_error",
        ErrorKind::Protocol => "protocol_error",
        ErrorKind::Provider => "provider_error",
        ErrorKind::UnexpectedEof => "unexpected_eof",
        ErrorKind::ResponseLimit => "response_limit",
        ErrorKind::LimitExceeded => "limit_exceeded",
        ErrorKind::PartialResult => "partial_result",
        ErrorKind::ProtocolViolation => "protocol_violation",
        ErrorKind::StructuredOutput => "structured_output_error",
        ErrorKind::Tool => "tool_error",
        ErrorKind::Internal => "internal_error",
        _ => "stream_error",
    }
}

fn protocol_violation(message: &'static str) -> Error {
    Error::new(ErrorKind::ProtocolViolation, message)
}

fn unsupported_projection(message: &'static str) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn response_limit(message: &'static str) -> Error {
    Error::new(ErrorKind::ResponseLimit, message)
}

fn missing_tool_state() -> Error {
    Error::new(
        ErrorKind::Internal,
        "Chat Completions encoder lost validated tool state",
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::str;

    use serde_json::json;
    use siumai_core::{
        Error, ErrorKind, ExecutionOwner, LanguageCompletionReason, LanguageResponse,
        LanguageStreamEvent, ModelId, OpaqueProviderItem, PartialLanguageOutput,
        PartialLanguageOutputPart, ProtocolId, ProviderId, ProviderProvenance, ProviderScope,
        ReplayDomain, ReplayDomainId, SensitiveResponse, StreamTerminal, ToolCall, Usage,
        UsageUpdate, UsageValue,
    };

    use super::*;

    fn started() -> LanguageStreamEvent {
        LanguageStreamEvent::Started {
            id: Some("chatcmpl_test".to_string()),
            model: Some(ModelId::new("model-test").expect("valid model ID")),
        }
    }

    fn completed_response(reason: LanguageCompletionReason, usage: Usage) -> LanguageResponse {
        LanguageResponse::completed(Vec::new(), reason, usage)
            .expect("valid completed response")
            .with_id("chatcmpl_test")
            .with_model(ModelId::new("model-test").expect("valid model ID"))
    }

    fn completed_event(reason: LanguageCompletionReason, usage: Usage) -> LanguageStreamEvent {
        LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(completed_response(reason, usage)),
        })
    }

    fn local_call(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> ToolCall {
        ToolCall::local(id, name, arguments).expect("valid local tool call")
    }

    fn frame_json(frame: &Bytes) -> Value {
        let text = str::from_utf8(frame).expect("SSE frame is UTF-8");
        let data = text
            .strip_prefix("data: ")
            .and_then(|value| value.strip_suffix("\n\n"))
            .expect("complete data frame");
        assert_ne!(data, "[DONE]");
        serde_json::from_str(data).expect("valid SSE JSON")
    }

    fn is_done(frame: &Bytes) -> bool {
        frame.as_ref() == b"data: [DONE]\n\n"
    }

    #[test]
    fn encodes_canonical_text_usage_and_completed_terminal() {
        let usage = Usage::default()
            .with_input_tokens(3)
            .with_output_tokens(5)
            .with_total_tokens(8)
            .with_cache_read_tokens(2)
            .with_reasoning_tokens(1)
            .with_audio_output_tokens(0);
        let mut encoder = ChatCompletionsSseEncoder::new();

        let role = encoder.encode(&started()).expect("encode start");
        assert_eq!(role.len(), 1);
        let role = frame_json(&role[0]);
        assert_eq!(role["id"], "chatcmpl_test");
        assert_eq!(role["model"], "model-test");
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");

        assert!(
            encoder
                .encode(&LanguageStreamEvent::TextStart {
                    id: "text-0".to_string(),
                })
                .expect("encode text start")
                .is_empty()
        );
        let text = encoder
            .encode(&LanguageStreamEvent::TextDelta {
                id: "text-0".to_string(),
                delta: "Hello".to_string(),
            })
            .expect("encode text delta");
        assert_eq!(
            frame_json(&text[0])["choices"][0]["delta"]["content"],
            "Hello"
        );
        assert!(
            encoder
                .encode(&LanguageStreamEvent::TextEnd {
                    id: "text-0".to_string(),
                })
                .expect("encode text end")
                .is_empty()
        );

        let usage_frames = encoder
            .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                usage.clone(),
            )))
            .expect("encode usage");
        let usage_json = frame_json(&usage_frames[0]);
        assert_eq!(usage_json["choices"], json!([]));
        assert_eq!(usage_json["usage"]["prompt_tokens"], 3);
        assert_eq!(usage_json["usage"]["completion_tokens"], 5);
        assert_eq!(usage_json["usage"]["total_tokens"], 8);
        assert_eq!(
            usage_json["usage"]["prompt_tokens_details"]["cached_tokens"],
            2
        );
        assert_eq!(
            usage_json["usage"]["completion_tokens_details"]["reasoning_tokens"],
            1
        );
        assert_eq!(
            usage_json["usage"]["completion_tokens_details"]["audio_tokens"],
            0
        );

        let response = LanguageResponse::completed(
            vec![ContentPart::Text {
                text: "Hello".to_string(),
            }],
            LanguageCompletionReason::Stop,
            usage,
        )
        .unwrap()
        .with_id("chatcmpl_test");
        let terminal = encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(response),
            }))
            .expect("encode terminal");
        assert_eq!(terminal.len(), 2);
        assert_eq!(
            frame_json(&terminal[0])["choices"][0]["finish_reason"],
            "stop"
        );
        assert!(is_done(&terminal[1]));
        assert!(encoder.terminal_seen());
    }

    #[test]
    fn terminal_only_output_uses_stable_chunk_metadata_and_emits_text_and_tools() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        let start = LanguageStreamEvent::Started {
            id: None,
            model: Some(ModelId::new("model-test").unwrap()),
        };
        let role = encoder.encode(&start).unwrap();
        let metadata = frame_json(&role[0]);
        assert!(metadata["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert!(
            metadata["created"]
                .as_u64()
                .is_some_and(|created| created > 0)
        );
        let mut another = ChatCompletionsSseEncoder::default();
        assert_ne!(
            frame_json(&another.encode(&start).unwrap()[0])["id"],
            metadata["id"]
        );

        let response = LanguageResponse::completed(
            vec![
                ContentPart::Text {
                    text: "Terminal text".to_string(),
                },
                ContentPart::ToolCall(local_call("call-1", "lookup", json!({"id": 7}))),
            ],
            LanguageCompletionReason::ToolCalls,
            Usage::default().with_output_tokens(10),
        )
        .unwrap()
        .with_id("late-provider-id");
        let frames = encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(response),
            }))
            .unwrap();
        assert_eq!(frames.len(), 5);
        for frame in &frames[..4] {
            let frame = frame_json(frame);
            assert_eq!(frame["created"], metadata["created"]);
            assert_eq!(frame["id"], metadata["id"]);
        }
        assert_eq!(
            frame_json(&frames[0])["choices"][0]["delta"]["content"],
            "Terminal text"
        );
        assert_eq!(
            frame_json(&frames[1])["choices"][0]["delta"]["tool_calls"][0],
            json!({
                "index": 0, "type": "function", "id": "call-1",
                "function": {"name": "lookup", "arguments": "{\"id\":7}"}
            })
        );
        assert_eq!(
            frame_json(&frames[2])["choices"][0]["finish_reason"],
            "tool_calls"
        );
        assert_eq!(frame_json(&frames[3])["usage"]["completion_tokens"], 10);
        assert!(is_done(&frames[4]));
    }

    fn terminal_with_content(
        content: Vec<ContentPart>,
        reason: LanguageCompletionReason,
    ) -> LanguageStreamEvent {
        LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(
                LanguageResponse::completed(content, reason, Usage::default()).unwrap(),
            ),
        })
    }

    #[test]
    fn terminal_adds_a_tool_call_after_streamed_text() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).unwrap();
        let id = "text-0".to_string();
        encoder
            .encode(&LanguageStreamEvent::TextStart { id: id.clone() })
            .unwrap();
        encoder
            .encode(&LanguageStreamEvent::TextDelta {
                id: id.clone(),
                delta: "Looking up".to_string(),
            })
            .unwrap();
        encoder
            .encode(&LanguageStreamEvent::TextEnd { id })
            .unwrap();

        let frames = encoder
            .encode(&terminal_with_content(
                vec![
                    ContentPart::text("Looking up"),
                    ContentPart::ToolCall(local_call("call-1", "lookup", json!({"id": 7}))),
                ],
                LanguageCompletionReason::ToolCalls,
            ))
            .unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(
            frame_json(&frames[0])["choices"][0]["delta"]["tool_calls"][0]["id"],
            "call-1"
        );
        assert_eq!(
            frame_json(&frames[1])["choices"][0]["finish_reason"],
            "tool_calls"
        );
        assert!(is_done(&frames[2]));
    }

    #[test]
    fn terminal_matches_streamed_tool_calls_and_keeps_new_indices_unique() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).unwrap();
        encoder
            .encode(&LanguageStreamEvent::ToolCall(local_call(
                "call-0",
                "lookup",
                json!({"x": 1, "y": 2}),
            )))
            .unwrap();

        for conflicting in [
            local_call("call-0", "changed", json!({"x": 1, "y": 2})),
            local_call("call-0", "lookup", json!({"x": 2, "y": 2})),
        ] {
            let terminal = terminal_with_content(
                vec![ContentPart::ToolCall(conflicting)],
                LanguageCompletionReason::ToolCalls,
            );
            assert_eq!(
                encoder.encode(&terminal).unwrap_err().kind(),
                ErrorKind::ProtocolViolation
            );
            assert!(!encoder.terminal_seen());
        }

        let frames = encoder
            .encode(&terminal_with_content(
                vec![
                    ContentPart::text("Terminal text"),
                    ContentPart::ToolCall(local_call("call-0", "lookup", json!({"y": 2, "x": 1}))),
                    ContentPart::ToolCall(local_call("call-1", "lookup", json!({"x": 3}))),
                ],
                LanguageCompletionReason::ToolCalls,
            ))
            .unwrap();
        assert_eq!(frames.len(), 4);
        assert_eq!(
            frame_json(&frames[0])["choices"][0]["delta"]["content"],
            "Terminal text"
        );
        let chunk = frame_json(&frames[1]);
        let call = &chunk["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(call["index"], 1);
        assert_eq!(call["id"], "call-1");
        assert!(is_done(&frames[3]));
    }

    #[test]
    fn streamed_refusal_does_not_hide_terminal_text() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).unwrap();
        let refusal = Some("Refused".to_string());
        encoder
            .encode(&LanguageStreamEvent::Refusal {
                reason: refusal.clone(),
            })
            .unwrap();
        let terminal = terminal_with_content(
            vec![
                ContentPart::Refusal { reason: refusal },
                ContentPart::text("Available details"),
            ],
            LanguageCompletionReason::Stop,
        );
        let frames = encoder.encode(&terminal).unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(
            frame_json(&frames[0])["choices"][0]["delta"]["content"],
            "Available details"
        );
    }

    #[test]
    fn terminal_catch_up_shares_the_streamed_content_budget() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).unwrap();
        let id = "text".to_owned();
        encoder
            .encode(&LanguageStreamEvent::TextStart { id: id.clone() })
            .unwrap();
        let chunk = "x".repeat(MAX_TEXT_DELTA_BYTES);
        for remaining in (0..MAX_OUTPUT_BYTES).step_by(MAX_TEXT_DELTA_BYTES) {
            let len = (MAX_OUTPUT_BYTES - 1 - remaining).min(chunk.len());
            encoder
                .encode(&LanguageStreamEvent::TextDelta {
                    id: id.clone(),
                    delta: chunk[..len].to_owned(),
                })
                .unwrap();
        }
        encoder
            .encode(&LanguageStreamEvent::TextEnd { id })
            .unwrap();

        let overflow = terminal_with_content(
            vec![ContentPart::Reasoning {
                text: "yz".to_owned(),
            }],
            LanguageCompletionReason::Stop,
        );
        assert_eq!(
            encoder.encode(&overflow).unwrap_err().kind(),
            ErrorKind::ResponseLimit
        );
        assert!(!encoder.terminal_seen());

        let limit = terminal_with_content(
            vec![ContentPart::Reasoning {
                text: "y".to_owned(),
            }],
            LanguageCompletionReason::Stop,
        );
        let frames = encoder.encode(&limit).unwrap();
        assert_eq!(
            frame_json(&frames[0])["choices"][0]["delta"]["reasoning_content"],
            "y"
        );
        assert!(encoder.terminal_seen());
    }

    #[test]
    fn terminal_rejects_shorter_explicit_content_but_allows_omitted_lanes() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        let id = "part".to_owned();
        for event in [
            started(),
            LanguageStreamEvent::TextStart { id: id.clone() },
            LanguageStreamEvent::TextDelta {
                id: id.clone(),
                delta: "Hello!".to_owned(),
            },
            LanguageStreamEvent::TextEnd { id: id.clone() },
            LanguageStreamEvent::ReasoningStart { id: id.clone() },
            LanguageStreamEvent::ReasoningDelta {
                id: id.clone(),
                delta: "Reason!".to_owned(),
            },
            LanguageStreamEvent::ReasoningEnd { id },
            LanguageStreamEvent::Refusal {
                reason: Some("Refused!".to_owned()),
            },
        ] {
            encoder.encode(&event).unwrap();
        }
        for part in [
            ContentPart::text("Hello"),
            ContentPart::text(""),
            ContentPart::Reasoning {
                text: "Reason".to_owned(),
            },
            ContentPart::Refusal {
                reason: Some("Refused".to_owned()),
            },
        ] {
            let terminal = terminal_with_content(vec![part], LanguageCompletionReason::Refusal);
            assert_eq!(
                encoder.encode(&terminal).unwrap_err().kind(),
                ErrorKind::ProtocolViolation
            );
            assert!(!encoder.terminal_seen());
        }
        let terminal = terminal_with_content(
            vec![
                ContentPart::text("Hello"),
                ContentPart::text("! again"),
                ContentPart::Refusal { reason: None },
            ],
            LanguageCompletionReason::Refusal,
        );
        let frames = encoder.encode(&terminal).unwrap();
        assert_eq!(
            frame_json(&frames[0])["choices"][0]["delta"]["content"],
            " again"
        );
        assert!(is_done(frames.last().unwrap()));
    }

    #[test]
    fn rejects_unknown_finish_reasons_in_sse_and_json() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).unwrap();
        let response = completed_response(
            LanguageCompletionReason::Other("private_finish_reason".to_owned()),
            Usage::default(),
        );
        let error = encode_chat_completions_response(&response, "model-test").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let error = encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(response),
            }))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(!error.message().contains("private_finish_reason"));
        assert!(!encoder.terminal_seen());
    }

    #[test]
    fn terminal_only_content_without_a_faithful_projection_is_rejected() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).unwrap();
        for part in [
            ContentPart::pdf_bytes(vec![1]),
            ContentPart::ToolResult(siumai_core::ToolResult {
                call_id: "call-0".to_string(),
                name: "lookup".to_string(),
                outcome: siumai_core::ToolOutcome::Success { value: json!({}) },
            }),
        ] {
            let terminal = terminal_with_content(vec![part], LanguageCompletionReason::Stop);
            assert_eq!(
                encoder.encode(&terminal).unwrap_err().kind(),
                ErrorKind::Unsupported
            );
            assert!(!encoder.terminal_seen());
        }
    }

    #[test]
    fn terminal_is_unique_and_all_later_events_are_rejected() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).expect("encode start");
        let terminal = encoder
            .encode(&completed_event(
                LanguageCompletionReason::Stop,
                Usage::default(),
            ))
            .expect("encode terminal");
        assert_eq!(terminal.iter().filter(|frame| is_done(frame)).count(), 1);

        let duplicate = encoder
            .encode(&completed_event(
                LanguageCompletionReason::Stop,
                Usage::default(),
            ))
            .expect_err("duplicate terminal must fail");
        assert_eq!(duplicate.kind(), ErrorKind::ProtocolViolation);

        let after_terminal = encoder
            .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default(),
            )))
            .expect_err("event after terminal must fail");
        assert_eq!(after_terminal.kind(), ErrorKind::ProtocolViolation);

        let restart = encoder
            .encode(&started())
            .expect_err("Started must not reset a terminal encoder");
        assert_eq!(restart.kind(), ErrorKind::ProtocolViolation);
    }

    #[test]
    fn second_started_event_cannot_reset_an_active_encoder() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).expect("encode start");
        let error = encoder
            .encode(&started())
            .expect_err("second start must fail");
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    }

    #[test]
    fn failed_and_cancelled_terminals_are_explicit_and_sanitized() {
        let mut failed_encoder = ChatCompletionsSseEncoder::new();
        failed_encoder.encode(&started()).expect("encode start");
        let failure =
            Error::new(ErrorKind::Provider, "public provider failure").with_sensitive_response(
                SensitiveResponse::new(BTreeMap::new(), b"PRIVATE_RAW_RESPONSE".to_vec()),
            );
        let failed = failed_encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error: failure,
                partial: None,
            }))
            .expect("encode failure");
        assert_eq!(failed.len(), 2);
        let failure_text = str::from_utf8(&failed[0]).expect("UTF-8 failure frame");
        assert!(failure_text.contains("upstream generation failed"));
        assert!(!failure_text.contains("public provider failure"));
        assert!(failure_text.contains("provider_error"));
        assert!(!failure_text.contains("PRIVATE_RAW_RESPONSE"));
        assert!(is_done(&failed[1]));

        let mut cancelled_encoder = ChatCompletionsSseEncoder::new();
        cancelled_encoder.encode(&started()).expect("encode start");
        let cancelled = cancelled_encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                reason: "PRIVATE_CANCELLATION_REASON".to_string(),
                partial: None,
            }))
            .expect("encode cancellation");
        let cancellation_text = str::from_utf8(&cancelled[0]).expect("UTF-8 cancellation frame");
        assert!(cancellation_text.contains("language stream was cancelled"));
        assert!(!cancellation_text.contains("PRIVATE_CANCELLATION_REASON"));
        assert!(is_done(&cancelled[1]));

        let mut partial_encoder = ChatCompletionsSseEncoder::new();
        partial_encoder.encode(&started()).expect("encode start");
        let partial = PartialLanguageOutput::new(
            vec![PartialLanguageOutputPart::Text {
                text: "partial output".to_string(),
            }],
            Usage::default(),
        )
        .unwrap();
        let error = partial_encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error: Error::new(ErrorKind::Provider, "public provider failure"),
                partial: Some(partial),
            }))
            .expect_err("partial failure cannot be projected losslessly");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(!partial_encoder.terminal_seen());
    }

    #[test]
    fn usage_preserves_unknown_and_known_zero_without_provider_payloads() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).expect("encode start");
        assert!(
            encoder
                .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                    Usage::default(),
                )))
                .expect("encode unknown usage")
                .is_empty()
        );
        let usage = Usage::default()
            .with_input_tokens(UsageValue::Known(0))
            .with_output_tokens(UsageValue::Unknown)
            .with_total_tokens(UsageValue::Known(u64::MAX))
            .with_cache_write_tokens(99)
            .with_provider_value("private_raw_usage", "PRIVATE_USAGE_PAYLOAD");
        let frames = encoder
            .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage)))
            .expect("encode known usage");
        let text = str::from_utf8(&frames[0]).expect("UTF-8 usage frame");
        let usage = &frame_json(&frames[0])["usage"];
        assert_eq!(usage["prompt_tokens"], 0);
        assert!(usage.get("completion_tokens").is_none());
        assert_eq!(usage["total_tokens"], u64::MAX);
        assert!(usage.get("cache_write_tokens").is_none());
        assert!(!text.contains("PRIVATE_USAGE_PAYLOAD"));
        assert!(!text.contains("private_raw_usage"));

        for expected in [1, 2] {
            let frames = encoder
                .encode(&LanguageStreamEvent::Usage(UsageUpdate::delta(
                    Usage::default().with_input_tokens(1),
                )))
                .expect("encode cumulative usage from a delta");
            assert_eq!(frame_json(&frames[0])["usage"]["prompt_tokens"], expected);
        }
    }

    #[test]
    fn only_local_tools_are_projected_as_function_calls() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).expect("encode start");
        let provider = ProviderId::new("hosted-runtime").expect("valid provider ID");
        let error = encoder
            .encode(&LanguageStreamEvent::ToolInputStart {
                id: "call-provider".to_string(),
                name: "search".to_string(),
                owner: ExecutionOwner::Provider { provider },
            })
            .expect_err("provider-owned tool must not become a function call");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(!format!("{error:?}").contains("hosted-runtime"));

        let start = encoder
            .encode(&LanguageStreamEvent::ToolInputStart {
                id: "call-local".to_string(),
                name: "lookup".to_string(),
                owner: ExecutionOwner::Local,
            })
            .expect("encode local tool start");
        assert_eq!(
            frame_json(&start[0])["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "lookup"
        );
    }

    #[test]
    fn local_tool_lifecycle_validates_name_arguments_and_completion() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).expect("encode start");
        encoder
            .encode(&LanguageStreamEvent::ToolInputStart {
                id: "call-0".to_string(),
                name: "lookup".to_string(),
                owner: ExecutionOwner::Local,
            })
            .expect("encode tool start");
        encoder
            .encode(&LanguageStreamEvent::ToolInputDelta {
                id: "call-0".to_string(),
                delta: "{\"city\":\"Paris\"}".to_string(),
            })
            .expect("encode tool arguments");
        assert!(
            encoder
                .encode(&LanguageStreamEvent::ToolCall(local_call(
                    "call-0",
                    "lookup",
                    json!({"city": "Paris"}),
                )))
                .expect("complete tool call")
                .is_empty()
        );

        let duplicate = encoder
            .encode(&LanguageStreamEvent::ToolCall(local_call(
                "call-0",
                "lookup",
                json!({"city": "Paris"}),
            )))
            .expect_err("duplicate tool completion must fail");
        assert_eq!(duplicate.kind(), ErrorKind::ProtocolViolation);

        let terminal = encoder
            .encode(&completed_event(
                LanguageCompletionReason::ToolCalls,
                Usage::default(),
            ))
            .expect("encode tool terminal");
        assert!(is_done(terminal.last().expect("DONE frame")));
    }

    #[test]
    fn tool_name_changes_and_incomplete_arguments_are_rejected() {
        let mut name_encoder = ChatCompletionsSseEncoder::new();
        name_encoder.encode(&started()).expect("encode start");
        name_encoder
            .encode(&LanguageStreamEvent::ToolInputStart {
                id: "call-0".to_string(),
                name: "lookup".to_string(),
                owner: ExecutionOwner::Local,
            })
            .expect("encode tool start");
        let name_error = name_encoder
            .encode(&LanguageStreamEvent::ToolCall(local_call(
                "call-0",
                "changed",
                json!({}),
            )))
            .expect_err("changed name must fail");
        assert_eq!(name_error.kind(), ErrorKind::ProtocolViolation);

        let mut arguments_encoder = ChatCompletionsSseEncoder::new();
        arguments_encoder.encode(&started()).expect("encode start");
        arguments_encoder
            .encode(&LanguageStreamEvent::ToolInputStart {
                id: "call-0".to_string(),
                name: "lookup".to_string(),
                owner: ExecutionOwner::Local,
            })
            .expect("encode tool start");
        arguments_encoder
            .encode(&LanguageStreamEvent::ToolInputDelta {
                id: "call-0".to_string(),
                delta: "{".to_string(),
            })
            .expect("encode partial arguments");
        let arguments_error = arguments_encoder
            .encode(&LanguageStreamEvent::ToolCall(local_call(
                "call-0",
                "lookup",
                json!({}),
            )))
            .expect_err("incomplete arguments must fail");
        assert_eq!(arguments_error.kind(), ErrorKind::ProtocolViolation);
    }

    #[test]
    fn private_opaque_provider_payload_is_never_projected() {
        let scope =
            ProviderScope::new(ProviderId::new("custom-provider").expect("valid provider ID"))
                .with_protocol(ProtocolId::new("custom-protocol").expect("valid protocol ID"))
                .with_replay_domain(ReplayDomain::custom(
                    ReplayDomainId::new("sse-test").expect("valid replay domain"),
                ));
        let item = OpaqueProviderItem::new(
            ProviderProvenance::from_scope(
                &scope,
                ModelId::new("model-test").expect("valid model ID"),
            )
            .expect("valid provenance"),
            "private-state",
            json!({"secret": "PRIVATE_OPAQUE_PAYLOAD"}),
        )
        .expect("bounded opaque item");
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).expect("encode start");
        assert!(
            encoder
                .encode(&LanguageStreamEvent::ProviderOpaque(item.clone()))
                .unwrap()
                .is_empty()
        );
        let frames = encoder
            .encode(&terminal_with_content(
                vec![ContentPart::ProviderOpaque(item)],
                LanguageCompletionReason::Stop,
            ))
            .unwrap();
        assert_eq!(frames.len(), 2);
        assert!(frames.iter().all(|frame| {
            !str::from_utf8(frame)
                .unwrap()
                .contains("PRIVATE_OPAQUE_PAYLOAD")
        }));
    }

    #[test]
    fn ordering_errors_are_rejected_without_synthesizing_a_terminal() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        let before_start = encoder
            .encode(&LanguageStreamEvent::TextDelta {
                id: "text-0".to_string(),
                delta: "late".to_string(),
            })
            .expect_err("Started must be first");
        assert_eq!(before_start.kind(), ErrorKind::ProtocolViolation);
        assert!(!encoder.terminal_seen());

        encoder.encode(&started()).expect("encode start");
        let missing_text_start = encoder
            .encode(&LanguageStreamEvent::TextDelta {
                id: "text-0".to_string(),
                delta: "late".to_string(),
            })
            .expect_err("text delta requires start");
        assert_eq!(missing_text_start.kind(), ErrorKind::ProtocolViolation);

        encoder
            .encode(&LanguageStreamEvent::TextStart {
                id: "text-0".to_string(),
            })
            .expect("encode text start");
        let mismatched_end = encoder
            .encode(&LanguageStreamEvent::TextEnd {
                id: "text-1".to_string(),
            })
            .expect_err("text end ID must match");
        assert_eq!(mismatched_end.kind(), ErrorKind::ProtocolViolation);

        let open_terminal = encoder
            .encode(&completed_event(
                LanguageCompletionReason::Stop,
                Usage::default(),
            ))
            .expect_err("completed terminal cannot close an open text part");
        assert_eq!(open_terminal.kind(), ErrorKind::ProtocolViolation);
        assert!(!encoder.terminal_seen());
    }

    #[test]
    fn tool_count_identity_and_argument_bounds_are_enforced() {
        let mut id_encoder = ChatCompletionsSseEncoder::new();
        id_encoder.encode(&started()).expect("encode start");
        let oversized_id = "x".repeat(MAX_TOOL_CALL_ID_BYTES + 1);
        let id_error = id_encoder
            .encode(&LanguageStreamEvent::ToolInputStart {
                id: oversized_id,
                name: "lookup".to_string(),
                owner: ExecutionOwner::Local,
            })
            .expect_err("oversized tool ID must fail");
        assert_eq!(id_error.kind(), ErrorKind::ResponseLimit);

        let oversized_name = "x".repeat(MAX_TOOL_NAME_BYTES + 1);
        let name_error = id_encoder
            .encode(&LanguageStreamEvent::ToolInputStart {
                id: "call-name".to_string(),
                name: oversized_name,
                owner: ExecutionOwner::Local,
            })
            .expect_err("oversized tool name must fail");
        assert_eq!(name_error.kind(), ErrorKind::ResponseLimit);

        let mut argument_encoder = ChatCompletionsSseEncoder::new();
        argument_encoder.encode(&started()).expect("encode start");
        argument_encoder
            .encode(&LanguageStreamEvent::ToolInputStart {
                id: "call-large".to_string(),
                name: "lookup".to_string(),
                owner: ExecutionOwner::Local,
            })
            .expect("encode tool start");
        let argument_error = argument_encoder
            .encode(&LanguageStreamEvent::ToolInputDelta {
                id: "call-large".to_string(),
                delta: "x".repeat(MAX_TOOL_ARGUMENT_BYTES + 1),
            })
            .expect_err("oversized tool arguments must fail");
        assert_eq!(argument_error.kind(), ErrorKind::ResponseLimit);

        argument_encoder.total_tool_argument_bytes = MAX_TOTAL_TOOL_ARGUMENT_BYTES;
        let aggregate_error = argument_encoder
            .encode(&LanguageStreamEvent::ToolCall(local_call(
                "call-aggregate",
                "lookup",
                json!({}),
            )))
            .expect_err("aggregate tool state over limit must fail");
        assert_eq!(aggregate_error.kind(), ErrorKind::ResponseLimit);

        let mut count_encoder = ChatCompletionsSseEncoder::new();
        count_encoder.encode(&started()).expect("encode start");
        for index in 0..MAX_TOOL_CALLS {
            count_encoder
                .encode(&LanguageStreamEvent::ToolCall(local_call(
                    format!("call-{index}"),
                    "lookup",
                    json!({}),
                )))
                .expect("tool within count bound");
        }
        let count_error = count_encoder
            .encode(&LanguageStreamEvent::ToolCall(local_call(
                "call-over-limit",
                "lookup",
                json!({}),
            )))
            .expect_err("tool count over limit must fail");
        assert_eq!(count_error.kind(), ErrorKind::ResponseLimit);
    }

    #[test]
    fn clean_eof_is_unexpected_without_success_synthesis() {
        let mut encoder = ChatCompletionsSseEncoder::new();
        encoder.encode(&started()).expect("encode start");
        assert!(!encoder.terminal_seen());
        let error = encoder
            .finish()
            .expect_err("clean EOF without terminal must fail");
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);

        encoder
            .encode(&completed_event(
                LanguageCompletionReason::Stop,
                Usage::default(),
            ))
            .expect("encode terminal");
        encoder
            .finish()
            .expect("terminal stream may finish cleanly");
    }

    #[test]
    fn honors_include_usage_and_emits_url_citations_in_sse_and_json() {
        let citation = Citation {
            source_id: "src-1".to_string(),
            title: Some("Example".to_string()),
            url: Some("https://example.com/docs".to_string()),
            start: Some(0),
            end: Some(5),
            provider: BTreeMap::new(),
        };
        let mut encoder = ChatCompletionsSseEncoder::new().with_include_usage(false);
        assert!(!encoder.include_usage());
        encoder.encode(&started()).unwrap();
        let usage_frames = encoder
            .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default().with_input_tokens(10).with_output_tokens(4),
            )))
            .unwrap();
        assert!(usage_frames.is_empty());

        let citation_frames = encoder
            .encode(&LanguageStreamEvent::Citation(citation.clone()))
            .unwrap();
        assert_eq!(citation_frames.len(), 1);
        let citation_json = frame_json(&citation_frames[0]);
        assert_eq!(
            citation_json["choices"][0]["delta"]["annotations"][0],
            json!({
                "type": "url_citation",
                "url_citation": {
                    "url": "https://example.com/docs",
                    "title": "Example",
                    "start_index": 0,
                    "end_index": 5
                }
            })
        );

        let response = LanguageResponse::completed(
            vec![
                ContentPart::text("Hello"),
                ContentPart::Citation(citation.clone()),
            ],
            LanguageCompletionReason::Stop,
            Usage::default().with_input_tokens(10).with_output_tokens(4),
        )
        .unwrap();
        let terminal_frames = encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(response.clone()),
            }))
            .unwrap();
        assert!(
            terminal_frames
                .iter()
                .filter(|frame| !is_done(frame))
                .all(|frame| {
                    let parsed = frame_json(frame);
                    parsed.get("usage").is_none()
                        && parsed["choices"][0]["delta"].get("annotations").is_none()
                })
        );

        let wire = encode_chat_completions_response(&response, "gpt-5.6").unwrap();
        assert_eq!(
            wire["choices"][0]["message"]["annotations"][0]["url_citation"]["url"],
            "https://example.com/docs"
        );
    }
}
