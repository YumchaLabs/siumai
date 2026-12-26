use std::collections::BTreeMap;
use std::fmt;

use serde_json::{Map, Value};
use siumai_core::{
    ContentPart, DEFAULT_OPAQUE_ITEM_LIMIT, DEFAULT_TOOL_INPUT_BYTE_LIMIT, DecoderLifecycle, Error,
    ErrorKind, ExecutionOwner, LanguageStreamDecoder, LanguageStreamEvent, ModelId,
    OpaqueProviderBudget, OpaqueProviderItem, PartialLanguageOutput, PartialLanguageOutputPart,
    ProviderProvenance, ProviderScope, ResponseDiagnostics, StreamTerminal, Usage, UsageUpdate,
    UsageValue, Warning, WarningKind,
};

use super::compaction::is_signed_compaction;
use super::error::classify_stream_failure;
use super::native_content::{
    caller_is_replayable, is_hosted_tool_use_kind, toolset_name, validate_caller,
};
use super::response::{
    MessagesDecodeMode, StreamResponseParts, build_stream_response, decode_content_block_with_mode,
    decode_refusal_reason, decode_usage,
};
use super::wire::{StreamEventWire, StreamMessageDeltaWire, StreamMessageStartWire, UsageWire};
use super::{MessagesCodecError, OPAQUE_TRUNCATED_TOOL_CALL_KIND};

const MAX_TRUNCATED_TOOL_RAW_ARGUMENTS_BYTES: usize = 64 * 1024;

/// Incremental decoder for already-framed Anthropic Messages SSE data.
///
/// Transport owns SSE framing and passes each `data` payload to [`decode`](LanguageStreamDecoder::decode).
/// The explicit `message_stop` event is the only successful protocol terminal;
/// clean EOF before it is an unexpected-EOF failure.
/// A thinking block requires a signature by `content_block_stop`.
/// Text and tool input deltas are provisional. Tool calls are emitted at message stop
/// after validation. A schema enforcement failure discards all provisional content,
/// including truncated tool input. Token exhaustion can also truncate a tool block.
pub struct MessagesStreamDecoder {
    scope: ProviderScope,
    requested_model: ModelId,
    decode_mode: MessagesDecodeMode,
    lifecycle: DecoderLifecycle,
    started: bool,
    message_id: Option<String>,
    response_model: Option<ModelId>,
    usage: UsageWire,
    stop_reason: Option<String>,
    stop_sequence: Option<String>,
    stop_details: Option<Value>,
    provider_metadata: BTreeMap<String, Value>,
    refusal_event_emitted: bool,
    truncated_tool_input: bool,
    truncated_tool_calls: BTreeMap<u64, PartialLanguageOutputPart>,
    active_blocks: BTreeMap<u64, ActiveBlock>,
    completed_blocks: BTreeMap<u64, Vec<ContentPart>>,
    response_diagnostics: ResponseDiagnostics,
}

impl fmt::Debug for MessagesStreamDecoder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MessagesStreamDecoder")
            .field("decode_mode", &self.decode_mode)
            .field("started", &self.started)
            .field("message_id_present", &self.message_id.is_some())
            .field("response_model_present", &self.response_model.is_some())
            .field("stop_reason_present", &self.stop_reason.is_some())
            .field("stop_sequence_present", &self.stop_sequence.is_some())
            .field("stop_details_present", &self.stop_details.is_some())
            .field("provider_metadata_fields", &self.provider_metadata.len())
            .field(
                "truncated_tool_call_count",
                &self.truncated_tool_calls.len(),
            )
            .field("active_block_count", &self.active_blocks.len())
            .field("completed_block_count", &self.completed_blocks.len())
            .finish()
    }
}

impl MessagesStreamDecoder {
    pub fn new(scope: ProviderScope, requested_model: ModelId) -> Self {
        Self {
            scope,
            requested_model,
            decode_mode: MessagesDecodeMode::Strict,
            lifecycle: DecoderLifecycle::default(),
            started: false,
            message_id: None,
            response_model: None,
            usage: UsageWire::default(),
            stop_reason: None,
            stop_sequence: None,
            stop_details: None,
            provider_metadata: BTreeMap::new(),
            refusal_event_emitted: false,
            truncated_tool_input: false,
            truncated_tool_calls: BTreeMap::new(),
            active_blocks: BTreeMap::new(),
            completed_blocks: BTreeMap::new(),
            response_diagnostics: ResponseDiagnostics::default(),
        }
    }

    pub fn with_decode_mode(mut self, mode: MessagesDecodeMode) -> Self {
        self.decode_mode = mode;
        self
    }

    pub fn with_response_diagnostics(mut self, diagnostics: ResponseDiagnostics) -> Self {
        self.response_diagnostics = diagnostics;
        self
    }

    fn decode_frame(&mut self, frame: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        let trimmed = frame.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if trimmed == "[DONE]" {
            return Err(MessagesCodecError::UnexpectedEof.into());
        }
        let envelope = serde_json::from_str::<Value>(trimmed)
            .map_err(MessagesCodecError::json_decode)
            .map_err(Error::from)?;
        let event = serde_json::from_value::<StreamEventWire>(envelope.clone())
            .map_err(MessagesCodecError::json_decode)
            .map_err(Error::from)?;
        match event.kind.as_str() {
            "message_start" => self.message_start(&event).map_err(Error::from),
            "content_block_start" => self.content_block_start(&event).map_err(Error::from),
            "content_block_delta" => self.content_block_delta(&event).map_err(Error::from),
            "content_block_stop" => self.content_block_stop(&event).map_err(Error::from),
            "message_delta" => self.message_delta(&event).map_err(Error::from),
            "message_stop" => self.message_stop().map_err(Error::from),
            "ping" => Ok(Vec::new()),
            "error" => {
                let error = classify_stream_failure(&envelope, self.response_diagnostics.clone())
                    .map_err(Error::from)?;
                let partial = self.partial_output();
                let terminal = if error.kind() == ErrorKind::Cancelled {
                    StreamTerminal::Cancelled {
                        reason: error.message().to_string(),
                        partial,
                    }
                } else {
                    StreamTerminal::Failed { error, partial }
                };
                Ok(vec![LanguageStreamEvent::Terminal(terminal)])
            }
            _ => match self.decode_mode {
                MessagesDecodeMode::Strict => Err(MessagesCodecError::Unsupported {
                    feature: "this Anthropic Messages stream event",
                }
                .into()),
                MessagesDecodeMode::Lenient => Ok(Vec::new()),
            },
        }
    }

    fn message_start(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, MessagesCodecError> {
        if self.started {
            return Err(MessagesCodecError::ProtocolViolation {
                reason: "stream emitted message_start more than once",
            });
        }
        let message = required_field(event, "message")?;
        let message = serde_json::from_value::<StreamMessageStartWire>(message.clone())
            .map_err(MessagesCodecError::json_decode)?;
        if message.kind != "message" || message.role != "assistant" || message.id.trim().is_empty()
        {
            return Err(MessagesCodecError::ProtocolViolation {
                reason: "message_start did not contain an assistant message identity",
            });
        }
        let model = message.model.map_or_else(
            || Ok(self.requested_model.clone()),
            |model| ModelId::new(model).map_err(MessagesCodecError::InvalidModelId),
        )?;
        self.started = true;
        self.message_id = Some(message.id.clone());
        self.response_model = Some(model.clone());
        self.usage.merge(message.usage);
        self.provider_metadata.extend(message.extra);
        if let Some(stop_sequence) = message.stop_sequence {
            self.stop_sequence = Some(stop_sequence);
        }
        if let Some(stop_details) = message.stop_details {
            decode_refusal_reason(Some(&stop_details))?;
            self.stop_details = Some(stop_details);
        }
        if let Some(stop_reason) = message.stop_reason {
            self.stop_reason = Some(stop_reason);
        }
        Ok(vec![LanguageStreamEvent::Started {
            id: Some(message.id),
            model: Some(model),
        }])
    }

    fn content_block_start(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, MessagesCodecError> {
        self.ensure_started()?;
        let index = required_u64(event, "index")?;
        if self.active_blocks.contains_key(&index) || self.completed_blocks.contains_key(&index) {
            return Err(MessagesCodecError::ProtocolViolation {
                reason: "content block index was reused",
            });
        }
        let value = required_field(event, "content_block")?.clone();
        if let Some(model) = fallback_target_model(&value)? {
            self.response_model = Some(model);
        }
        let block = ActiveBlock::new(index, value)?;
        let events = block.start_events();
        self.active_blocks.insert(index, block);
        Ok(events)
    }

    fn content_block_delta(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, MessagesCodecError> {
        self.ensure_started()?;
        let index = required_u64(event, "index")?;
        let delta = required_field(event, "delta")?;
        let block =
            self.active_blocks
                .get_mut(&index)
                .ok_or(MessagesCodecError::ProtocolViolation {
                    reason: "content delta referenced an unknown block",
                })?;
        block.apply_delta(delta)
    }

    fn content_block_stop(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, MessagesCodecError> {
        self.ensure_started()?;
        let index = required_u64(event, "index")?;
        let block =
            self.active_blocks
                .remove(&index)
                .ok_or(MessagesCodecError::ProtocolViolation {
                    reason: "content stop referenced an unknown block",
                })?;
        self.finalize_block(index, block)
    }

    fn finalize_block(
        &mut self,
        index: u64,
        block: ActiveBlock,
    ) -> Result<Vec<LanguageStreamEvent>, MessagesCodecError> {
        let ending = block.ending_event();
        let truncated_call = block.truncated_tool_call_part();
        let Some(wire_block) = block.into_value()? else {
            self.truncated_tool_input = true;
            if let Some(part) = truncated_call {
                self.truncated_tool_calls.insert(index, part);
            }
            self.completed_blocks.insert(index, Vec::new());
            return Ok(Vec::new());
        };
        let model = self
            .response_model
            .as_ref()
            .ok_or(MessagesCodecError::ProtocolViolation {
                reason: "content block completed before message identity",
            })?;
        let parts =
            decode_content_block_with_mode(&wire_block, &self.scope, model, self.decode_mode)?;
        validate_stream_opaque_budget(&self.completed_blocks, &parts)?;
        let mut events = Vec::new();
        for part in &parts {
            match part {
                ContentPart::Citation(citation) => {
                    events.push(LanguageStreamEvent::Citation(citation.clone()))
                }
                ContentPart::Refusal { reason } => events.push(LanguageStreamEvent::Refusal {
                    reason: reason.clone(),
                }),
                ContentPart::ProviderOpaque(item) => {
                    events.push(LanguageStreamEvent::ProviderOpaque(item.clone()))
                }
                _ => {}
            }
        }
        if let Some(event) = ending {
            events.push(event);
        }
        self.completed_blocks.insert(index, parts);
        Ok(events)
    }

    fn message_delta(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, MessagesCodecError> {
        self.ensure_started()?;
        let delta = serde_json::from_value::<StreamMessageDeltaWire>(
            required_field(event, "delta")?.clone(),
        )
        .map_err(MessagesCodecError::json_decode)?;
        for (key, value) in &event.fields {
            if key != "delta" && key != "usage" {
                self.provider_metadata.insert(key.clone(), value.clone());
            }
        }
        self.provider_metadata.extend(delta.extra);
        if let Some(stop_reason) = delta.stop_reason {
            if self
                .stop_reason
                .as_deref()
                .is_some_and(|existing| existing != stop_reason.as_str())
            {
                return Err(MessagesCodecError::ProtocolViolation {
                    reason: "stream changed its stop reason",
                });
            }
            if stop_reason == "refusal" {
                self.completed_blocks.clear();
                self.truncated_tool_calls.clear();
            }
            self.stop_reason = Some(stop_reason);
            self.discard_invalid_draft();
        }
        if let Some(stop_sequence) = delta.stop_sequence {
            self.stop_sequence = Some(stop_sequence);
        }
        let mut events = Vec::new();
        if let Some(stop_details) = delta.stop_details {
            let refusal_reason = decode_refusal_reason(Some(&stop_details))?;
            self.stop_details = Some(stop_details);
            if self.stop_reason.as_deref() == Some("refusal") && !self.refusal_event_emitted {
                self.refusal_event_emitted = true;
                events.push(LanguageStreamEvent::Refusal {
                    reason: refusal_reason,
                });
            }
        } else if self.stop_reason.as_deref() == Some("refusal") && !self.refusal_event_emitted {
            let refusal_reason = decode_refusal_reason(self.stop_details.as_ref())?;
            self.refusal_event_emitted = true;
            events.push(LanguageStreamEvent::Refusal {
                reason: refusal_reason,
            });
        }
        if let Some(usage) = event.field("usage").filter(|value| !value.is_null()) {
            let usage = serde_json::from_value::<UsageWire>(usage.clone())
                .map_err(MessagesCodecError::json_decode)?;
            self.usage.merge(usage);
        }
        Ok(events)
    }

    fn discard_invalid_draft(&mut self) {
        if self.stop_reason.as_deref() == Some("schema_enforcement_failed") {
            self.truncated_tool_calls.clear();
            // Only validated thinking blocks carry replay state independent of the draft.
            self.completed_blocks.retain(|_, parts| {
                parts.iter().any(|part| match part {
                    ContentPart::ProviderOpaque(item) => {
                        super::response::is_thinking_block(item.data())
                    }
                    _ => false,
                })
            });
        }
    }

    fn message_stop(&mut self) -> Result<Vec<LanguageStreamEvent>, MessagesCodecError> {
        self.ensure_started()?;
        let mut events = Vec::new();
        self.discard_invalid_draft();
        if self.stop_reason.as_deref() == Some("schema_enforcement_failed") {
            self.active_blocks
                .retain(|_, block| !matches!(block, ActiveBlock::ToolUse { .. }));
            self.truncated_tool_input = false;
            self.truncated_tool_calls.clear();
        }
        if !self.active_blocks.is_empty() {
            if self.stop_reason.as_deref() == Some("max_tokens")
                && self
                    .active_blocks
                    .values()
                    .all(|block| matches!(block, ActiveBlock::ToolUse { .. }))
            {
                let pending = std::mem::take(&mut self.active_blocks);
                for (index, block) in pending {
                    events.extend(self.finalize_block(index, block)?);
                }
            } else {
                return Err(MessagesCodecError::ProtocolViolation {
                    reason: "message_stop arrived before all content blocks stopped",
                });
            }
        }
        if self.truncated_tool_input && self.stop_reason.as_deref() != Some("max_tokens") {
            return Err(invalid_tool_json());
        }
        let id = self
            .message_id
            .take()
            .ok_or(MessagesCodecError::ProtocolViolation {
                reason: "message_stop omitted message identity",
            })?;
        let model = self
            .response_model
            .take()
            .ok_or(MessagesCodecError::ProtocolViolation {
                reason: "message_stop omitted model identity",
            })?;
        let mut warnings = Vec::new();
        if self.stop_reason.as_deref() == Some("max_tokens") && self.truncated_tool_input {
            let truncated = std::mem::take(&mut self.truncated_tool_calls);
            for (index, part) in truncated {
                let item = retain_truncated_tool_call(&part, &self.scope, &model)?;
                let parts = vec![ContentPart::ProviderOpaque(item.clone())];
                validate_stream_opaque_budget(&self.completed_blocks, &parts)?;
                events.push(LanguageStreamEvent::ProviderOpaque(item));
                self.completed_blocks.insert(index, parts);
            }
            warnings.push(Warning::new(
                WarningKind::PartialResult,
                "Anthropic Messages truncated a tool call because max_tokens was reached",
            ));
        }
        let content = std::mem::take(&mut self.completed_blocks)
            .into_values()
            .flatten()
            .collect();
        let refusal_reason = if self.stop_reason.as_deref() == Some("refusal") {
            decode_refusal_reason(self.stop_details.as_ref())?
        } else {
            None
        };
        if self.stop_reason.as_deref() == Some("refusal") && !self.refusal_event_emitted {
            self.refusal_event_emitted = true;
            events.push(LanguageStreamEvent::Refusal {
                reason: refusal_reason,
            });
        }
        let response = build_stream_response(StreamResponseParts {
            id,
            model,
            stop_reason: self.stop_reason.as_deref(),
            stop_sequence: self.stop_sequence.take(),
            stop_details: self.stop_details.take(),
            content,
            warnings,
            usage_wire: &self.usage,
            provider: std::mem::take(&mut self.provider_metadata),
        })?;
        // Only the terminal response can confirm that strict tool inputs are usable.
        for part in response.content() {
            if let ContentPart::ToolCall(call) = part {
                events.push(LanguageStreamEvent::ToolCall(call.clone()));
            }
        }
        let usage = response.usage().clone();
        events.push(LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage)));
        events.push(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        }));
        Ok(events)
    }

    fn ensure_started(&self) -> Result<(), MessagesCodecError> {
        if self.started {
            Ok(())
        } else {
            Err(MessagesCodecError::ProtocolViolation {
                reason: "stream content arrived before message_start",
            })
        }
    }

    fn partial_output(&self) -> Option<PartialLanguageOutput> {
        let mut by_index = BTreeMap::<u64, Vec<PartialLanguageOutputPart>>::new();
        for (index, parts) in &self.completed_blocks {
            let parts = parts.iter().filter_map(partial_part).collect::<Vec<_>>();
            if !parts.is_empty() {
                by_index.insert(*index, parts);
            }
        }
        for (index, part) in &self.truncated_tool_calls {
            by_index.insert(*index, vec![part.clone()]);
        }
        for (index, block) in &self.active_blocks {
            let parts = block.partial_parts();
            if !parts.is_empty() {
                by_index.insert(*index, parts);
            }
        }
        let content = by_index.into_values().flatten().collect::<Vec<_>>();
        let usage = decode_usage(&self.usage);
        if content.is_empty() && !usage_observed(&usage) {
            return None;
        }
        PartialLanguageOutput::new(content, usage).ok()
    }
}

fn partial_part(part: &ContentPart) -> Option<PartialLanguageOutputPart> {
    match part {
        ContentPart::Text { text } => Some(PartialLanguageOutputPart::Text { text: text.clone() }),
        ContentPart::Reasoning { text } => {
            Some(PartialLanguageOutputPart::Reasoning { text: text.clone() })
        }
        ContentPart::Refusal { reason } => Some(PartialLanguageOutputPart::Refusal {
            reason: reason.clone(),
        }),
        ContentPart::Media(_)
        | ContentPart::Citation(_)
        | ContentPart::ToolCall(_)
        | ContentPart::ToolResult(_)
        | ContentPart::ProviderOpaque(_) => None,
        _ => None,
    }
}

fn usage_observed(usage: &Usage) -> bool {
    [
        usage.input_tokens,
        usage.output_tokens,
        usage.total_tokens,
        usage.reasoning_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
        usage.audio_input_tokens,
        usage.audio_output_tokens,
        usage.orchestration_tokens,
    ]
    .into_iter()
    .any(|value| matches!(value, UsageValue::Known(_)))
}

fn fallback_target_model(value: &Value) -> Result<Option<ModelId>, MessagesCodecError> {
    let Some(object) = value.as_object() else {
        return Ok(None);
    };
    if object.get("type").and_then(Value::as_str) != Some("fallback") {
        return Ok(None);
    }
    let target = object.get("to").and_then(Value::as_object).ok_or(
        MessagesCodecError::ProtocolViolation {
            reason: "fallback block omitted its target model",
        },
    )?;
    let Some(model) = target.get("model").and_then(Value::as_str) else {
        return Err(MessagesCodecError::ProtocolViolation {
            reason: "fallback block omitted its target model",
        });
    };
    ModelId::new(model)
        .map(Some)
        .map_err(MessagesCodecError::InvalidModelId)
}

impl LanguageStreamDecoder for MessagesStreamDecoder {
    type ProtocolFrame = str;

    fn set_response_diagnostics(&mut self, diagnostics: ResponseDiagnostics) {
        self.response_diagnostics = diagnostics;
    }

    fn decode(&mut self, frame: &Self::ProtocolFrame) -> Result<Vec<LanguageStreamEvent>, Error> {
        self.lifecycle
            .ensure_decode_allowed()
            .map_err(Error::from)?;
        let events = self.decode_frame(frame)?;
        self.lifecycle.record(&events).map_err(Error::from)?;
        Ok(events)
    }

    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        if self.lifecycle.begin_finish().map_err(Error::from)? {
            Ok(Vec::new())
        } else {
            Err(MessagesCodecError::UnexpectedEof.into())
        }
    }

    fn terminal_seen(&self) -> bool {
        self.lifecycle.terminal_seen()
    }
}

enum ActiveBlock {
    Text {
        index: u64,
        object: Map<String, Value>,
        text: String,
    },
    Thinking {
        index: u64,
        object: Map<String, Value>,
        thinking: String,
        signature: String,
    },
    Compaction {
        object: Map<String, Value>,
        content: Option<String>,
        encrypted_content: Option<String>,
        signed: bool,
    },
    ToolUse {
        object: Map<String, Value>,
        id: String,
        name: String,
        initial_input: Option<Value>,
        partial_input: String,
    },
    ProviderToolUse {
        object: Map<String, Value>,
        initial_input: Option<Value>,
        partial_input: String,
    },
    Static {
        object: Map<String, Value>,
    },
}

fn validate_stream_opaque_budget(
    completed: &BTreeMap<u64, Vec<ContentPart>>,
    current: &[ContentPart],
) -> Result<(), MessagesCodecError> {
    OpaqueProviderBudget::default()
        .validate(
            completed
                .values()
                .flatten()
                .chain(current)
                .filter_map(|part| match part {
                    ContentPart::ProviderOpaque(item) => Some(item),
                    _ => None,
                }),
        )
        .map_err(MessagesCodecError::InvalidOpaqueItem)
}

impl ActiveBlock {
    fn new(index: u64, value: Value) -> Result<Self, MessagesCodecError> {
        let object = value
            .as_object()
            .cloned()
            .ok_or(MessagesCodecError::ProtocolViolation {
                reason: "content_block_start contained a non-object block",
            })?;
        let kind = object.get("type").and_then(Value::as_str).ok_or(
            MessagesCodecError::ProtocolViolation {
                reason: "content_block_start omitted its block type",
            },
        )?;
        match kind {
            "text" => Ok(Self::Text {
                index,
                text: object
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                object,
            }),
            "thinking" => {
                let signature = match object.get("signature") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(signature)) => signature.clone(),
                    Some(_) => {
                        return Err(MessagesCodecError::ProtocolViolation {
                            reason: "streamed thinking signature was not a string",
                        });
                    }
                };
                Ok(Self::Thinking {
                    index,
                    thinking: object
                        .get("thinking")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    signature,
                    object,
                })
            }
            "compaction" => {
                let content = match object.get("content") {
                    Some(Value::Null) => None,
                    Some(Value::String(content)) => Some(content.clone()),
                    Some(_) => {
                        return Err(MessagesCodecError::ProtocolViolation {
                            reason: "streamed compaction block content was not a string",
                        });
                    }
                    None => {
                        return Err(MessagesCodecError::ProtocolViolation {
                            reason: "streamed compaction block omitted its content",
                        });
                    }
                };
                let encrypted_content = optional_nullable_string(
                    &object,
                    "encrypted_content",
                    "streamed compaction block encrypted_content was not a string or null",
                )?;
                ensure_compaction_state_bound(
                    content.as_ref().map_or(0, String::len),
                    encrypted_content.as_ref().map_or(0, String::len),
                )?;
                Ok(Self::Compaction {
                    object,
                    content,
                    encrypted_content,
                    signed: is_signed_compaction(&value),
                })
            }
            "tool_use" => {
                let id = required_object_string(&object, "id")?.to_string();
                let name = required_object_string(&object, "name")?.to_string();
                let caller = validate_caller(&object)?;
                let toolset = toolset_name(&object)?;
                let initial_input = object.get("input").cloned();
                ensure_initial_tool_input_bound(initial_input.as_ref())?;
                if toolset.is_none() && caller_is_replayable(caller) {
                    Ok(Self::ToolUse {
                        object,
                        id,
                        name,
                        initial_input,
                        partial_input: String::new(),
                    })
                } else {
                    Ok(Self::ProviderToolUse {
                        object,
                        initial_input,
                        partial_input: String::new(),
                    })
                }
            }
            kind if is_hosted_tool_use_kind(kind) => {
                required_object_string(&object, "id")?;
                required_object_string(&object, "name")?;
                if kind == "mcp_tool_use" {
                    required_object_string(&object, "server_name")?;
                }
                validate_caller(&object)?;
                let initial_input = object.get("input").cloned();
                ensure_initial_tool_input_bound(initial_input.as_ref())?;
                Ok(Self::ProviderToolUse {
                    object,
                    initial_input,
                    partial_input: String::new(),
                })
            }
            _ => Ok(Self::Static { object }),
        }
    }

    fn start_events(&self) -> Vec<LanguageStreamEvent> {
        match self {
            Self::Text { index, text, .. } => {
                let id = block_id("text", *index);
                let mut events = vec![LanguageStreamEvent::TextStart { id: id.clone() }];
                if !text.is_empty() {
                    events.push(LanguageStreamEvent::TextDelta {
                        id,
                        delta: text.clone(),
                    });
                }
                events
            }
            Self::Thinking {
                index, thinking, ..
            } => {
                let id = block_id("thinking", *index);
                let mut events = vec![LanguageStreamEvent::ReasoningStart { id: id.clone() }];
                if !thinking.is_empty() {
                    events.push(LanguageStreamEvent::ReasoningDelta {
                        id,
                        delta: thinking.clone(),
                    });
                }
                events
            }
            Self::Compaction { .. } => Vec::new(),
            Self::ToolUse { id, name, .. } => vec![LanguageStreamEvent::ToolInputStart {
                id: id.clone(),
                name: name.clone(),
                owner: ExecutionOwner::Local,
            }],
            Self::ProviderToolUse { .. } | Self::Static { .. } => Vec::new(),
        }
    }

    fn apply_delta(
        &mut self,
        delta: &Value,
    ) -> Result<Vec<LanguageStreamEvent>, MessagesCodecError> {
        let object = delta
            .as_object()
            .ok_or(MessagesCodecError::ProtocolViolation {
                reason: "content block delta was not an object",
            })?;
        let kind = required_object_string(object, "type")?;
        match (self, kind) {
            (Self::Text { index, text, .. }, "text_delta") => {
                let delta = required_object_str(object, "text")?;
                if delta.is_empty() {
                    return Ok(Vec::new());
                }
                text.push_str(delta);
                Ok(vec![LanguageStreamEvent::TextDelta {
                    id: block_id("text", *index),
                    delta: delta.to_string(),
                }])
            }
            (Self::Text { object: block, .. }, "citations_delta") => {
                let citation = object.get("citation").cloned().ok_or(
                    MessagesCodecError::ProtocolViolation {
                        reason: "citations_delta omitted its citation",
                    },
                )?;
                if block.get("citations").is_some_and(Value::is_null) {
                    block.remove("citations");
                }
                let citations = block
                    .entry("citations".to_string())
                    .or_insert_with(|| Value::Array(Vec::new()))
                    .as_array_mut()
                    .ok_or(MessagesCodecError::ProtocolViolation {
                        reason: "streamed text citations were not an array",
                    })?;
                citations.push(citation);
                Ok(Vec::new())
            }
            (
                Self::Thinking {
                    index, thinking, ..
                },
                "thinking_delta",
            ) => {
                let delta = required_object_str(object, "thinking")?;
                if delta.is_empty() {
                    return Ok(Vec::new());
                }
                thinking.push_str(delta);
                Ok(vec![LanguageStreamEvent::ReasoningDelta {
                    id: block_id("thinking", *index),
                    delta: delta.to_string(),
                }])
            }
            (Self::Thinking { signature, .. }, "signature_delta") => {
                signature.push_str(required_object_str(object, "signature")?);
                Ok(Vec::new())
            }
            (
                Self::Compaction {
                    object: block,
                    content,
                    encrypted_content,
                    signed,
                },
                "compaction_delta",
            ) => {
                if *signed {
                    return Err(MessagesCodecError::ProtocolViolation {
                        reason: "signed compaction block received a trailing delta",
                    });
                }
                let encrypted_observed = object.contains_key("encrypted_content");
                let content_delta = match object.get("content") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(content)) => Some(content.as_str()),
                    Some(_) => {
                        return Err(MessagesCodecError::ProtocolViolation {
                            reason: "compaction_delta content was not a string or null",
                        });
                    }
                };
                let encrypted_delta = match object.get("encrypted_content") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(content)) => Some(content.as_str()),
                    Some(_) => {
                        return Err(MessagesCodecError::ProtocolViolation {
                            reason: "compaction_delta encrypted_content was not a string or null",
                        });
                    }
                };
                let content_len = content
                    .as_ref()
                    .map_or(0, String::len)
                    .checked_add(content_delta.map_or(0, str::len))
                    .ok_or(MessagesCodecError::ProtocolViolation {
                        reason: "streamed compaction state exceeded its retained-state bound",
                    })?;
                let encrypted_len = encrypted_delta
                    .map(str::len)
                    .unwrap_or_else(|| encrypted_content.as_ref().map_or(0, String::len));
                ensure_compaction_state_bound(content_len, encrypted_len)?;

                if let Some(delta) = content_delta {
                    content.get_or_insert_with(String::new).push_str(delta);
                }
                if encrypted_observed {
                    match encrypted_delta {
                        // Anthropic's stream accumulator treats this as the
                        // latest complete opaque blob, not a text fragment.
                        Some(delta) => *encrypted_content = Some(delta.to_string()),
                        None => {
                            *encrypted_content = None;
                            block.insert("encrypted_content".to_string(), Value::Null);
                        }
                    }
                }
                Ok(Vec::new())
            }
            (
                Self::ToolUse {
                    id, partial_input, ..
                },
                "input_json_delta",
            ) => {
                let delta = required_object_str(object, "partial_json")?;
                if delta.is_empty() {
                    return Ok(Vec::new());
                }
                append_tool_input(partial_input, delta)?;
                Ok(vec![LanguageStreamEvent::ToolInputDelta {
                    id: id.clone(),
                    delta: delta.to_string(),
                }])
            }
            (Self::ProviderToolUse { partial_input, .. }, "input_json_delta") => {
                let delta = required_object_str(object, "partial_json")?;
                if delta.is_empty() {
                    return Ok(Vec::new());
                }
                append_tool_input(partial_input, delta)?;
                Ok(Vec::new())
            }
            (Self::Static { .. }, _) => Err(MessagesCodecError::Unsupported {
                feature: "deltas for this native Anthropic content block",
            }),
            _ => Err(MessagesCodecError::ProtocolViolation {
                reason: "content delta type did not match its active block",
            }),
        }
    }

    fn ending_event(&self) -> Option<LanguageStreamEvent> {
        match self {
            Self::Text { index, .. } => Some(LanguageStreamEvent::TextEnd {
                id: block_id("text", *index),
            }),
            Self::Thinking { index, .. } => Some(LanguageStreamEvent::ReasoningEnd {
                id: block_id("thinking", *index),
            }),
            Self::Compaction { .. }
            | Self::ToolUse { .. }
            | Self::ProviderToolUse { .. }
            | Self::Static { .. } => None,
        }
    }

    fn truncated_tool_call_part(&self) -> Option<PartialLanguageOutputPart> {
        match self {
            Self::ToolUse {
                id,
                name,
                partial_input,
                ..
            } => Some(PartialLanguageOutputPart::TruncatedToolCall {
                call_id: Some(id.clone()),
                name: name.clone(),
                raw_arguments: bounded_raw_arguments(partial_input),
            }),
            _ => None,
        }
    }

    fn partial_parts(&self) -> Vec<PartialLanguageOutputPart> {
        match self {
            Self::Text { text, .. } if !text.is_empty() => {
                vec![PartialLanguageOutputPart::Text { text: text.clone() }]
            }
            Self::Thinking { thinking, .. } if !thinking.is_empty() => {
                vec![PartialLanguageOutputPart::Reasoning {
                    text: thinking.clone(),
                }]
            }
            Self::ToolUse {
                id,
                name,
                partial_input,
                ..
            } if !partial_input.is_empty() => vec![PartialLanguageOutputPart::TruncatedToolCall {
                call_id: Some(id.clone()),
                name: name.clone(),
                raw_arguments: bounded_raw_arguments(partial_input),
            }],
            Self::Static { object }
                if object.get("type").and_then(Value::as_str) == Some("refusal") =>
            {
                vec![PartialLanguageOutputPart::Refusal {
                    reason: object
                        .get("refusal")
                        .or_else(|| object.get("reason"))
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                }]
            }
            Self::Text { .. }
            | Self::Thinking { .. }
            | Self::Compaction { .. }
            | Self::ToolUse { .. }
            | Self::ProviderToolUse { .. }
            | Self::Static { .. } => Vec::new(),
        }
    }

    fn into_value(mut self) -> Result<Option<Value>, MessagesCodecError> {
        let object = match &mut self {
            Self::Text { object, text, .. } => {
                object.insert("text".to_string(), Value::String(std::mem::take(text)));
                std::mem::take(object)
            }
            Self::Thinking {
                object,
                thinking,
                signature,
                ..
            } => {
                object.insert(
                    "thinking".to_string(),
                    Value::String(std::mem::take(thinking)),
                );
                object.insert(
                    "signature".to_string(),
                    Value::String(std::mem::take(signature)),
                );
                std::mem::take(object)
            }
            Self::Compaction {
                object,
                content,
                encrypted_content,
                ..
            } => {
                object.insert(
                    "content".to_string(),
                    content.take().map_or(Value::Null, Value::String),
                );
                if let Some(encrypted_content) = encrypted_content.take() {
                    object.insert(
                        "encrypted_content".to_string(),
                        Value::String(encrypted_content),
                    );
                }
                std::mem::take(object)
            }
            Self::ToolUse {
                object,
                initial_input,
                partial_input,
                ..
            } => {
                let Some(input) = assemble_tool_input(initial_input, partial_input)? else {
                    return Ok(None);
                };
                object.insert("input".to_string(), input);
                std::mem::take(object)
            }
            Self::ProviderToolUse {
                object,
                initial_input,
                partial_input,
            } => {
                let Some(input) = assemble_tool_input(initial_input, partial_input)? else {
                    return Ok(None);
                };
                object.insert("input".to_string(), input);
                std::mem::take(object)
            }
            Self::Static { object } => std::mem::take(object),
        };
        Ok(Some(Value::Object(object)))
    }
}

fn assemble_tool_input(
    initial_input: &mut Option<Value>,
    partial_input: &str,
) -> Result<Option<Value>, MessagesCodecError> {
    if partial_input.is_empty() {
        return initial_input
            .take()
            .map(Some)
            .ok_or(MessagesCodecError::ProtocolViolation {
                reason: "streamed tool input was omitted",
            });
    }
    if initial_input
        .as_ref()
        .is_some_and(|value| !value.as_object().is_some_and(Map::is_empty))
    {
        return Err(MessagesCodecError::ProtocolViolation {
            reason: "tool input mixed a populated start value with JSON deltas",
        });
    }
    match serde_json::from_str(partial_input) {
        Ok(input) => Ok(Some(input)),
        Err(error) if error.is_eof() => Ok(None),
        Err(_) => Err(invalid_tool_json()),
    }
}

fn invalid_tool_json() -> MessagesCodecError {
    MessagesCodecError::ProtocolViolation {
        reason: "streamed tool input was not valid JSON",
    }
}

fn bounded_raw_arguments(raw: &str) -> String {
    if raw.len() <= MAX_TRUNCATED_TOOL_RAW_ARGUMENTS_BYTES {
        return raw.to_string();
    }
    let mut end = MAX_TRUNCATED_TOOL_RAW_ARGUMENTS_BYTES;
    while !raw.is_char_boundary(end) {
        end -= 1;
    }
    raw[..end].to_string()
}

fn retain_truncated_tool_call(
    part: &PartialLanguageOutputPart,
    scope: &ProviderScope,
    model: &ModelId,
) -> Result<OpaqueProviderItem, MessagesCodecError> {
    let provenance = ProviderProvenance::from_scope(scope, model.clone())
        .map_err(MessagesCodecError::InvalidProvenance)?;
    let data = serde_json::to_value(part).map_err(MessagesCodecError::JsonEncode)?;
    let mut builder =
        OpaqueProviderItem::builder(provenance, OPAQUE_TRUNCATED_TOOL_CALL_KIND, data);
    if let PartialLanguageOutputPart::TruncatedToolCall {
        call_id: Some(call_id),
        ..
    } = part
    {
        builder = builder.item_id(call_id.as_str());
    }
    builder
        .build()
        .map_err(MessagesCodecError::InvalidOpaqueItem)
}

fn ensure_initial_tool_input_bound(input: Option<&Value>) -> Result<(), MessagesCodecError> {
    let Some(input) = input else {
        return Ok(());
    };
    let input_bytes = serde_json::to_vec(input)
        .map_err(MessagesCodecError::JsonEncode)?
        .len();
    if input_bytes > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
        return Err(MessagesCodecError::ToolInputTooLarge {
            maximum: DEFAULT_TOOL_INPUT_BYTE_LIMIT,
        });
    }
    Ok(())
}

fn ensure_compaction_state_bound(
    content_bytes: usize,
    encrypted_content_bytes: usize,
) -> Result<(), MessagesCodecError> {
    if content_bytes
        .checked_add(encrypted_content_bytes)
        .is_none_or(|actual| actual > DEFAULT_OPAQUE_ITEM_LIMIT)
    {
        return Err(MessagesCodecError::ProtocolViolation {
            reason: "streamed compaction state exceeded its retained-state bound",
        });
    }
    Ok(())
}

fn optional_nullable_string(
    object: &Map<String, Value>,
    field: &str,
    reason: &'static str,
) -> Result<Option<String>, MessagesCodecError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(MessagesCodecError::ProtocolViolation { reason }),
    }
}

fn append_tool_input(buffer: &mut String, delta: &str) -> Result<(), MessagesCodecError> {
    if buffer
        .len()
        .checked_add(delta.len())
        .is_none_or(|total| total > DEFAULT_TOOL_INPUT_BYTE_LIMIT)
    {
        return Err(MessagesCodecError::ToolInputTooLarge {
            maximum: DEFAULT_TOOL_INPUT_BYTE_LIMIT,
        });
    }
    buffer.push_str(delta);
    Ok(())
}

fn required_field<'a>(
    event: &'a StreamEventWire,
    field: &'static str,
) -> Result<&'a Value, MessagesCodecError> {
    event
        .field(field)
        .ok_or(MessagesCodecError::ProtocolViolation {
            reason: "stream event omitted a required field",
        })
}

fn required_u64(event: &StreamEventWire, field: &'static str) -> Result<u64, MessagesCodecError> {
    required_field(event, field)?
        .as_u64()
        .ok_or(MessagesCodecError::ProtocolViolation {
            reason: "stream event field was not an unsigned integer",
        })
}

fn required_object_str<'a>(
    object: &'a Map<String, Value>,
    field: &'static str,
) -> Result<&'a str, MessagesCodecError> {
    object
        .get(field)
        .and_then(Value::as_str)
        .ok_or(MessagesCodecError::ProtocolViolation {
            reason: "stream object omitted a required string field",
        })
}

fn required_object_string<'a>(
    object: &'a Map<String, Value>,
    field: &'static str,
) -> Result<&'a str, MessagesCodecError> {
    required_object_str(object, field)
        .ok()
        .filter(|value| !value.is_empty())
        .ok_or(MessagesCodecError::ProtocolViolation {
            reason: "stream object omitted a required string field",
        })
}

fn block_id(kind: &str, index: u64) -> String {
    format!("{kind}-{index}")
}
