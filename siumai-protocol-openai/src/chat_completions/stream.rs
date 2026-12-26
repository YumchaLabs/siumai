use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};
use siumai_core::{
    Citation, ContentPart, DEFAULT_OPAQUE_ITEM_LIMIT,
    DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT, DEFAULT_TOOL_INPUT_BYTE_LIMIT,
    DecoderLifecycle, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageStreamDecoder, LanguageStreamEvent, LanguageTermination, ModelId,
    PartialLanguageOutput, PartialLanguageOutputPart, ProviderScope, ResponseDiagnostics,
    StreamTerminal, ToolCall, Usage, UsageUpdate, Warning,
};

use crate::openai_error::{SanitizedJsonError, classify_stream_error};

use super::dialect::{ContentThinkingMode, ReasoningTokenAccounting};
use super::reasoning::{
    ReasoningDetailsAccumulator, merge_tool_call_extra_content, preserve_tool_call_extra_content,
};
use super::response::{
    build_response, decode_citations, decode_finish_reason, decode_usage, extract_thinking_text,
    has_audio_output, merge_response_metadata, merge_usage, parse_model, parse_tool_arguments,
    preserve_audio_usage_scope, protocol_error, reasoning_text, reject_legacy_function_call,
    sanitize_citation_bounds, selected_response_metadata, synthesize_fallback_tool_call_id,
    with_refusal_termination,
};
use super::wire::{ChatStreamChunkWire, ToolCallDeltaWire, UsageWire, WireMessageContent};
use super::{
    ChatCompletionsDialect, ChatCompletionsStreamEndPolicy, ChatCompletionsStreamIdentityPolicy,
};

const MAX_STREAM_TOOL_CALLS: usize = 256;

#[derive(Debug, Default)]
struct RawStreamUsageState {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
}

impl RawStreamUsageState {
    fn observe_and_reconcile(
        &mut self,
        wire: &UsageWire,
        accounting: ReasoningTokenAccounting,
        usage: &mut Usage,
    ) {
        if let Some(prompt) = wire.prompt_tokens {
            self.prompt_tokens = Some(prompt);
        }
        if let Some(completion) = wire.completion_tokens {
            self.completion_tokens = Some(completion);
        }
        if let Some(total) = wire.total_tokens {
            self.total_tokens = Some(total);
        }
        if let Some(reasoning) = wire
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens)
        {
            self.reasoning_tokens = Some(reasoning);
        }
        if accounting == ReasoningTokenAccounting::ExcludedFromCompletion {
            if let (Some(completion), Some(reasoning)) =
                (self.completion_tokens, self.reasoning_tokens)
                && let Some(adjusted) = completion.checked_add(reasoning)
            {
                usage.output_tokens = siumai_core::UsageValue::Known(adjusted);
            }
            if let (Some(total), Some(reasoning)) = (self.total_tokens, self.reasoning_tokens)
                && self
                    .prompt_tokens
                    .zip(self.completion_tokens)
                    .and_then(|(prompt, completion)| prompt.checked_add(completion))
                    == Some(total)
                && let Some(adjusted) = total.checked_add(reasoning)
            {
                usage.total_tokens = siumai_core::UsageValue::Known(adjusted);
            }
            crate::usage::record_token_breakdown(usage);
        }
    }
}

/// Stateful Chat Completions stream decoder.
///
/// SSE framing remains transport-owned. This decoder owns protocol identity,
/// delta assembly, tool JSON finalization, usage, and the unique terminal event.
pub struct ChatCompletionsStreamDecoder {
    scope: ProviderScope,
    requested_model: ModelId,
    dialect: ChatCompletionsDialect,
    lifecycle: DecoderLifecycle,
    started: bool,
    response_id: Option<String>,
    response_model: Option<ModelId>,
    text: String,
    text_started: bool,
    reasoning: String,
    reasoning_started: bool,
    reasoning_details: Option<ReasoningDetailsAccumulator>,
    refusals: Vec<Option<String>>,
    citations: Vec<Citation>,
    tools: BTreeMap<u32, ToolAssembly>,
    next_auto_tool_index: u32,
    order: Vec<ContentOrder>,
    usage: Usage,
    raw_usage: RawStreamUsageState,
    audio_output_observed: bool,
    streamed_logprobs: Option<Value>,
    streamed_logprobs_bytes: usize,
    streamed_audio: Option<Map<String, Value>>,
    streamed_audio_bytes: usize,
    response_metadata: BTreeMap<String, Value>,
    warnings: Vec<Warning>,
    response_id_drift_warned: bool,
    model_id_drift_warned: bool,
    termination: Option<LanguageTermination>,
    response_diagnostics: ResponseDiagnostics,
}

impl std::fmt::Debug for ChatCompletionsStreamDecoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ChatCompletionsStreamDecoder")
            .field("scope", &self.scope)
            .field("requested_model", &self.requested_model)
            .field("started", &self.started)
            .field("terminal", &self.lifecycle.terminal_seen())
            .field("finished", &self.lifecycle.finish_seen())
            .field("text_bytes", &self.text.len())
            .field("reasoning_bytes", &self.reasoning.len())
            .field("has_reasoning_details", &self.reasoning_details.is_some())
            .field("refusal_count", &self.refusals.len())
            .field("tool_count", &self.tools.len())
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContentOrder {
    Text,
    Reasoning,
    ReasoningDetails,
    Refusal(usize),
    Tool(u32),
}

#[derive(Debug, Default)]
struct ToolAssembly {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    extra_content: Option<Value>,
    start_emitted: bool,
}

impl ChatCompletionsStreamDecoder {
    pub fn new(
        scope: ProviderScope,
        requested_model: ModelId,
        dialect: ChatCompletionsDialect,
    ) -> Self {
        Self {
            scope,
            requested_model,
            dialect,
            lifecycle: DecoderLifecycle::default(),
            started: false,
            response_id: None,
            response_model: None,
            text: String::new(),
            text_started: false,
            reasoning: String::new(),
            reasoning_started: false,
            reasoning_details: None,
            refusals: Vec::new(),
            citations: Vec::new(),
            tools: BTreeMap::new(),
            next_auto_tool_index: 0,
            order: Vec::new(),
            usage: Usage::default(),
            raw_usage: RawStreamUsageState::default(),
            audio_output_observed: false,
            streamed_logprobs: None,
            streamed_logprobs_bytes: 0,
            streamed_audio: None,
            streamed_audio_bytes: 0,
            response_metadata: BTreeMap::new(),
            warnings: Vec::new(),
            response_id_drift_warned: false,
            model_id_drift_warned: false,
            termination: None,
            response_diagnostics: ResponseDiagnostics::default(),
        }
    }

    pub fn with_response_diagnostics(mut self, diagnostics: ResponseDiagnostics) -> Self {
        self.response_diagnostics = diagnostics;
        self
    }

    /// Decode one framed SSE `data` value.
    pub fn decode(&mut self, data: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        <Self as LanguageStreamDecoder>::decode(self, data)
    }

    /// Signal clean SSE EOF and finalize the protocol lifecycle.
    pub fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        <Self as LanguageStreamDecoder>::finish(self)
    }

    pub fn terminal_seen(&self) -> bool {
        <Self as LanguageStreamDecoder>::terminal_seen(self)
    }

    fn decode_frame(&mut self, data: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        self.dialect
            .validate_reasoning_configuration()
            .map_err(|source| {
                Error::new(
                    ErrorKind::Configuration,
                    "Chat Completions reasoning dialect configuration is invalid",
                )
                .with_source(source)
            })?;
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if trimmed == "[DONE]" {
            return self.complete();
        }

        let value = serde_json::from_str::<Value>(data).map_err(stream_json_error)?;
        if value.get("error").is_some_and(|error| !error.is_null())
            || value.get("type").and_then(Value::as_str) == Some("error")
        {
            let error = classify_stream_error(
                &value,
                self.response_diagnostics.clone(),
                "provider reported an error after establishing the Chat Completions stream",
            );
            let partial = self.partial_output();
            let terminal = if error.kind() == ErrorKind::Cancelled {
                StreamTerminal::Cancelled {
                    reason: "provider cancelled the Chat Completions stream".to_string(),
                    partial,
                }
            } else {
                StreamTerminal::Failed { error, partial }
            };
            return Ok(vec![LanguageStreamEvent::Terminal(terminal)]);
        }
        let chunk =
            serde_json::from_value::<ChatStreamChunkWire>(value).map_err(stream_json_error)?;
        let mut events = Vec::new();
        self.observe_identity(&chunk, &mut events)?;
        merge_response_metadata(&mut self.response_metadata, chunk.extra)?;

        if chunk.choices.len() > 1
            || chunk
                .choices
                .first()
                .is_some_and(|choice| choice.index != 0)
        {
            return Err(protocol_error(
                "Chat Completions stream must contain at most choice index zero",
            ));
        }

        let mut choice = chunk.choices.into_iter().next();
        self.audio_output_observed |= choice
            .as_ref()
            .is_some_and(|choice| has_audio_output(&choice.delta.extra));
        let usage = chunk.usage.or_else(|| {
            self.dialect
                .supports_stream_choice_usage()
                .then(|| choice.as_mut().and_then(|choice| choice.usage.take()))
                .flatten()
        });
        if let Some(usage) = usage {
            let update = decode_usage(usage.clone(), &self.dialect)?;
            merge_usage(&mut self.usage, update);
            self.raw_usage.observe_and_reconcile(
                &usage,
                self.dialect.reasoning_token_accounting(),
                &mut self.usage,
            );
            preserve_audio_usage_scope(&mut self.usage, self.audio_output_observed);
            events.push(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                self.usage.clone(),
            )));
        } else {
            preserve_audio_usage_scope(&mut self.usage, self.audio_output_observed);
        }
        let Some(choice) = choice else {
            return Ok(events);
        };

        reject_legacy_function_call(&choice.delta.extra)?;
        if let Some(logprobs) = choice.logprobs.filter(|value| !value.is_null()) {
            accumulate_logprobs(
                &mut self.streamed_logprobs,
                &mut self.streamed_logprobs_bytes,
                logprobs,
            )?;
        }
        if let Some(audio) = choice
            .delta
            .extra
            .get("audio")
            .filter(|value| !value.is_null())
        {
            accumulate_audio(
                &mut self.streamed_audio,
                &mut self.streamed_audio_bytes,
                audio,
            )?;
        }
        if let Some(delta) = reasoning_text(&choice.delta.extra, &self.dialect)? {
            self.push_reasoning_delta(delta, &mut events);
        }
        if let Some(content) = choice.delta.content {
            match content {
                WireMessageContent::Text(delta) => {
                    if !delta.is_empty() {
                        self.push_text_delta(delta, &mut events);
                    }
                }
                WireMessageContent::Parts(parts) => {
                    for part in parts {
                        let Some(object) = part.as_object() else {
                            continue;
                        };
                        match object.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                if let Some(delta) = object
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .filter(|text| !text.is_empty())
                                {
                                    self.push_text_delta(delta.to_owned(), &mut events);
                                }
                            }
                            Some("thinking")
                                if self.dialect.content_thinking_mode()
                                    != ContentThinkingMode::Disabled =>
                            {
                                if let Some(delta) =
                                    extract_thinking_text(object).filter(|text| !text.is_empty())
                                {
                                    self.push_reasoning_delta(&delta, &mut events);
                                }
                            }
                            Some("refusal") => {
                                if let Some(reason) = object.get("refusal").and_then(Value::as_str)
                                {
                                    self.push_refusal_delta(reason.to_owned(), &mut events);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if let Some(annotations) = choice.delta.extra.get("annotations") {
            decode_citations(annotations, &mut self.citations)?;
        }
        if let Some(field) = self.dialect.reasoning_details_field()
            && let Some(value) = choice.delta.extra.get(field)
            && !value.is_null()
        {
            let was_empty = self.reasoning_details.is_none();
            let accumulator = self
                .reasoning_details
                .get_or_insert_with(ReasoningDetailsAccumulator::default);
            accumulator.push(value)?;
            if was_empty {
                self.order.push(ContentOrder::ReasoningDetails);
            }
        }
        if let Some(reason) = choice.delta.refusal {
            self.push_refusal_delta(reason, &mut events);
        }
        for call in choice.delta.tool_calls {
            self.apply_tool_delta(call, &mut events)?;
        }
        if let Some(reason) = choice.finish_reason.filter(|reason| !reason.is_empty()) {
            let termination = decode_finish_reason(&reason)?;
            self.termination = Some(match self.termination.take() {
                None => termination,
                Some(existing) if existing == termination => existing,
                Some(LanguageTermination::Completed(LanguageCompletionReason::Stop))
                    if matches!(
                        termination,
                        LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
                            | LanguageTermination::Incomplete(_)
                    ) =>
                {
                    termination
                }
                Some(existing) => existing,
            });
        }
        Ok(events)
    }

    fn push_text_delta(&mut self, delta: String, events: &mut Vec<LanguageStreamEvent>) {
        if !self.text_started {
            self.text_started = true;
            self.order.push(ContentOrder::Text);
            events.push(LanguageStreamEvent::TextStart {
                id: "text-0".to_string(),
            });
        }
        self.text.push_str(&delta);
        events.push(LanguageStreamEvent::TextDelta {
            id: "text-0".to_string(),
            delta,
        });
    }

    fn push_reasoning_delta(&mut self, delta: &str, events: &mut Vec<LanguageStreamEvent>) {
        if !self.reasoning_started {
            self.reasoning_started = true;
            self.order.push(ContentOrder::Reasoning);
            events.push(LanguageStreamEvent::ReasoningStart {
                id: "reasoning-0".to_string(),
            });
        }
        self.reasoning.push_str(delta);
        events.push(LanguageStreamEvent::ReasoningDelta {
            id: "reasoning-0".to_string(),
            delta: delta.to_string(),
        });
    }

    fn push_refusal_delta(&mut self, reason: String, events: &mut Vec<LanguageStreamEvent>) {
        if let Some(Some(existing)) = self.refusals.first_mut() {
            existing.push_str(&reason);
        } else {
            self.refusals.push(Some(reason.clone()));
            self.order.push(ContentOrder::Refusal(0));
        }
        events.push(LanguageStreamEvent::Refusal {
            reason: Some(reason),
        });
    }

    fn observe_identity(
        &mut self,
        chunk: &ChatStreamChunkWire,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        if let Some(id) = chunk
            .id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            if self
                .response_id
                .as_deref()
                .is_some_and(|existing| existing != id)
            {
                match self.dialect.stream_identity_policy() {
                    ChatCompletionsStreamIdentityPolicy::Strict => {
                        return Err(protocol_error(
                            "Chat Completions stream changed its response ID",
                        ));
                    }
                    ChatCompletionsStreamIdentityPolicy::PreserveFirst => {
                        if !self.response_id_drift_warned {
                            self.response_id_drift_warned = true;
                            self.warnings.push(Warning::provider(
                                "chat_stream_response_id_changed",
                                "Chat Completions stream changed its response ID; preserved the first response ID",
                            ));
                        }
                    }
                }
            } else {
                self.response_id.get_or_insert_with(|| id.to_string());
            }
        }
        if let Some(raw_model) = chunk
            .model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
        {
            if let Some(existing) = &self.response_model {
                if existing.as_str() != raw_model {
                    match self.dialect.stream_identity_policy() {
                        ChatCompletionsStreamIdentityPolicy::Strict => {
                            let _ = parse_model(Some(raw_model), &self.requested_model)?;
                            return Err(protocol_error(
                                "Chat Completions stream changed its model ID",
                            ));
                        }
                        ChatCompletionsStreamIdentityPolicy::PreserveFirst => {
                            if !self.model_id_drift_warned {
                                self.model_id_drift_warned = true;
                                self.warnings.push(Warning::provider(
                                    "chat_stream_model_id_changed",
                                    "Chat Completions stream changed its model ID; preserved the first model ID",
                                ));
                            }
                        }
                    }
                }
            } else {
                let model = parse_model(Some(raw_model), &self.requested_model)?;
                self.response_model = Some(model);
            }
        }
        if !self.started {
            self.started = true;
            events.push(LanguageStreamEvent::Started {
                id: self.response_id.clone(),
                model: self.response_model.clone(),
            });
        }
        Ok(())
    }

    fn resolve_tool_delta_index(&mut self, delta: &ToolCallDeltaWire) -> Result<u32, Error> {
        if let Some(index) = delta.index {
            self.next_auto_tool_index = self.next_auto_tool_index.max(index.saturating_add(1));
            return Ok(index);
        }
        let delta_id = delta.id.as_deref().filter(|value| !value.trim().is_empty());
        if let Some(id) = delta_id
            && let Some((&existing_index, _)) = self
                .tools
                .iter()
                .find(|(_, tool)| tool.id.as_deref() == Some(id))
        {
            return Ok(existing_index);
        }
        if delta_id.is_none() {
            let delta_name = delta
                .function
                .as_ref()
                .and_then(|function| function.name.as_deref())
                .filter(|value| !value.trim().is_empty());
            if self.tools.len() == 1 {
                let (&only_index, only_tool) = self
                    .tools
                    .iter()
                    .next()
                    .expect("single active tool was checked");
                let can_continue_only = delta_name.is_none()
                    || only_tool.name.is_none()
                    || only_tool.name.as_deref() == delta_name;
                if can_continue_only {
                    return Ok(only_index);
                }
            } else if self.tools.len() > 1
                && (delta_name.is_none() || self.tools.values().any(|tool| tool.name.is_none()))
            {
                return Err(protocol_error(
                    "Chat Completions parallel tool delta omitted index and identity",
                ));
            }
        }
        let mut index = self.next_auto_tool_index;
        while self.tools.contains_key(&index) {
            index = index.checked_add(1).ok_or_else(|| {
                Error::new(
                    ErrorKind::ResponseLimit,
                    "Chat Completions tool call index exceeded its limit",
                )
            })?;
        }
        self.next_auto_tool_index = index.saturating_add(1);
        Ok(index)
    }

    fn apply_tool_delta(
        &mut self,
        delta: ToolCallDeltaWire,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        if delta
            .kind
            .as_deref()
            .filter(|kind| !kind.is_empty())
            .is_some_and(|kind| kind != "function")
        {
            return Err(protocol_error(
                "Chat Completions stream emitted a non-function tool call",
            ));
        }
        let index = self.resolve_tool_delta_index(&delta)?;
        if let Some(id) = delta.id.as_deref().filter(|value| !value.trim().is_empty())
            && self
                .tools
                .iter()
                .any(|(&other_index, tool)| other_index != index && tool.id.as_deref() == Some(id))
        {
            return Err(protocol_error(
                "Chat Completions stream contained duplicate tool call IDs",
            ));
        }
        let is_new = !self.tools.contains_key(&index);
        if is_new && self.tools.len() >= MAX_STREAM_TOOL_CALLS {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Chat Completions stream exceeded the maximum tool call count",
            ));
        }
        let tool = self.tools.entry(index).or_default();
        if is_new {
            self.order.push(ContentOrder::Tool(index));
        }
        merge_identity(&mut tool.id, delta.id)?;
        merge_tool_call_extra_content(&mut tool.extra_content, delta.extra_content)?;
        if let Some(function) = delta.function {
            merge_identity(&mut tool.name, function.name)?;
            let argument_delta = function.arguments.unwrap_or_default();
            if !argument_delta.is_empty() {
                append_tool_input(&mut tool.arguments, &argument_delta)?;
            }
            if !tool.start_emitted
                && let (Some(id), Some(name)) = (&tool.id, &tool.name)
            {
                tool.start_emitted = true;
                events.push(LanguageStreamEvent::ToolInputStart {
                    id: id.clone(),
                    name: name.clone(),
                    owner: ExecutionOwner::Local,
                });
                if !tool.arguments.is_empty() {
                    events.push(LanguageStreamEvent::ToolInputDelta {
                        id: id.clone(),
                        delta: tool.arguments.clone(),
                    });
                }
            } else if tool.start_emitted && !argument_delta.is_empty() {
                events.push(LanguageStreamEvent::ToolInputDelta {
                    id: tool.id.clone().expect("started tools have an ID"),
                    delta: argument_delta,
                });
            }
        }
        Ok(())
    }

    fn complete(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        if !self.started {
            return Err(protocol_error(
                "Chat Completions stream ended before a response chunk",
            ));
        }
        let termination = match self.termination.clone() {
            Some(termination) => termination,
            None if self.dialect.allows_done_without_finish_reason() => {
                if !self.tools.is_empty() {
                    LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
                } else {
                    LanguageTermination::Completed(LanguageCompletionReason::Stop)
                }
            }
            None => {
                return Err(protocol_error(
                    "Chat Completions stream omitted its finish reason",
                ));
            }
        };
        let mut events = Vec::new();
        if self.text_started {
            events.push(LanguageStreamEvent::TextEnd {
                id: "text-0".to_string(),
            });
        }
        if self.reasoning_started {
            events.push(LanguageStreamEvent::ReasoningEnd {
                id: "reasoning-0".to_string(),
            });
        }

        let response_model = self
            .response_model
            .clone()
            .unwrap_or_else(|| self.requested_model.clone());

        let mut used_call_ids: BTreeSet<String> = self
            .tools
            .values()
            .filter_map(|tool| tool.id.clone())
            .collect();
        let mut completed_tools = BTreeMap::new();
        for (index, tool) in &self.tools {
            let Some(arguments) = parse_tool_arguments(
                &tool.arguments,
                &termination,
                "Chat Completions streamed tool arguments were not complete JSON",
            )?
            else {
                continue;
            };
            let name = tool.name.clone().ok_or_else(|| {
                protocol_error("Chat Completions tool stream omitted its function name")
            })?;
            let id = match tool.id.clone() {
                Some(id) => id,
                None => synthesize_fallback_tool_call_id(*index as usize, &mut used_call_ids),
            };
            if !tool.start_emitted {
                events.push(LanguageStreamEvent::ToolInputStart {
                    id: id.clone(),
                    name: name.clone(),
                    owner: ExecutionOwner::Local,
                });
                if !tool.arguments.is_empty() {
                    events.push(LanguageStreamEvent::ToolInputDelta {
                        id: id.clone(),
                        delta: tool.arguments.clone(),
                    });
                }
            }
            let call = ToolCall::local(id.clone(), name, arguments).map_err(|source| {
                Error::new(
                    ErrorKind::Protocol,
                    "Chat Completions stream violated the canonical tool contract",
                )
                .with_source(source)
            })?;
            events.push(LanguageStreamEvent::ToolCall(call.clone()));
            let extra_opaque = tool
                .extra_content
                .clone()
                .map(|extra| {
                    preserve_tool_call_extra_content(&self.scope, &response_model, &id, extra)
                })
                .transpose()?;
            if let Some(ref item) = extra_opaque {
                events.push(LanguageStreamEvent::ProviderOpaque(item.clone()));
            }
            completed_tools.insert(*index, (call, extra_opaque));
        }

        let reasoning_details = self
            .reasoning_details
            .clone()
            .map(|accumulator| accumulator.into_opaque(&self.scope, &response_model))
            .transpose()?;
        let mut content = Vec::new();
        for part in &self.order {
            match *part {
                ContentOrder::Text => content.push(ContentPart::Text {
                    text: self.text.clone(),
                }),
                ContentOrder::Reasoning => content.push(ContentPart::Reasoning {
                    text: self.reasoning.clone(),
                }),
                ContentOrder::ReasoningDetails => {
                    let item = reasoning_details.clone().ok_or_else(|| {
                        protocol_error("Chat Completions reasoning_details assembly was incomplete")
                    })?;
                    events.push(LanguageStreamEvent::ProviderOpaque(item.clone()));
                    content.push(ContentPart::ProviderOpaque(item));
                }
                ContentOrder::Refusal(index) => content.push(ContentPart::Refusal {
                    reason: self.refusals[index].clone(),
                }),
                ContentOrder::Tool(index) => {
                    if let Some((call, extra_opaque)) = completed_tools.get(&index) {
                        content.push(ContentPart::ToolCall(call.clone()));
                        if let Some(item) = extra_opaque {
                            content.push(ContentPart::ProviderOpaque(item.clone()));
                        }
                    }
                }
            }
        }
        // Annotations can arrive before the text they cite.
        sanitize_citation_bounds(&mut self.citations, || self.text.chars().count());
        for citation in self.citations.drain(..) {
            events.push(LanguageStreamEvent::Citation(citation.clone()));
            content.push(ContentPart::Citation(citation));
        }
        let termination = with_refusal_termination(termination, &content);
        let mut final_metadata = self.response_metadata.clone();
        if let Some(logprobs) = self.streamed_logprobs.clone() {
            final_metadata.insert("logprobs".to_string(), logprobs);
        }
        if let Some(audio) = self.streamed_audio.clone() {
            final_metadata.insert("audio".to_string(), Value::Object(audio));
        }
        let mut response = build_response(
            self.response_id.clone(),
            response_model,
            content,
            termination,
            self.usage.clone(),
            selected_response_metadata(&final_metadata)?,
        )?;
        if !self.warnings.is_empty() {
            response = response.with_warnings(self.warnings.clone());
        }
        events.push(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        }));
        Ok(events)
    }

    fn partial_output(&self) -> Option<PartialLanguageOutput> {
        let content: Vec<_> = self
            .order
            .iter()
            .filter_map(|part| match part {
                ContentOrder::Text => Some(PartialLanguageOutputPart::Text {
                    text: partial_text_prefix(&self.text).to_owned(),
                }),
                ContentOrder::Reasoning => Some(PartialLanguageOutputPart::Reasoning {
                    text: partial_text_prefix(&self.reasoning).to_owned(),
                }),
                _ => None,
            })
            .collect();
        let mut usage = self.usage.clone();
        usage.provider.clear();
        if content.is_empty() && usage == Usage::default() {
            return None;
        }
        PartialLanguageOutput::new(content, usage).ok()
    }
}

impl LanguageStreamDecoder for ChatCompletionsStreamDecoder {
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
            return Ok(Vec::new());
        }
        if self.dialect.stream_end_policy()
            == ChatCompletionsStreamEndPolicy::DoneOrCleanEofAfterFinishReason
            && self.termination.is_some()
        {
            let events = self.complete()?;
            self.lifecycle.record(&events).map_err(Error::from)?;
            return Ok(events);
        }
        Err(Error::unexpected_eof())
    }

    fn terminal_seen(&self) -> bool {
        self.lifecycle.terminal_seen()
    }
}

fn stream_json_error(source: serde_json::Error) -> Error {
    protocol_error("provider returned malformed Chat Completions stream JSON")
        .with_source(SanitizedJsonError::from(source))
}

fn partial_text_prefix(text: &str) -> &str {
    const REASONING_ITEM_OVERHEAD: usize = r#"{"Reasoning":{"text":""}}"#.len();
    let mut remaining = DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT - REASONING_ITEM_OVERHEAD;
    for (index, character) in text.char_indices() {
        let encoded_bytes = match character {
            '"' | '\\' | '\u{08}' | '\t' | '\n' | '\u{0c}' | '\r' => 2,
            character if character <= '\u{1f}' => 6,
            character => character.len_utf8(),
        };
        let Some(bytes) = remaining.checked_sub(encoded_bytes) else {
            return &text[..index];
        };
        remaining = bytes;
    }
    text
}

fn append_tool_input(buffer: &mut String, delta: &str) -> Result<(), Error> {
    if buffer
        .len()
        .checked_add(delta.len())
        .is_none_or(|total| total > DEFAULT_TOOL_INPUT_BYTE_LIMIT)
    {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Chat Completions streamed tool arguments exceeded the byte limit",
        ));
    }
    buffer.push_str(delta);
    Ok(())
}

fn metadata_limit_error() -> Error {
    Error::new(
        ErrorKind::ResponseLimit,
        "Chat Completions provider metadata exceeded its byte limit",
    )
}

fn bounded_metadata_json_len(
    value: &impl serde::Serialize,
    maximum: usize,
) -> Result<usize, Error> {
    crate::outbound::json_size(value, maximum).map_err(|_| metadata_limit_error())
}

fn accumulate_logprobs(
    slot: &mut Option<Value>,
    byte_count: &mut usize,
    incoming: Value,
) -> Result<(), Error> {
    match (slot, incoming) {
        (Some(Value::Object(existing)), Value::Object(delta)) => {
            let mut entry_count = existing.len();
            let mut added = 0usize;
            let mut removed = 0usize;
            for (key, value) in &delta {
                if value.is_null() {
                    continue;
                }
                match (existing.get(key), value) {
                    (Some(Value::Array(items)), Value::Array(more)) => {
                        if more.is_empty() {
                            continue;
                        }
                        let more_bytes = bounded_metadata_json_len(
                            value,
                            DEFAULT_OPAQUE_ITEM_LIMIT.saturating_add(2),
                        )?;
                        let delta_bytes = if items.is_empty() {
                            more_bytes.saturating_sub(2)
                        } else {
                            more_bytes.saturating_sub(1)
                        };
                        added = added
                            .checked_add(delta_bytes)
                            .ok_or_else(metadata_limit_error)?;
                    }
                    (Some(old_value), new_value) => {
                        if old_value == new_value {
                            continue;
                        }
                        let new_bytes =
                            bounded_metadata_json_len(new_value, DEFAULT_OPAQUE_ITEM_LIMIT)?;
                        let old_bytes =
                            bounded_metadata_json_len(old_value, DEFAULT_OPAQUE_ITEM_LIMIT)?;
                        added = added
                            .checked_add(new_bytes)
                            .ok_or_else(metadata_limit_error)?;
                        removed = removed.saturating_add(old_bytes);
                    }
                    (None, new_value) => {
                        let key_bytes = bounded_metadata_json_len(key, DEFAULT_OPAQUE_ITEM_LIMIT)?;
                        let val_bytes =
                            bounded_metadata_json_len(new_value, DEFAULT_OPAQUE_ITEM_LIMIT)?;
                        let comma = usize::from(entry_count > 0);
                        let entry_bytes = key_bytes
                            .checked_add(1)
                            .and_then(|total| total.checked_add(val_bytes))
                            .and_then(|total| total.checked_add(comma))
                            .ok_or_else(metadata_limit_error)?;
                        added = added
                            .checked_add(entry_bytes)
                            .ok_or_else(metadata_limit_error)?;
                        entry_count += 1;
                    }
                }
            }
            let next_bytes = (*byte_count)
                .checked_add(added)
                .and_then(|total| total.checked_sub(removed))
                .filter(|&total| total <= DEFAULT_OPAQUE_ITEM_LIMIT)
                .ok_or_else(metadata_limit_error)?;
            for (key, value) in delta {
                if value.is_null() {
                    continue;
                }
                match (existing.get_mut(&key), value) {
                    (Some(Value::Array(items)), Value::Array(mut more)) => {
                        items.append(&mut more);
                    }
                    (_, value) => {
                        existing.insert(key, value);
                    }
                }
            }
            *byte_count = next_bytes;
        }
        (target, value) => {
            let next_bytes = bounded_metadata_json_len(&value, DEFAULT_OPAQUE_ITEM_LIMIT)?;
            *target = Some(value);
            *byte_count = next_bytes;
        }
    }
    Ok(())
}

fn accumulate_audio(
    slot: &mut Option<Map<String, Value>>,
    byte_count: &mut usize,
    incoming: &Value,
) -> Result<(), Error> {
    let Some(delta) = incoming.as_object() else {
        return Ok(());
    };
    let base_bytes = if slot.is_some() { *byte_count } else { 2 };
    let mut entry_count = slot.as_ref().map_or(0, Map::len);
    let mut added = 0usize;
    let mut removed = 0usize;
    for (key, value) in delta {
        if value.is_null() {
            continue;
        }
        let existing_value = slot.as_ref().and_then(|map| map.get(key));
        if matches!(key.as_str(), "data" | "transcript")
            && let (Some(Value::String(_)), Some(piece)) = (existing_value, value.as_str())
        {
            if !piece.is_empty() {
                let piece_bytes =
                    bounded_metadata_json_len(&piece, DEFAULT_OPAQUE_ITEM_LIMIT.saturating_add(2))?;
                added = added
                    .checked_add(piece_bytes.saturating_sub(2))
                    .ok_or_else(metadata_limit_error)?;
            }
            continue;
        }
        if let Some(old_value) = existing_value {
            if old_value == value {
                continue;
            }
            let new_bytes = bounded_metadata_json_len(value, DEFAULT_OPAQUE_ITEM_LIMIT)?;
            let old_bytes = bounded_metadata_json_len(old_value, DEFAULT_OPAQUE_ITEM_LIMIT)?;
            added = added
                .checked_add(new_bytes)
                .ok_or_else(metadata_limit_error)?;
            removed = removed.saturating_add(old_bytes);
        } else {
            let key_bytes = bounded_metadata_json_len(key, DEFAULT_OPAQUE_ITEM_LIMIT)?;
            let val_bytes = bounded_metadata_json_len(value, DEFAULT_OPAQUE_ITEM_LIMIT)?;
            let comma = usize::from(entry_count > 0);
            let entry_bytes = key_bytes
                .checked_add(1)
                .and_then(|total| total.checked_add(val_bytes))
                .and_then(|total| total.checked_add(comma))
                .ok_or_else(metadata_limit_error)?;
            added = added
                .checked_add(entry_bytes)
                .ok_or_else(metadata_limit_error)?;
            entry_count += 1;
        }
    }
    let next_bytes = base_bytes
        .checked_add(added)
        .and_then(|total| total.checked_sub(removed))
        .filter(|&total| total <= DEFAULT_OPAQUE_ITEM_LIMIT)
        .ok_or_else(metadata_limit_error)?;
    let map = slot.get_or_insert_with(Map::new);
    for (key, value) in delta {
        if value.is_null() {
            continue;
        }
        if matches!(key.as_str(), "data" | "transcript")
            && let (Some(Value::String(existing)), Some(piece)) = (map.get_mut(key), value.as_str())
        {
            existing.push_str(piece);
            continue;
        }
        map.insert(key.clone(), value.clone());
    }
    *byte_count = next_bytes;
    Ok(())
}

fn merge_identity(current: &mut Option<String>, incoming: Option<String>) -> Result<(), Error> {
    let Some(incoming) = incoming.filter(|value| !value.trim().is_empty()) else {
        return Ok(());
    };
    if current
        .as_ref()
        .is_some_and(|existing| existing != &incoming)
    {
        return Err(protocol_error(
            "Chat Completions tool stream changed or omitted an identity field",
        ));
    }
    current.get_or_insert(incoming);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use siumai_core::{
        ApiModeId, PlatformId, ProtocolId, ProviderId, ReplayDomain, ReplayDomainId, UsageValue,
    };

    use super::*;
    use crate::chat_completions::WireFieldName;

    fn decoder() -> ChatCompletionsStreamDecoder {
        let scope = ProviderScope::new(ProviderId::new("deepseek").unwrap())
            .with_platform(PlatformId::new("public-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("deepseek-stream-test").unwrap(),
            ));
        ChatCompletionsStreamDecoder::new(
            scope,
            ModelId::new("deepseek-chat").unwrap(),
            ChatCompletionsDialect::generic()
                .with_reasoning_output_field(WireFieldName::new("reasoning_content").unwrap()),
        )
    }

    fn minimax_decoder() -> ChatCompletionsStreamDecoder {
        let scope = ProviderScope::new(ProviderId::new("minimax").unwrap())
            .with_platform(PlatformId::new("minimax-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("minimax-test").unwrap(),
            ));
        let reasoning = WireFieldName::new("reasoning_content").unwrap();
        let dialect = ChatCompletionsDialect::generic()
            .with_reasoning_input_field(reasoning.clone())
            .with_reasoning_output_field(reasoning)
            .with_replayable_reasoning_details_field(
                WireFieldName::new("reasoning_details").unwrap(),
            )
            .unwrap()
            .with_stream_end_policy(
                ChatCompletionsStreamEndPolicy::DoneOrCleanEofAfterFinishReason,
            );
        ChatCompletionsStreamDecoder::new(scope, ModelId::new("MiniMax-M3").unwrap(), dialect)
    }

    #[test]
    fn assembles_lossless_text_reasoning_tool_usage_and_one_terminal() {
        let mut decoder = decoder();
        let first = decoder
            .decode(
                r#"{"id":"chat-1","model":"deepseek-chat","choices":[{"index":0,"delta":{"reasoning_content":"why","tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{\"q\":"}}]},"finish_reason":null}]}"#,
            )
            .unwrap();
        assert!(first.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::ReasoningDelta { delta, .. } if delta == "why"
        )));

        let second = decoder
            .decode(
                r#"{"choices":[{"index":0,"delta":{"content":"","tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":0,"completion_tokens":4,"total_tokens":4}}"#,
            )
            .unwrap();
        assert!(!second.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::TextStart { .. } | LanguageStreamEvent::TextDelta { .. }
        )));
        assert!(second.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::Usage(update)
                if update.usage().input_tokens == UsageValue::Known(0)
        )));

        let terminal = decoder.decode("[DONE]").unwrap();
        assert_eq!(
            terminal
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal")
        };
        assert!(matches!(
            response.content(),
            [ContentPart::Reasoning { .. }, ContentPart::ToolCall(_)]
        ));
        assert_eq!(response.usage().input_tokens, UsageValue::Known(0));
        assert!(decoder.decode("[DONE]").is_err());
        assert!(decoder.finish().unwrap().is_empty());
        assert!(decoder.finish().is_err());
    }

    #[test]
    fn empty_tool_identity_continuations_preserve_established_identity() {
        let mut decoder = decoder();
        decoder
            .decode(
                r#"{"id":"chat-1","model":"deepseek-chat","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{\"q\":"}}]}}]}"#,
            )
            .unwrap();

        decoder
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"","function":{"name":"","arguments":"1}"}}]},"finish_reason":"tool_calls"}]}"#,
            )
            .unwrap();

        let terminal = decoder.decode("[DONE]").unwrap();
        assert!(matches!(
            terminal.as_slice(),
            [.., LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
                if response.content().iter().any(|part| matches!(
                    part,
                    ContentPart::ToolCall(call)
                        if call.id() == "call-1"
                            && call.name() == "lookup"
                            && call.arguments() == &serde_json::json!({"q": 1})
                ))
        ));
    }

    #[test]
    fn conflicting_non_empty_tool_identity_is_rejected() {
        for conflicting_delta in [
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-2","function":{"name":"lookup","arguments":""}}]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"different","arguments":""}}]}}]}"#,
        ] {
            let mut decoder = decoder();
            decoder
                .decode(
                    r#"{"id":"chat-1","model":"deepseek-chat","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{"}}]}}]}"#,
                )
                .unwrap();

            let error = decoder.decode(conflicting_delta).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Protocol);
            assert!(!decoder.terminal_seen());
        }
    }

    #[test]
    fn tool_identity_must_be_established_before_completion() {
        let mut decoder = decoder();
        let events = decoder
            .decode(
                r#"{"id":"chat-1","model":"deepseek-chat","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"","type":"function","function":{"name":"","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            )
            .unwrap();
        assert!(events.iter().all(|event| !matches!(
            event,
            LanguageStreamEvent::ToolInputStart { .. }
                | LanguageStreamEvent::ToolInputDelta { .. }
                | LanguageStreamEvent::ToolCall(_)
        )));

        let error = decoder.decode("[DONE]").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(!decoder.terminal_seen());
    }

    #[test]
    fn done_without_finish_reason_is_a_protocol_error() {
        let mut decoder = decoder();
        decoder
            .decode(r#"{"choices":[{"index":0,"delta":{"content":"hi"}}]}"#)
            .unwrap();
        assert!(decoder.decode("[DONE]").is_err());
        assert!(!decoder.terminal_seen());
    }

    #[test]
    fn streamed_tool_input_is_bounded_before_json_normalization() {
        let mut decoder = decoder();
        decoder
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{"}}]}}]}"#,
            )
            .unwrap();
        let oversized = serde_json::json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {
                            "arguments": " ".repeat(DEFAULT_TOOL_INPUT_BYTE_LIMIT)
                        }
                    }]
                }
            }]
        })
        .to_string();

        let error = decoder.decode(&oversized).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
        assert_eq!(decoder.tools[&0].arguments, "{");
    }

    #[test]
    fn eof_before_done_is_unexpected_and_closes_the_decoder() {
        let mut decoder = decoder();
        decoder
            .decode(r#"{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}"#)
            .unwrap();

        let error = decoder.finish().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
        assert!(!decoder.terminal_seen());
        assert!(decoder.decode("[DONE]").is_err());
        assert!(decoder.finish().is_err());
    }

    #[test]
    fn clean_eof_policy_requires_finish_reason_and_closes_the_decoder() {
        let mut decoder = minimax_decoder();
        decoder
            .decode(r#"{"choices":[{"index":0,"delta":{"content":"hi"}}]}"#)
            .unwrap();

        let error = decoder.finish().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
        assert!(!decoder.terminal_seen());
        assert!(decoder.decode("[DONE]").is_err());
        assert!(decoder.finish().is_err());
    }

    #[test]
    fn clean_eof_policy_completes_once_after_finish_reason() {
        let mut decoder = minimax_decoder();
        decoder
            .decode(
                r#"{"id":"chat-minimax-eof","model":"MiniMax-M3","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}"#,
            )
            .unwrap();
        decoder
            .decode(
                r#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}"#,
            )
            .unwrap();

        let terminal = decoder.finish().unwrap();
        assert!(matches!(
            terminal.as_slice(),
            [.., LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
                if response.output_text().as_deref() == Some("hi")
                    && response.usage().input_tokens == UsageValue::Known(3)
                    && response.usage().output_tokens == UsageValue::Known(1)
        ));
        assert!(decoder.terminal_seen());
        assert!(decoder.decode("[DONE]").is_err());
        assert!(decoder.finish().is_err());
    }

    #[test]
    fn clean_eof_policy_rejects_incomplete_tool_json() {
        let mut decoder = minimax_decoder();
        decoder
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{"}}]},"finish_reason":"tool_calls"}]}"#,
            )
            .unwrap();

        let error = decoder.finish().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(!decoder.terminal_seen());
        assert!(decoder.decode("[DONE]").is_err());
        assert!(decoder.finish().is_err());
    }

    #[test]
    fn preserves_cumulative_structured_reasoning_in_stream_terminal() {
        let mut decoder = minimax_decoder();
        let first = serde_json::json!({
            "id": "chat-minimax-stream",
            "model": "MiniMax-M3",
            "choices": [{
                "index": 0,
                "delta": {
                    "reasoning_content": "inspect",
                    "reasoning_details": [{
                        "type": "reasoning.text",
                        "id": "reasoning-text-1",
                        "format": "MiniMax-response-v1",
                        "index": 0,
                        "text": "inspect"
                    }]
                },
                "finish_reason": null
            }]
        })
        .to_string();
        decoder.decode(&first).unwrap();

        let second = serde_json::json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "reasoning_content": " the tool",
                    "reasoning_details": [{
                        "type": "reasoning.text",
                        "id": "reasoning-text-1",
                        "format": "MiniMax-response-v1",
                        "index": 0,
                        "text": "inspect the tool"
                    }],
                    "content": "done"
                },
                "finish_reason": "stop"
            }]
        })
        .to_string();
        decoder.decode(&second).unwrap();

        let terminal = decoder.decode("[DONE]").unwrap();
        let opaque_event = terminal.iter().find_map(|event| match event {
            LanguageStreamEvent::ProviderOpaque(item) => Some(item),
            _ => None,
        });
        assert!(matches!(
            opaque_event,
            Some(item)
                if item.kind() == crate::chat_completions::REASONING_DETAILS_OPAQUE_KIND
                    && item.data()[0]["text"] == "inspect the tool"
        ));
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal")
        };
        assert!(response.content().iter().any(|part| matches!(
            part,
            ContentPart::ProviderOpaque(item)
                if item.data()[0]["text"] == "inspect the tool"
                    && item.provenance().provider().as_str() == "minimax"
        )));
    }

    #[test]
    fn stream_maps_root_cache_usage_only_for_an_explicit_dialect() {
        let scope = ProviderScope::new(ProviderId::new("moonshotai").unwrap())
            .with_platform(PlatformId::new("kimi-public-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("moonshotai-test").unwrap(),
            ));
        let mut decoder = ChatCompletionsStreamDecoder::new(
            scope,
            ModelId::new("kimi-k3").unwrap(),
            ChatCompletionsDialect::generic()
                .with_cache_read_tokens_field(WireFieldName::new("cached_tokens").unwrap()),
        );
        let events = decoder
            .decode(
                r#"{"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"cached_tokens":7}}"#,
            )
            .unwrap();

        assert!(events.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::Usage(update)
                if update.usage().cache_read_tokens == UsageValue::Known(7)
        )));
        assert!(decoder.decode("[DONE]").is_ok());
    }

    #[test]
    fn choice_usage_requires_an_explicit_dialect() {
        let scope = ProviderScope::new(ProviderId::new("moonshotai").unwrap())
            .with_platform(PlatformId::new("kimi-public-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("moonshotai-test").unwrap(),
            ));
        let frame = r#"{"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop","usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"cached_tokens":7}}]}"#;

        let mut generic = ChatCompletionsStreamDecoder::new(
            scope.clone(),
            ModelId::new("kimi-k3").unwrap(),
            ChatCompletionsDialect::generic(),
        );
        assert!(
            !generic
                .decode(frame)
                .unwrap()
                .iter()
                .any(|event| matches!(event, LanguageStreamEvent::Usage(_)))
        );

        let mut kimi = ChatCompletionsStreamDecoder::new(
            scope,
            ModelId::new("kimi-k3").unwrap(),
            ChatCompletionsDialect::generic()
                .with_stream_choice_usage(true)
                .with_cache_read_tokens_field(WireFieldName::new("cached_tokens").unwrap()),
        );
        assert!(kimi.decode(frame).unwrap().iter().any(|event| matches!(
            event,
            LanguageStreamEvent::Usage(update)
                if update.usage().cache_read_tokens == UsageValue::Known(7)
        )));
    }

    #[test]
    fn finish_reason_waits_for_trailing_usage_before_terminal() {
        let mut decoder = decoder();
        let finish = decoder
            .decode(r#"{"id":"chat-stream-1","model":"gpt-5.6-sol","system_fingerprint":"fp_current","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}"#)
            .unwrap();
        assert!(finish.iter().all(|event| event.terminal().is_none()));

        let usage = decoder
            .decode(
                r#"{"service_tier":"priority","future_scalar":true,"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":8,"total_tokens":18,"prompt_tokens_details":{"cached_tokens":4,"cache_write_tokens":3,"audio_tokens":2},"completion_tokens_details":{"reasoning_tokens":5,"audio_tokens":1,"accepted_prediction_tokens":6,"rejected_prediction_tokens":7}}}"#,
            )
            .unwrap();
        assert!(usage.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::Usage(update)
                if update.usage().input_tokens == UsageValue::Known(10)
                    && update.usage().output_tokens == UsageValue::Known(8)
                    && update.usage().cache_write_tokens == UsageValue::Known(3)
        )));

        let terminal = decoder.decode("[DONE]").unwrap();
        assert!(matches!(
            terminal.as_slice(),
            [.., LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
                if response.usage().input_tokens == UsageValue::Known(10)
                    && response.usage().output_tokens == UsageValue::Known(8)
                    && response.usage().cache_read_tokens == UsageValue::Known(4)
                    && response.usage().cache_write_tokens == UsageValue::Known(3)
                    && response.usage().provider["accepted_prediction_tokens"] == 6
                    && response.provider_metadata()["openai"]["system_fingerprint"]
                        == "fp_current"
                    && response.provider_metadata()["openai"]["service_tier"] == "priority"
                    && response.provider_metadata()["openai"]["future_scalar"] == true
        ));
    }

    #[test]
    fn refusal_deltas_are_emitted_and_merge_into_one_terminal_part() {
        let mut decoder = decoder();
        let first = decoder
            .decode(r#"{"choices":[{"index":0,"delta":{"refusal":"Cannot "}}]}"#)
            .unwrap();
        assert!(matches!(
            first.as_slice(),
            [LanguageStreamEvent::Started { .. }, LanguageStreamEvent::Refusal { reason: Some(reason) }]
                if reason == "Cannot "
        ));
        let second = decoder
            .decode(
                r#"{"choices":[{"index":0,"delta":{"refusal":"assist"},"finish_reason":"stop"}]}"#,
            )
            .unwrap();
        assert!(matches!(
            second.as_slice(),
            [LanguageStreamEvent::Refusal { reason: Some(reason) }] if reason == "assist"
        ));

        let terminal = decoder.decode("[DONE]").unwrap();
        assert!(matches!(
            terminal.as_slice(),
            [LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
                if matches!(
                    response.content(),
                    [ContentPart::Refusal { reason: Some(reason) }] if reason == "Cannot assist"
                )
        ));
        assert!(decoder.terminal_seen());
        assert!(decoder.finish().unwrap().is_empty());
    }

    #[test]
    fn refusal_is_emitted_before_in_band_error() {
        let mut decoder = decoder();
        let refusal = decoder
            .decode(r#"{"choices":[{"index":0,"delta":{"refusal":"Cannot assist"}}]}"#)
            .unwrap();
        assert!(matches!(
            refusal.as_slice(),
            [LanguageStreamEvent::Started { .. }, LanguageStreamEvent::Refusal { reason: Some(reason) }]
                if reason == "Cannot assist"
        ));

        let terminal = decoder
            .decode(r#"{"error":{"type":"server_error","code":"server_error","message":"x"}}"#)
            .unwrap();
        assert!(matches!(
            terminal.as_slice(),
            [LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: None })]
                if error.kind() == ErrorKind::Unavailable
        ));
        assert!(decoder.terminal_seen());
        assert!(decoder.finish().unwrap().is_empty());
    }

    #[test]
    fn refusal_is_emitted_before_unexpected_eof() {
        let mut decoder = decoder();
        let refusal = decoder
            .decode(
                r#"{"choices":[{"index":0,"delta":{"refusal":"Cannot assist"},"finish_reason":"stop"}]}"#,
            )
            .unwrap();
        assert!(matches!(
            refusal.as_slice(),
            [LanguageStreamEvent::Started { .. }, LanguageStreamEvent::Refusal { reason: Some(reason) }]
                if reason == "Cannot assist"
        ));

        let error = decoder.finish().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
        assert!(!decoder.terminal_seen());
        assert!(decoder.decode("[DONE]").is_err());
    }

    #[test]
    fn in_band_error_is_a_typed_failed_terminal() {
        let mut decoder = decoder().with_response_diagnostics(
            ResponseDiagnostics::default().with_retry_after(Duration::from_secs(3)),
        );
        let events = decoder
            .decode(
                r#"{"error":{"type":"rate_limit_error","code":"rate_limit_exceeded","message":"stream-secret","retry_after":3}}"#,
            )
            .unwrap();

        assert!(matches!(
            events.as_slice(),
            [LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: None })]
                if error.kind() == ErrorKind::RateLimited
                    && error.diagnostics().and_then(ResponseDiagnostics::retry_after)
                        == Some(Duration::from_secs(3))
        ));
        assert!(!format!("{events:?}").contains("stream-secret"));
    }

    #[test]
    fn accumulates_incremental_reasoning_details_across_chunks_and_items() {
        let mut decoder = minimax_decoder();
        for chunk in [
            serde_json::json!({
                "id": "chat-rd-1",
                "model": "MiniMax-M3",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "reasoning_details": [
                            {"type": "reasoning.text", "id": "r0", "index": 0, "text": "step "}
                        ]
                    },
                    "finish_reason": ""
                }]
            }),
            serde_json::json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "reasoning_details": [
                            {"type": "reasoning.text", "index": 0, "text": "one"},
                            {"type": "reasoning.encrypted", "id": "r1", "index": 1, "data": "AA"}
                        ]
                    },
                    "finish_reason": null
                }]
            }),
            serde_json::json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "reasoning_details": [
                            {"type": "reasoning.encrypted", "id": "r1", "index": 1, "data": "BB"}
                        ],
                        "content": "done"
                    },
                    "finish_reason": "stop"
                }]
            }),
        ] {
            decoder.decode(&chunk.to_string()).unwrap();
        }
        let terminal = decoder.decode("[DONE]").unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal")
        };
        let details = response
            .content()
            .iter()
            .find_map(|part| match part {
                ContentPart::ProviderOpaque(item)
                    if item.kind() == crate::chat_completions::REASONING_DETAILS_OPAQUE_KIND =>
                {
                    Some(item.data())
                }
                _ => None,
            })
            .expect("accumulated reasoning_details");
        assert_eq!(details.as_array().unwrap().len(), 2);
        assert_eq!(details[0]["text"], "step one");
        assert_eq!(details[1]["data"], "AABB");
    }

    #[test]
    fn stream_handles_optional_tool_index_empty_id_extra_content_thinking_parts_and_metadata() {
        let scope = ProviderScope::new(ProviderId::new("compat").unwrap())
            .with_platform(PlatformId::new("public-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("compat-stream-test").unwrap(),
            ));
        let mut decoder = ChatCompletionsStreamDecoder::new(
            scope,
            ModelId::new("compat-model").unwrap(),
            ChatCompletionsDialect::openai_compatible(),
        );
        let first = decoder
            .decode(
                &serde_json::json!({
                    "id": "chat-stream-compat",
                    "model": "compat-model",
                    "choices": [{
                        "index": 0,
                        "logprobs": {"content": [{"token": "你", "logprob": -0.2}]},
                        "delta": {
                            "refusal": false,
                            "content": [
                                {"type": "thinking", "thinking": [{"type": "text", "text": "ponder"}]},
                                {"type": "text", "text": "你好"}
                            ],
                            "audio": {"id": "aud_1", "data": "AA", "transcript": "你"},
                            "tool_calls": [{
                                "id": "",
                                "type": "function",
                                "function": {"name": "search", "arguments": ""},
                                "extra_content": {"google": {"thought_signature": "sig-stream"}}
                            }]
                        },
                        "finish_reason": ""
                    }]
                })
                .to_string(),
            )
            .unwrap();
        assert!(first.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::ReasoningDelta { delta, .. } if delta == "ponder"
        )));
        assert!(first.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::TextDelta { delta, .. } if delta == "你好"
        )));

        decoder
            .decode(
                &serde_json::json!({
                    "choices": [{
                        "index": 0,
                        "logprobs": {"content": [{"token": "好", "logprob": -0.1}]},
                        "delta": {
                            "audio": {"data": "BB", "transcript": "好"},
                            "tool_calls": [{
                                "function": {"arguments": ""}
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }]
                })
                .to_string(),
            )
            .unwrap();

        let terminal = decoder.decode("[DONE]").unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal")
        };
        assert!(response.content().iter().any(|part| matches!(
            part,
            ContentPart::ToolCall(call)
                if call.id() == "call_0"
                    && call.name() == "search"
                    && call.arguments() == &serde_json::json!({})
        )));
        assert!(response.content().iter().any(|part| matches!(
            part,
            ContentPart::ProviderOpaque(item)
                if item.kind() == crate::chat_completions::TOOL_CALL_EXTRA_CONTENT_OPAQUE_KIND
                    && item.data()["google"]["thought_signature"] == "sig-stream"
        )));
        assert_eq!(
            response.provider_metadata()["openai"]["logprobs"]["content"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            response.provider_metadata()["openai"]["audio"]["data"],
            "AABB"
        );
        assert_eq!(
            response.provider_metadata()["openai"]["audio"]["transcript"],
            "你好"
        );
    }

    #[test]
    fn reasoning_details_preserves_repeated_tokens_bare_encrypted_blocks_and_split_usage() {
        let scope = ProviderScope::new(ProviderId::new("openrouter").unwrap())
            .with_platform(PlatformId::new("public-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("openrouter-stream-test").unwrap(),
            ));
        let dialect = ChatCompletionsDialect::openai_compatible()
            .with_replayable_reasoning_details_field(
                WireFieldName::new("reasoning_details").unwrap(),
            )
            .unwrap()
            .with_reasoning_token_accounting(
                super::super::dialect::ReasoningTokenAccounting::ExcludedFromCompletion,
            );
        let mut decoder =
            ChatCompletionsStreamDecoder::new(scope, ModelId::new("test-model").unwrap(), dialect);

        for chunk in [
            serde_json::json!({
                "id": "chat-or-1",
                "model": "test-model",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "reasoning_details": [
                            {"type": "reasoning.text", "index": 0, "text": "a"},
                            {"type": "reasoning.encrypted", "data": "enc1"}
                        ]
                    },
                    "finish_reason": null
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
            }),
            serde_json::json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "reasoning_details": [
                            {"type": "reasoning.text", "index": 0, "id": "r0", "text": "a"},
                            {"type": "reasoning.encrypted", "data": "enc2"}
                        ]
                    },
                    "finish_reason": null
                }]
            }),
            serde_json::json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "reasoning_details": [
                            {"type": "reasoning.text", "index": 0, "id": "r0", "text": "ab"}
                        ],
                        "content": "ok"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {"completion_tokens_details": {"reasoning_tokens": 5}}
            }),
        ] {
            decoder.decode(&chunk.to_string()).unwrap();
        }

        let terminal = decoder.decode("[DONE]").unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal")
        };
        let details = response
            .content()
            .iter()
            .find_map(|part| match part {
                ContentPart::ProviderOpaque(item)
                    if item.kind() == crate::chat_completions::REASONING_DETAILS_OPAQUE_KIND =>
                {
                    Some(item.data().as_array().unwrap())
                }
                _ => None,
            })
            .expect("reasoning_details");
        assert_eq!(details.len(), 3);
        assert_eq!(details[0]["id"], "r0");
        assert_eq!(details[0]["text"], "aaab");
        assert_eq!(details[1]["data"], "enc1");
        assert_eq!(details[2]["data"], "enc2");
        // Split completion_tokens (20) + reasoning_tokens (5) reconciled under ExcludedFromCompletion.
        assert_eq!(response.usage().output_tokens, UsageValue::Known(25));
        assert_eq!(response.usage().total_tokens, UsageValue::Known(35));
        assert_eq!(response.usage().reasoning_tokens, UsageValue::Known(5));
    }

    #[test]
    fn relay_metadata_drift_keepalive_empty_tool_type_and_missing_choice_index_succeed() {
        let scope = ProviderScope::new(ProviderId::new("compat").unwrap())
            .with_platform(PlatformId::new("public-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("compat-drift-test").unwrap(),
            ));
        let mut decoder = ChatCompletionsStreamDecoder::new(
            scope,
            ModelId::new("deepseek-chat").unwrap(),
            ChatCompletionsDialect::openai_compatible(),
        );
        assert!(decoder.decode("").unwrap().is_empty());
        assert!(decoder.decode("   \t  ").unwrap().is_empty());

        let first = decoder
            .decode(
                r#"{"id":"  chat-relay-1  ","model":"  deepseek-chat  ","service_tier":"default","system_fingerprint":"fp_1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"","function":{"name":"lookup","arguments":"{\"q\":"}}]}}]}"#,
            )
            .unwrap();
        assert!(matches!(
            first.first(),
            Some(LanguageStreamEvent::Started {
                id: Some(id),
                model: Some(model)
            }) if id == "chat-relay-1" && model.as_str() == "deepseek-chat"
        ));

        assert!(decoder.decode(" ").unwrap().is_empty());

        decoder
            .decode(
                r#"{"id":"chat-relay-2","model":"proxy-alias-model","service_tier":"","system_fingerprint":"","choices":[{"index":null,"delta":{"tool_calls":[{"index":0,"type":"","function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}"#,
            )
            .unwrap();

        decoder
            .decode(
                r#"{"id":"chat-relay-3","model":"trailing-usage-model","service_tier":"priority","system_fingerprint":"fp_2","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#,
            )
            .unwrap();

        let terminal = decoder.decode("[DONE]").unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal");
        };
        assert_eq!(response.id(), Some("chat-relay-1"));
        assert_eq!(response.model().unwrap().as_str(), "deepseek-chat");
        assert_eq!(
            response.termination(),
            &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
        );
        assert_eq!(
            response.provider_metadata()["openai"]["service_tier"],
            "priority"
        );
        assert_eq!(
            response.provider_metadata()["openai"]["system_fingerprint"],
            "fp_2"
        );
        let warning_codes: Vec<_> = response
            .warnings()
            .iter()
            .filter_map(|warning| match warning.kind() {
                siumai_core::WarningKind::Provider { code } => Some(code.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            warning_codes,
            [
                "chat_stream_response_id_changed",
                "chat_stream_model_id_changed",
            ]
        );
        assert!(decoder.decode("").is_err());
    }

    #[test]
    fn strict_identity_policy_rejects_mid_stream_id_and_model_drift() {
        let mut id_drift = decoder();
        id_drift
            .decode(
                r#"{"id":"chat-1","model":"deepseek-chat","choices":[{"index":0,"delta":{"content":"a"}}]}"#,
            )
            .unwrap();
        let error = id_drift
            .decode(r#"{"id":"chat-2","choices":[{"index":0,"delta":{"content":"b"}}]}"#)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(error.message().contains("changed its response ID"));

        let mut model_drift = decoder();
        model_drift
            .decode(
                r#"{"id":"chat-1","model":"deepseek-chat","choices":[{"index":0,"delta":{"content":"a"}}]}"#,
            )
            .unwrap();
        let error = model_drift
            .decode(
                r#"{"id":"chat-1","model":"other-model","choices":[{"index":0,"delta":{"content":"b"}}]}"#,
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(error.message().contains("changed its model ID"));
    }

    #[test]
    fn finish_reason_converges_cleanly_across_duplicate_and_upgraded_chunks() {
        let mut upgraded_to_tool = decoder();
        upgraded_to_tool
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"stop"}]}"#,
            )
            .unwrap();
        upgraded_to_tool
            .decode(r#"{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#)
            .unwrap();
        let terminal = upgraded_to_tool.decode("[DONE]").unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal");
        };
        assert_eq!(
            response.termination(),
            &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
        );

        let mut upgraded_to_length = decoder();
        upgraded_to_length
            .decode(r#"{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}"#)
            .unwrap();
        upgraded_to_length
            .decode(r#"{"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#)
            .unwrap();
        upgraded_to_length
            .decode(r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#)
            .unwrap();
        let terminal = upgraded_to_length.decode("[DONE]").unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal");
        };
        assert_eq!(
            response.termination(),
            &LanguageTermination::Incomplete(
                siumai_core::LanguageIncompleteReason::MaxOutputTokens
            )
        );
    }

    #[test]
    fn compatible_dialect_allows_clean_eof_after_finish_and_done_without_finish_reason() {
        let scope = ProviderScope::new(ProviderId::new("compat").unwrap())
            .with_platform(PlatformId::new("public-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("compat-relay-test").unwrap(),
            ));

        // 1. Clean EOF after finish_reason completes without [DONE].
        let mut eof_decoder = ChatCompletionsStreamDecoder::new(
            scope.clone(),
            ModelId::new("compat-model").unwrap(),
            ChatCompletionsDialect::openai_compatible(),
        );
        eof_decoder
            .decode(r#"{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}"#)
            .unwrap();
        let terminal = eof_decoder.finish().unwrap();
        assert!(matches!(
            terminal.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                if response.output_text().as_deref() == Some("hi")
                    && response.termination()
                        == &LanguageTermination::Completed(LanguageCompletionReason::Stop)
        ));

        // 2. [DONE] without finish_reason infers Stop for text.
        let mut done_text = ChatCompletionsStreamDecoder::new(
            scope.clone(),
            ModelId::new("compat-model").unwrap(),
            ChatCompletionsDialect::openai_compatible(),
        );
        done_text
            .decode(r#"{"choices":[{"index":0,"delta":{"content":"hello"}}]}"#)
            .unwrap();
        let terminal = done_text.decode("[DONE]").unwrap();
        assert!(matches!(
            terminal.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                if response.output_text().as_deref() == Some("hello")
                    && response.termination()
                        == &LanguageTermination::Completed(LanguageCompletionReason::Stop)
        ));

        // 3. [DONE] without finish_reason infers ToolCalls when tools were accumulated.
        let mut done_tool = ChatCompletionsStreamDecoder::new(
            scope.clone(),
            ModelId::new("compat-model").unwrap(),
            ChatCompletionsDialect::openai_compatible(),
        );
        done_tool
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}]}"#,
            )
            .unwrap();
        let terminal = done_tool.decode("[DONE]").unwrap();
        assert!(matches!(
            terminal.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                if response.termination()
                    == &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
        ));

        // 4. Clean EOF without finish_reason still returns UnexpectedEof.
        let mut truncated = ChatCompletionsStreamDecoder::new(
            scope,
            ModelId::new("compat-model").unwrap(),
            ChatCompletionsDialect::openai_compatible(),
        );
        truncated
            .decode(r#"{"choices":[{"index":0,"delta":{"content":"partial"}}]}"#)
            .unwrap();
        assert_eq!(
            truncated.finish().unwrap_err().kind(),
            ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn rejects_ambiguous_parallel_tool_deltas_and_duplicate_tool_ids() {
        let mut ambiguous = decoder();
        ambiguous
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"a","arguments":"{"}},{"index":1,"id":"call-2","type":"function","function":{"name":"b","arguments":"{"}}]}}]}"#,
            )
            .unwrap();
        let error = ambiguous
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"}"}}]}}]}"#,
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(error.message().contains("omitted index and identity"));

        // Distinct complete index-less/id-less tool call with a name starts a new tool when all
        // existing tools already have names.
        let mut named_new = decoder();
        named_new
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"id":"","type":"function","function":{"name":"a","arguments":"{}"}},{"id":"","type":"function","function":{"name":"b","arguments":"{}"}}]}}]}"#,
            )
            .unwrap();
        named_new
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"id":"","type":"function","function":{"name":"c","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            )
            .unwrap();
        let terminal = named_new.decode("[DONE]").unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            terminal.last()
        else {
            panic!("expected completed terminal");
        };
        let names: Vec<_> = response
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call.name()),
                _ => None,
            })
            .collect();
        assert_eq!(names, ["a", "b", "c"]);

        // Duplicate non-empty tool call ID across distinct indices is rejected.
        let mut duplicate = decoder();
        duplicate
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"a","arguments":"{}"}}]}}]}"#,
            )
            .unwrap();
        let error = duplicate
            .decode(
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call-1","type":"function","function":{"name":"b","arguments":"{}"}}]}}]}"#,
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(error.message().contains("duplicate tool call IDs"));
    }

    #[test]
    fn incremental_logprobs_and_audio_byte_accounting_is_exact_and_atomic() {
        let mut logprobs = None;
        let mut logprobs_bytes = 0;
        accumulate_logprobs(
            &mut logprobs,
            &mut logprobs_bytes,
            serde_json::json!({"content": [{"token": "a", "logprob": -0.1}]}),
        )
        .unwrap();
        assert_eq!(
            logprobs_bytes,
            serde_json::to_vec(logprobs.as_ref().unwrap())
                .unwrap()
                .len()
        );
        accumulate_logprobs(
            &mut logprobs,
            &mut logprobs_bytes,
            serde_json::json!({"content": [{"token": "你", "logprob": -0.2}], "refusal": []}),
        )
        .unwrap();
        assert_eq!(
            logprobs_bytes,
            serde_json::to_vec(logprobs.as_ref().unwrap())
                .unwrap()
                .len()
        );
        let before = logprobs.clone();
        let before_bytes = logprobs_bytes;
        let error = accumulate_logprobs(
            &mut logprobs,
            &mut logprobs_bytes,
            serde_json::json!({"content": [{"token": "x".repeat(DEFAULT_OPAQUE_ITEM_LIMIT)}]}),
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
        assert_eq!(logprobs, before);
        assert_eq!(logprobs_bytes, before_bytes);

        let mut audio = None;
        let mut audio_bytes = 0;
        accumulate_audio(
            &mut audio,
            &mut audio_bytes,
            &serde_json::json!({"id": "aud_1", "data": "AA", "transcript": "你"}),
        )
        .unwrap();
        assert_eq!(
            audio_bytes,
            serde_json::to_vec(audio.as_ref().unwrap()).unwrap().len()
        );
        accumulate_audio(
            &mut audio,
            &mut audio_bytes,
            &serde_json::json!({"id": "aud_1", "data": "BB", "transcript": "\"好\"\n"}),
        )
        .unwrap();
        assert_eq!(
            audio_bytes,
            serde_json::to_vec(audio.as_ref().unwrap()).unwrap().len()
        );
        let before_audio = audio.clone();
        let before_audio_bytes = audio_bytes;
        let error = accumulate_audio(
            &mut audio,
            &mut audio_bytes,
            &serde_json::json!({"data": "A".repeat(DEFAULT_OPAQUE_ITEM_LIMIT)}),
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
        assert_eq!(audio, before_audio);
        assert_eq!(audio_bytes, before_audio_bytes);
    }
}
