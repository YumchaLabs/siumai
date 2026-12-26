use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, DecoderLifecycle, Error, ErrorKind, ExecutionOwner,
    LanguageResponse, LanguageStreamDecoder, LanguageStreamEvent, ModelId, PartialLanguageOutput,
    ProviderScope, PublicDiagnosticText, ResponseDiagnostics, StreamTerminal, ToolCall, Usage,
    UsageUpdate,
};

use crate::partial_output;

use super::language::{
    InteractionStatus, InteractionUsageWire, InteractionWire, decode_usage, project_interaction,
    project_step, step_type, valid_bounded_text,
};

const MAX_STREAM_TEXT_BYTES: usize = 16 * 1024 * 1024;
const MAX_STREAM_SIGNATURE_BYTES: usize = 1024 * 1024;
const MAX_STREAM_STEPS: usize = 256;
const MAX_STREAM_ID_BYTES: usize = 4 * 1024;
const MAX_STREAM_CONTENT_PARTS: usize = 256;
const MAX_STREAM_VALUE_DEPTH: usize = 16;
const MAX_STREAM_STEP_BYTES: usize = 64 * 1024 * 1024;

/// Stable v1 Gemini Interactions SSE decoder.
///
/// The 2026-12-06 `store: false` capture omits the interaction IDs and initial
/// status of the [Interactions lifecycle events](https://aistudio.google.com/api-reference/interactions-api?api-version=v1).
pub struct InteractionsStreamDecoder {
    scope: ProviderScope,
    requested_model: ModelId,
    lifecycle: DecoderLifecycle,
    diagnostics: ResponseDiagnostics,
    interaction_id: Option<String>,
    observed_model: Option<ModelId>,
    opaque_emitted_with_requested_model: bool,
    started: bool,
    open_steps: BTreeMap<usize, OpenStep>,
    finished_steps: BTreeMap<usize, Value>,
    usage: Option<(usize, InteractionUsageWire)>,
    step_usage: BTreeMap<usize, Usage>,
    done_seen: bool,
}

impl std::fmt::Debug for InteractionsStreamDecoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("InteractionsStreamDecoder")
            .field("lifecycle", &self.lifecycle)
            .field("has_interaction_id", &self.interaction_id.is_some())
            .field("started", &self.started)
            .field("open_step_count", &self.open_steps.len())
            .field("finished_step_count", &self.finished_steps.len())
            .finish()
    }
}

impl InteractionsStreamDecoder {
    pub fn new(scope: ProviderScope, requested_model: ModelId) -> Self {
        Self {
            scope,
            requested_model,
            lifecycle: DecoderLifecycle::default(),
            diagnostics: ResponseDiagnostics::default(),
            interaction_id: None,
            observed_model: None,
            opaque_emitted_with_requested_model: false,
            started: false,
            open_steps: BTreeMap::new(),
            finished_steps: BTreeMap::new(),
            usage: None,
            step_usage: BTreeMap::new(),
            done_seen: false,
        }
    }

    fn decode_event(&mut self, frame: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        let envelope = serde_json::from_str::<EventEnvelope>(frame).map_err(|source| {
            Error::new(
                ErrorKind::Protocol,
                "provider returned malformed Gemini Interactions SSE JSON",
            )
            .with_source(source)
        })?;
        let EventEnvelope {
            event_type,
            interaction_id,
            value,
        } = envelope;
        self.ensure_interaction_id(interaction_id.as_deref())?;
        let value = Value::Object(value);
        match event_type.as_str() {
            "interaction.created" => self.created(value, interaction_id),
            "interaction.status_update" => self.status_update(value),
            "step.start" => self.step_start(value),
            "step.delta" => self.step_delta(value),
            "step.stop" => self.step_stop(value),
            "interaction.completed" => self.completed(value, None),
            "interaction.failed" => self.completed(value, Some(InteractionStatus::Failed)),
            "interaction.cancelled" => self.completed(value, Some(InteractionStatus::Cancelled)),
            "error" => self.error_event(value),
            // Interactions is an extensible event stream. Unknown events may
            // carry provider additions; the terminal event still settles the
            // portable response.
            _ => Ok(Vec::new()),
        }
    }

    fn created(
        &mut self,
        value: Value,
        interaction_id: Option<String>,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let event =
            serde_json::from_value::<InteractionLifecycleEvent>(value).map_err(|source| {
                Error::protocol_violation("Gemini interaction.created event is malformed")
                    .with_source(source)
            })?;
        if self.started {
            return Err(Error::protocol_violation(
                "Gemini Interactions stream emitted interaction.created more than once",
            ));
        }
        let interaction = event.interaction.ok_or_else(|| {
            Error::protocol_violation("Gemini interaction.created event omitted its interaction")
        })?;
        if interaction.status.unwrap_or(InteractionStatus::InProgress)
            != InteractionStatus::InProgress
        {
            return Err(Error::protocol_violation(
                "Gemini interaction.created event carried a non-starting status",
            ));
        }
        self.ensure_interaction_id(interaction.id.as_deref())?;
        if let Some(model) = parse_optional_model(interaction.model)? {
            self.observed_model = Some(model);
        }
        let display_model = self
            .observed_model
            .clone()
            .unwrap_or_else(|| self.requested_model.clone());
        self.started = true;
        Ok(vec![LanguageStreamEvent::Started {
            id: interaction.id.or(interaction_id),
            model: Some(display_model),
        }])
    }

    fn status_update(&self, value: Value) -> Result<Vec<LanguageStreamEvent>, Error> {
        serde_json::from_value::<StatusUpdateEvent>(value).map_err(|source| {
            Error::protocol_violation("Gemini interaction status event is malformed")
                .with_source(source)
        })?;
        Ok(Vec::new())
    }

    fn step_start(&mut self, value: Value) -> Result<Vec<LanguageStreamEvent>, Error> {
        let event = serde_json::from_value::<StepStartEvent>(value).map_err(|source| {
            Error::protocol_violation("Gemini step.start event is malformed").with_source(source)
        })?;
        self.ensure_step_index(event.index)?;
        if self.open_steps.contains_key(&event.index)
            || self.finished_steps.contains_key(&event.index)
        {
            return Err(Error::protocol_violation(
                "Gemini Interactions stream reused a step index",
            ));
        }
        let kind = step_type(&event.step)?;
        let block_id = format!(
            "{}:{}",
            self.interaction_id.as_deref().unwrap_or("interaction"),
            event.index
        );
        let (state, events) = match kind {
            "model_output" => OpenStep::model_output(event.step, block_id)?,
            "thought" => OpenStep::thought(event.step, block_id)?,
            "function_call" => OpenStep::function_call(event.step)?,
            _ => {
                validate_stream_value(&event.step, 0)?;
                if is_builtin_tool_step(&event.step) {
                    validate_builtin_metadata(&event.step)?;
                }
                let accumulated_bytes = encoded_value_len(&event.step)?;
                if accumulated_bytes > MAX_STREAM_STEP_BYTES {
                    return Err(Error::new(
                        ErrorKind::ResponseLimit,
                        "Gemini provider-native step exceeded the stream limit",
                    ));
                }
                (
                    OpenStep::Opaque {
                        raw: event.step,
                        accumulated_bytes,
                    },
                    Vec::new(),
                )
            }
        };
        self.open_steps.insert(event.index, state);
        Ok(events)
    }

    fn step_delta(&mut self, value: Value) -> Result<Vec<LanguageStreamEvent>, Error> {
        let event = serde_json::from_value::<StepDeltaEvent>(value).map_err(|source| {
            Error::protocol_violation("Gemini step.delta event is malformed").with_source(source)
        })?;
        let state = self.open_steps.get_mut(&event.index).ok_or_else(|| {
            Error::protocol_violation("Gemini step.delta referenced an unopened step")
        })?;
        let mut events = state.apply_delta(event.delta)?;
        if let Some(usage) = event.metadata.and_then(|metadata| metadata.total_usage) {
            events.push(self.record_usage_snapshot(event.index, usage)?);
        }
        Ok(events)
    }

    fn step_stop(&mut self, value: Value) -> Result<Vec<LanguageStreamEvent>, Error> {
        let event = serde_json::from_value::<StepStopEvent>(value).map_err(|source| {
            Error::protocol_violation("Gemini step.stop event is malformed").with_source(source)
        })?;
        let state = self.open_steps.remove(&event.index).ok_or_else(|| {
            Error::protocol_violation("Gemini step.stop referenced an unopened step")
        })?;
        let (raw, mut events) = state.finish()?;
        let model = self
            .observed_model
            .as_ref()
            .unwrap_or(&self.requested_model)
            .clone();
        let mut projected = Vec::new();
        let mut warnings = Vec::new();
        project_step(&raw, &self.scope, &model, &mut projected, &mut warnings)?;
        for part in &projected {
            match part {
                ContentPart::ToolCall(call) => {
                    if !events
                        .iter()
                        .any(|event| matches!(event, LanguageStreamEvent::ToolCall(existing) if existing == call))
                    {
                        events.push(LanguageStreamEvent::ToolCall(call.clone()));
                    }
                }
                ContentPart::ProviderOpaque(item) => {
                    if self.observed_model.is_none() {
                        self.opaque_emitted_with_requested_model = true;
                    }
                    events.push(LanguageStreamEvent::ProviderOpaque(item.clone()));
                }
                ContentPart::Citation(citation) => {
                    events.push(LanguageStreamEvent::Citation(citation.clone()));
                }
                _ => {}
            }
        }
        self.finished_steps.insert(event.index, raw);
        if let Some(usage) = event.usage {
            events.push(self.record_usage_snapshot(event.index, usage)?);
        } else if let Some(step_usage) = event.step_usage {
            let step_usage = decode_usage(Some(step_usage))?;
            self.step_usage.insert(event.index, step_usage.clone());
            events.push(LanguageStreamEvent::Usage(UsageUpdate::delta(step_usage)));
        }
        Ok(events)
    }

    fn record_usage_snapshot(
        &mut self,
        index: usize,
        wire: InteractionUsageWire,
    ) -> Result<LanguageStreamEvent, Error> {
        let usage = decode_usage(Some(wire.clone()))?;
        self.usage = Some((index, wire));
        Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage)))
    }

    fn trailing_step_usage(&self, snapshot: Option<Usage>) -> Option<Usage> {
        let covered = self.usage.as_ref().map(|(index, _)| *index);
        self.step_usage
            .iter()
            .filter(|&(&index, _)| covered.is_none_or(|covered| index > covered))
            .map(|(_, usage)| usage)
            .fold(snapshot, |total, usage| {
                Some(total.map_or_else(|| usage.clone(), |total| total.checked_add(usage)))
            })
    }

    fn completed(
        &mut self,
        value: Value,
        implied_status: Option<InteractionStatus>,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let event =
            serde_json::from_value::<InteractionLifecycleEvent>(value).map_err(|source| {
                Error::protocol_violation("Gemini interaction terminal event is malformed")
                    .with_source(source)
            })?;
        let interaction = event.interaction.unwrap_or_default();
        self.ensure_interaction_id(interaction.id.as_deref())?;
        let status = interaction.status.or(implied_status).ok_or_else(|| {
            Error::protocol_violation("Gemini interaction terminal event omitted its status")
        })?;
        if implied_status.is_some_and(|expected| status != expected) {
            return Err(Error::protocol_violation(
                "Gemini interaction terminal event contradicted its status",
            ));
        }
        if self.observed_model.is_none() {
            if self.opaque_emitted_with_requested_model {
                self.observed_model = Some(self.requested_model.clone());
            } else if let Some(model) = parse_optional_model(interaction.model)? {
                self.observed_model = Some(model);
            }
        }
        let model = self
            .observed_model
            .clone()
            .unwrap_or_else(|| self.requested_model.clone());

        if !self.open_steps.is_empty() {
            let error = match status {
                InteractionStatus::Failed if interaction.steps.is_none() => {
                    Error::new(ErrorKind::Provider, "Gemini interaction failed")
                }
                InteractionStatus::Cancelled if interaction.steps.is_none() => {
                    Error::new(ErrorKind::Cancelled, "Gemini interaction was cancelled")
                }
                _ => {
                    return Err(Error::protocol_violation(
                        "Gemini interaction completed before all open steps stopped",
                    ));
                }
            };
            if let Some(usage) = interaction.usage {
                self.usage = Some((0, usage));
                self.step_usage.clear();
            }
            return Ok(self.terminal_events(self.failure_terminal(error), model));
        }

        let has_terminal_steps = interaction.steps.is_some();
        let has_terminal_usage = interaction.usage.is_some();
        let streamed_steps = || self.finished_steps.values().cloned().collect();
        let wire = InteractionWire {
            id: self.interaction_id.clone(),
            status,
            model: Some(model.as_str().to_string()),
            steps: interaction.steps.unwrap_or_else(streamed_steps),
            usage: interaction
                .usage
                .or_else(|| self.usage.as_ref().map(|(_, wire)| wire.clone())),
            service_tier: interaction.service_tier,
            created: interaction.created,
            updated: interaction.updated,
        };
        let fallback_usage = if has_terminal_usage {
            None
        } else {
            self.trailing_step_usage(
                wire.usage
                    .clone()
                    .map(|usage| decode_usage(Some(usage)))
                    .transpose()?,
            )
        };
        let response = project_interaction(
            wire,
            &self.scope,
            &self.requested_model,
            self.finished_steps.values().filter(|_| has_terminal_steps),
            fallback_usage,
        )?;
        Ok(self.terminal_events(terminal_event(response), model))
    }

    fn terminal_events(
        &mut self,
        terminal: StreamTerminal,
        model: ModelId,
    ) -> Vec<LanguageStreamEvent> {
        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            events.push(LanguageStreamEvent::Started {
                id: self.interaction_id.clone(),
                model: Some(model),
            });
        }
        events.push(LanguageStreamEvent::Terminal(terminal));
        events
    }

    fn error_event(&mut self, value: Value) -> Result<Vec<LanguageStreamEvent>, Error> {
        let event = serde_json::from_value::<ErrorEvent>(value).map_err(|source| {
            Error::protocol_violation("Gemini interaction error event is malformed")
                .with_source(source)
        })?;
        self.ensure_interaction_id(
            event
                .interaction
                .as_ref()
                .and_then(|interaction| interaction.id.as_deref()),
        )?;
        let error_value = event.error.as_ref();
        let error = self.in_band_error(
            error_value
                .and_then(|error| error.get("code"))
                .and_then(Value::as_str),
            error_value,
        );
        Ok(vec![LanguageStreamEvent::Terminal(
            self.failure_terminal(error),
        )])
    }

    fn in_band_error(&self, code: Option<&str>, error_value: Option<&Value>) -> Error {
        let kind = match code {
            Some("rate_limit_exceeded" | "resource_exhausted") => ErrorKind::RateLimited,
            Some("quota_exceeded") => ErrorKind::QuotaExceeded,
            Some("invalid_argument" | "not_found") => ErrorKind::InvalidInput,
            Some("unauthenticated") => ErrorKind::Authentication,
            Some("permission_denied") => ErrorKind::Authorization,
            Some("context_length_exceeded") => ErrorKind::ContextWindowExceeded,
            Some("unavailable") => ErrorKind::Unavailable,
            Some("cancelled") => ErrorKind::Cancelled,
            _ => ErrorKind::Provider,
        };
        let mut diagnostics = self.diagnostics.clone();
        if kind != ErrorKind::Provider
            && let Some(code) = code.and_then(|code| PublicDiagnosticText::new(code).ok())
        {
            diagnostics = diagnostics.with_provider_code(code);
        }
        if let Some(value) = error_value {
            diagnostics =
                crate::error::decode_rpc_error_value(value).merge_retry_after(diagnostics);
        }
        let message = match kind {
            ErrorKind::RateLimited => "Gemini rate limited the streaming request",
            ErrorKind::QuotaExceeded => "Gemini quota was exceeded",
            ErrorKind::InvalidInput => "Gemini rejected the streaming request",
            ErrorKind::Authentication => "Gemini authentication failed during streaming",
            ErrorKind::Authorization => "Gemini authorization failed during streaming",
            ErrorKind::ContextWindowExceeded => "Gemini context window was exceeded",
            ErrorKind::Unavailable => "Gemini was unavailable during streaming",
            ErrorKind::Cancelled => "Gemini interaction was cancelled",
            _ => "Gemini streaming failed",
        };
        Error::new(kind, message).with_diagnostics(diagnostics)
    }

    fn failure_terminal(&self, error: Error) -> StreamTerminal {
        let partial = self.partial_output();
        if error.kind() == ErrorKind::Cancelled {
            StreamTerminal::Cancelled {
                reason: error.message().to_string(),
                partial,
            }
        } else {
            StreamTerminal::Failed { error, partial }
        }
    }

    fn partial_output(&self) -> Option<PartialLanguageOutput> {
        let model = self
            .observed_model
            .as_ref()
            .unwrap_or(&self.requested_model);
        let mut content = Vec::new();
        let mut warnings = Vec::new();
        for step in self.finished_steps.values() {
            project_step(step, &self.scope, model, &mut content, &mut warnings).ok()?;
        }
        for step in self.open_steps.values() {
            content.extend(step.partial_content());
        }
        let snapshot = self
            .usage
            .as_ref()
            .map(|(_, wire)| decode_usage(Some(wire.clone())))
            .transpose()
            .ok()?;
        let usage = self.trailing_step_usage(snapshot).unwrap_or_default();
        partial_output(&content, &usage)
    }

    fn ensure_interaction_id(&mut self, id: Option<&str>) -> Result<(), Error> {
        let Some(id) = id else { return Ok(()) };
        if !valid_bounded_text(id, MAX_STREAM_ID_BYTES) {
            return Err(Error::protocol_violation(
                "Gemini interaction lifecycle event contained an invalid ID",
            ));
        }
        match &self.interaction_id {
            Some(existing) if existing != id => Err(Error::protocol_violation(
                "Gemini Interactions stream changed its interaction ID",
            )),
            Some(_) => Ok(()),
            None => {
                self.interaction_id = Some(id.to_string());
                Ok(())
            }
        }
    }

    fn ensure_step_index(&self, index: usize) -> Result<(), Error> {
        if index >= MAX_STREAM_STEPS {
            Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini Interactions stream exceeded the step-index limit",
            ))
        } else {
            Ok(())
        }
    }
}

impl LanguageStreamDecoder for InteractionsStreamDecoder {
    type ProtocolFrame = str;

    fn set_response_diagnostics(&mut self, diagnostics: ResponseDiagnostics) {
        self.diagnostics = diagnostics;
    }

    fn decode(&mut self, frame: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        let trimmed = frame.trim();
        if trimmed.is_empty() && !self.lifecycle.terminal_seen() && !self.lifecycle.finish_seen() {
            return Ok(Vec::new());
        }
        // Live v1/v1beta Interactions streams may follow the terminal lifecycle
        // event with a single `event: done` / `data: [DONE]` sentinel frame.
        if trimmed == "[DONE]" && !self.lifecycle.finish_seen() {
            if self.lifecycle.terminal_seen() {
                if self.done_seen {
                    return Err(Error::protocol_violation(
                        "Gemini Interactions stream emitted duplicate [DONE] frames",
                    ));
                }
                self.done_seen = true;
                return Ok(Vec::new());
            }
            return Err(Error::unexpected_eof());
        }
        self.lifecycle.ensure_decode_allowed()?;
        let events = self.decode_event(trimmed)?;
        self.lifecycle.record(&events)?;
        Ok(events)
    }

    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        if self.lifecycle.begin_finish()? {
            Ok(Vec::new())
        } else {
            Err(Error::unexpected_eof())
        }
    }

    fn terminal_seen(&self) -> bool {
        self.lifecycle.terminal_seen()
    }
}

enum OpenStep {
    ModelOutput {
        raw: Value,
        id: String,
        content: Vec<Value>,
        text_bytes: usize,
        accumulated_bytes: usize,
        text_started: bool,
    },
    Thought {
        raw: Value,
        id: String,
        text: String,
        signature: String,
        reasoning_started: bool,
        summary_delta_seen: bool,
    },
    FunctionCall {
        raw: Value,
        id: String,
        name: String,
        initial_arguments: Value,
        argument_text: String,
        delta_seen: bool,
    },
    Opaque {
        raw: Value,
        accumulated_bytes: usize,
    },
}

impl OpenStep {
    fn model_output(raw: Value, id: String) -> Result<(Self, Vec<LanguageStreamEvent>), Error> {
        let content = match raw.get("content") {
            Some(Value::Array(blocks)) if blocks.len() <= MAX_STREAM_CONTENT_PARTS => {
                blocks.clone()
            }
            Some(Value::Array(_)) => {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Gemini model-output start exceeded the content-part limit",
                ));
            }
            Some(_) => {
                return Err(Error::protocol_violation(
                    "Gemini model-output start content was not an array",
                ));
            }
            None => Vec::new(),
        };
        let accumulated_bytes = encoded_value_len(&raw)?;
        ensure_step_size(&raw)?;
        let mut text_bytes = 0usize;
        let mut events = Vec::new();
        let mut started = false;
        for block in &content {
            if block.get("type").and_then(Value::as_str) == Some("text")
                && let Some(initial) = block.get("text").and_then(Value::as_str)
            {
                text_bytes = text_bytes.checked_add(initial.len()).ok_or_else(|| {
                    Error::new(
                        ErrorKind::ResponseLimit,
                        "Gemini model output exceeded the stream text limit",
                    )
                })?;
                if text_bytes > MAX_STREAM_TEXT_BYTES {
                    return Err(Error::new(
                        ErrorKind::ResponseLimit,
                        "Gemini model output exceeded the stream text limit",
                    ));
                }
                if !started && !initial.is_empty() {
                    started = true;
                    events.push(LanguageStreamEvent::TextStart { id: id.clone() });
                }
                if !initial.is_empty() {
                    events.push(LanguageStreamEvent::TextDelta {
                        id: id.clone(),
                        delta: initial.to_string(),
                    });
                }
            }
        }
        Ok((
            Self::ModelOutput {
                raw,
                id,
                content,
                text_bytes,
                accumulated_bytes,
                text_started: started,
            },
            events,
        ))
    }

    fn thought(raw: Value, id: String) -> Result<(Self, Vec<LanguageStreamEvent>), Error> {
        ensure_step_size(&raw)?;
        let text = super::language::thought_text(&raw)?;
        let signature = raw
            .get("signature")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if signature.len() > MAX_STREAM_SIGNATURE_BYTES {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini thought signature exceeded the stream limit",
            ));
        }
        let reasoning_started = !text.is_empty();
        let mut events = Vec::new();
        if reasoning_started {
            events.push(LanguageStreamEvent::ReasoningStart { id: id.clone() });
            events.push(LanguageStreamEvent::ReasoningDelta {
                id: id.clone(),
                delta: text.clone(),
            });
        }
        Ok((
            Self::Thought {
                raw,
                id,
                text,
                signature,
                reasoning_started,
                summary_delta_seen: false,
            },
            events,
        ))
    }

    fn function_call(raw: Value) -> Result<(Self, Vec<LanguageStreamEvent>), Error> {
        ensure_step_size(&raw)?;
        let fields = super::language::function_call_fields(&raw)?;
        if !fields.arguments.is_object() {
            return Err(Error::protocol_violation(
                "Gemini function-call start arguments must be a JSON object",
            ));
        }
        let id = fields.id.to_string();
        let name = fields.name.to_string();
        let initial_arguments = fields.arguments.clone();
        Ok((
            Self::FunctionCall {
                raw,
                id: id.clone(),
                name: name.clone(),
                initial_arguments,
                argument_text: String::new(),
                delta_seen: false,
            },
            vec![LanguageStreamEvent::ToolInputStart {
                id,
                name,
                owner: ExecutionOwner::Local,
            }],
        ))
    }

    fn apply_delta(&mut self, delta: Value) -> Result<Vec<LanguageStreamEvent>, Error> {
        let kind = delta
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::protocol_violation("Gemini step delta omitted its type"))?
            .to_string();
        match (self, kind.as_str()) {
            (
                Self::ModelOutput {
                    id,
                    content,
                    text_bytes,
                    accumulated_bytes,
                    text_started,
                    ..
                },
                "text",
            ) => {
                let text_delta = delta
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::protocol_violation("Gemini text delta omitted its text"))?
                    .to_string();
                if text_delta.is_empty()
                    && delta.as_object().is_some_and(|fields| fields.len() == 2)
                {
                    return Ok(Vec::new());
                }
                *text_bytes = text_bytes.checked_add(text_delta.len()).ok_or_else(|| {
                    Error::new(
                        ErrorKind::ResponseLimit,
                        "Gemini model output exceeded the stream text limit",
                    )
                })?;
                if *text_bytes > MAX_STREAM_TEXT_BYTES {
                    return Err(Error::new(
                        ErrorKind::ResponseLimit,
                        "Gemini model output exceeded the stream text limit",
                    ));
                }
                record_delta_bytes(accumulated_bytes, &delta)?;
                merge_model_output_delta(content, delta)?;
                if text_delta.is_empty() {
                    return Ok(Vec::new());
                }
                let mut events = Vec::new();
                if !*text_started {
                    *text_started = true;
                    events.push(LanguageStreamEvent::TextStart { id: id.clone() });
                }
                events.push(LanguageStreamEvent::TextDelta {
                    id: id.clone(),
                    delta: text_delta,
                });
                Ok(events)
            }
            (
                Self::ModelOutput {
                    content,
                    accumulated_bytes,
                    ..
                },
                _,
            ) => {
                record_delta_bytes(accumulated_bytes, &delta)?;
                merge_model_output_delta(content, delta)?;
                Ok(Vec::new())
            }
            (
                Self::Thought {
                    id,
                    text,
                    reasoning_started,
                    summary_delta_seen,
                    ..
                },
                "thought_summary",
            ) => {
                let content = delta.get("content").ok_or_else(|| {
                    Error::protocol_violation("Gemini thought summary delta omitted content")
                })?;
                if content.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(Error::protocol_violation(
                        "Gemini thought summary delta was not text",
                    ));
                }
                let delta = content.get("text").and_then(Value::as_str).ok_or_else(|| {
                    Error::protocol_violation("Gemini thought summary delta omitted text")
                })?;
                if delta.is_empty() {
                    return Ok(Vec::new());
                }
                push_bounded(text, delta, MAX_STREAM_TEXT_BYTES)?;
                *summary_delta_seen = true;
                let mut events = Vec::new();
                if !*reasoning_started {
                    *reasoning_started = true;
                    events.push(LanguageStreamEvent::ReasoningStart { id: id.clone() });
                }
                events.push(LanguageStreamEvent::ReasoningDelta {
                    id: id.clone(),
                    delta: delta.to_string(),
                });
                Ok(events)
            }
            (Self::Thought { signature, .. }, "thought_signature") => {
                let delta = delta
                    .get("signature")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::protocol_violation(
                            "Gemini thought signature delta omitted its value",
                        )
                    })?;
                push_bounded(signature, delta, MAX_STREAM_SIGNATURE_BYTES)?;
                Ok(Vec::new())
            }
            (
                Self::FunctionCall {
                    id,
                    argument_text,
                    delta_seen,
                    ..
                },
                "arguments_delta",
            ) => {
                let delta = delta
                    .get("arguments")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::protocol_violation("Gemini arguments delta omitted its text")
                    })?;
                push_bounded(argument_text, delta, DEFAULT_TOOL_INPUT_BYTE_LIMIT)?;
                *delta_seen = true;
                Ok(vec![LanguageStreamEvent::ToolInputDelta {
                    id: id.clone(),
                    delta: delta.to_string(),
                }])
            }
            (
                Self::Opaque {
                    raw,
                    accumulated_bytes,
                },
                _,
            ) => {
                validate_stream_value(&delta, 0)?;
                let replace_step_metadata = is_builtin_tool_step(raw);
                if replace_step_metadata {
                    validate_builtin_metadata(&delta)?;
                }
                record_delta_bytes(accumulated_bytes, &delta)?;
                merge_delta_value(raw, delta, 0, replace_step_metadata)?;
                Ok(Vec::new())
            }
            _ => Err(Error::protocol_violation(
                "Gemini step delta does not match its open step",
            )),
        }
    }

    fn finish(self) -> Result<(Value, Vec<LanguageStreamEvent>), Error> {
        match self {
            Self::ModelOutput {
                mut raw,
                id,
                content,
                text_started,
                ..
            } => {
                raw["content"] = Value::Array(content);
                ensure_step_size(&raw)?;
                let mut events = Vec::new();
                if text_started {
                    events.push(LanguageStreamEvent::TextEnd { id });
                }
                Ok((raw, events))
            }
            Self::Thought {
                mut raw,
                id,
                text,
                signature,
                reasoning_started,
                summary_delta_seen,
            } => {
                if summary_delta_seen {
                    raw["summary"] = json!([{"type": "text", "text": text}]);
                }
                if !signature.is_empty() {
                    raw["signature"] = Value::String(signature);
                }
                ensure_step_size(&raw)?;
                let events = reasoning_started
                    .then(|| LanguageStreamEvent::ReasoningEnd { id })
                    .into_iter()
                    .collect();
                Ok((raw, events))
            }
            Self::FunctionCall {
                mut raw,
                id,
                name,
                initial_arguments,
                argument_text,
                delta_seen,
            } => {
                let arguments = if delta_seen {
                    let parsed =
                        serde_json::from_str::<Value>(&argument_text).map_err(|source| {
                            Error::protocol_violation(
                                "Gemini streamed function arguments are not valid JSON",
                            )
                            .with_source(source)
                        })?;
                    if !parsed.is_object() {
                        return Err(Error::protocol_violation(
                            "Gemini streamed function arguments must be a JSON object",
                        ));
                    }
                    if initial_arguments
                        .as_object()
                        .is_some_and(|object| !object.is_empty())
                        && initial_arguments != parsed
                    {
                        return Err(Error::protocol_violation(
                            "Gemini function-call start and delta arguments disagree",
                        ));
                    }
                    parsed
                } else {
                    initial_arguments
                };
                raw["arguments"] = arguments.clone();
                let call = ToolCall::local(id, name, arguments).map_err(|source| {
                    Error::protocol_violation(
                        "Gemini streamed an invalid caller-executed function call",
                    )
                    .with_source(source)
                })?;
                Ok((raw, vec![LanguageStreamEvent::ToolCall(call)]))
            }
            Self::Opaque { raw, .. } => Ok((raw, Vec::new())),
        }
    }

    fn partial_content(&self) -> Vec<ContentPart> {
        match self {
            Self::ModelOutput { content, .. } => content
                .iter()
                .filter_map(|part| {
                    (part.get("type").and_then(Value::as_str) == Some("text"))
                        .then(|| part.get("text").and_then(Value::as_str))
                        .flatten()
                        .filter(|text| !text.is_empty())
                        .map(|text| ContentPart::Text {
                            text: text.to_string(),
                        })
                })
                .collect(),
            Self::Thought { text, .. } if !text.is_empty() => {
                vec![ContentPart::Reasoning { text: text.clone() }]
            }
            Self::Thought { .. } | Self::FunctionCall { .. } | Self::Opaque { .. } => Vec::new(),
        }
    }
}

fn terminal_event(response: Result<LanguageResponse, Error>) -> StreamTerminal {
    match response {
        Ok(response) => StreamTerminal::Completed {
            response: Box::new(response),
        },
        Err(mut error) if error.kind() == ErrorKind::Cancelled => {
            let partial = error.take_partial();
            StreamTerminal::Cancelled {
                reason: error.message().to_string(),
                partial,
            }
        }
        Err(mut error) => {
            let partial = error.take_partial();
            StreamTerminal::Failed { error, partial }
        }
    }
}

fn parse_optional_model(value: Option<String>) -> Result<Option<ModelId>, Error> {
    value
        .as_deref()
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(ModelId::new)
        .transpose()
        .map_err(|source| {
            Error::protocol_violation("Gemini stream returned an invalid model ID")
                .with_source(source)
        })
}

fn push_bounded(target: &mut String, delta: &str, maximum: usize) -> Result<(), Error> {
    if target.len().saturating_add(delta.len()) > maximum {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini stream accumulation exceeded its protocol limit",
        ));
    }
    target.push_str(delta);
    Ok(())
}

fn encoded_value_len(value: &Value) -> Result<usize, Error> {
    serde_json::to_vec(value)
        .map(|encoded| encoded.len())
        .map_err(|source| {
            Error::new(
                ErrorKind::Internal,
                "Gemini stream value could not be measured",
            )
            .with_source(source)
        })
}

fn ensure_step_size(step: &Value) -> Result<(), Error> {
    if encoded_value_len(step)? > MAX_STREAM_STEP_BYTES {
        Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini streamed step exceeded the protocol limit",
        ))
    } else {
        Ok(())
    }
}

fn record_delta_bytes(total: &mut usize, delta: &Value) -> Result<(), Error> {
    *total = total
        .checked_add(encoded_value_len(delta)?)
        .ok_or_else(|| {
            Error::new(
                ErrorKind::ResponseLimit,
                "Gemini streamed step exceeded the protocol limit",
            )
        })?;
    if *total > MAX_STREAM_STEP_BYTES {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini streamed step exceeded the protocol limit",
        ));
    }
    Ok(())
}

fn merge_model_output_delta(content: &mut Vec<Value>, delta: Value) -> Result<(), Error> {
    validate_stream_value(&delta, 0)?;
    let kind = delta
        .get("type")
        .and_then(Value::as_str)
        .filter(|value| valid_bounded_text(value, 128))
        .ok_or_else(|| Error::protocol_violation("Gemini model-output delta has an invalid type"))?
        .to_string();
    if kind == "text_annotation_delta" {
        let mut fields = match delta {
            Value::Object(fields) => fields,
            _ => {
                return Err(Error::protocol_violation(
                    "Gemini text annotation delta was not an object",
                ));
            }
        };
        let mut incoming = match (fields.remove("annotations"), fields.remove("annotation")) {
            (Some(Value::Array(items)), None) => items,
            (None, Some(item @ Value::Object(_))) => vec![item],
            _ => {
                return Err(Error::protocol_violation(
                    "Gemini text annotation delta omitted its annotations",
                ));
            }
        };
        let target = content
            .iter_mut()
            .rev()
            .find_map(|block| {
                let fields = block.as_object_mut()?;
                (fields.get("type").and_then(Value::as_str) == Some("text")).then_some(fields)
            })
            .ok_or_else(|| {
                Error::protocol_violation("Gemini text annotation delta had no text target")
            })?;
        let annotations = target
            .entry("annotations")
            .or_insert_with(|| Value::Array(Vec::new()));
        let annotations = annotations.as_array_mut().ok_or_else(|| {
            Error::protocol_violation("Gemini text annotations were not an array")
        })?;
        if annotations.len().saturating_add(incoming.len()) > MAX_STREAM_CONTENT_PARTS {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini text annotations exceeded the stream limit",
            ));
        }
        annotations.append(&mut incoming);
        return Ok(());
    }
    if let Some(last) = content.last_mut()
        && last.get("type").and_then(Value::as_str) == Some(kind.as_str())
    {
        return merge_delta_value(last, delta, 0, false);
    }
    if content.len() >= MAX_STREAM_CONTENT_PARTS {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini model output exceeded the content-part limit",
        ));
    }
    content.push(delta);
    Ok(())
}

fn is_builtin_tool_step(step: &Value) -> bool {
    matches!(
        step.get("type").and_then(Value::as_str),
        Some(
            "google_search_call"
                | "google_search_result"
                | "code_execution_call"
                | "code_execution_result"
                | "url_context_call"
                | "url_context_result"
                | "file_search_call"
                | "file_search_result"
                | "google_maps_call"
                | "google_maps_result"
                | "mcp_server_tool_call"
                | "mcp_server_tool_result"
        )
    )
}

fn validate_stream_value(value: &Value, depth: usize) -> Result<(), Error> {
    if depth > MAX_STREAM_VALUE_DEPTH {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini provider-native delta exceeded the nesting limit",
        ));
    }
    match value {
        Value::Array(values) => {
            if values.len() > MAX_STREAM_CONTENT_PARTS {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Gemini provider-native delta exceeded the array limit",
                ));
            }
            for value in values {
                validate_stream_value(value, depth + 1)?;
            }
        }
        Value::Object(fields) => {
            for value in fields.values() {
                validate_stream_value(value, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn is_identity_field(key: &str) -> bool {
    matches!(key, "id" | "call_id" | "name" | "mime_type" | "uri")
}

fn is_builtin_metadata_string(key: &str) -> bool {
    is_identity_field(key) || matches!(key, "signature" | "server_name" | "search_type" | "status")
}

fn validate_builtin_metadata(step: &Value) -> Result<(), Error> {
    if let Some(fields) = step.as_object()
        && fields.iter().any(|(key, value)| {
            is_builtin_metadata_string(key) && !value.is_null() && !value.is_string()
        })
    {
        return Err(Error::protocol_violation(
            "Gemini built-in step metadata must be strings or null placeholders",
        ));
    }
    Ok(())
}

fn is_empty_metadata(value: &Value) -> bool {
    value.is_null() || value.as_str() == Some("")
}

fn merge_delta_value(
    target: &mut Value,
    delta: Value,
    depth: usize,
    replace_step_metadata: bool,
) -> Result<(), Error> {
    match (target, delta) {
        (Value::Object(target), Value::Object(delta)) => {
            for (key, value) in delta {
                if key == "type" {
                    if (depth > 0 || replace_step_metadata)
                        && target.get(&key).is_some_and(|existing| existing != &value)
                    {
                        return Err(Error::protocol_violation(
                            "Gemini provider-native delta changed its type",
                        ));
                    }
                    target.entry(key).or_insert(value);
                    continue;
                }
                if depth == 0 && is_identity_field(&key) {
                    if replace_step_metadata && is_empty_metadata(&value) {
                        continue;
                    }
                    if target.get(&key).is_some_and(|existing| {
                        existing != &value
                            && !(replace_step_metadata && is_empty_metadata(existing))
                    }) {
                        return Err(Error::protocol_violation(
                            "Gemini provider-native delta changed a stable identity field",
                        ));
                    }
                    target.insert(key, value);
                    continue;
                }
                if replace_step_metadata
                    && !matches!(key.as_str(), "arguments" | "result" | "content")
                    && (value.is_string() || is_builtin_metadata_string(&key))
                {
                    if !is_empty_metadata(&value) {
                        target.insert(key, value);
                    }
                    continue;
                }
                match target.get_mut(&key) {
                    Some(existing) => merge_delta_value(existing, value, depth + 1, false)?,
                    None => {
                        target.insert(key, value);
                    }
                }
            }
            Ok(())
        }
        (Value::Array(target), Value::Array(mut delta)) => {
            if target.len().saturating_add(delta.len()) > MAX_STREAM_CONTENT_PARTS {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Gemini provider-native delta exceeded the array limit",
                ));
            }
            target.append(&mut delta);
            Ok(())
        }
        (Value::String(target), Value::String(delta)) => {
            push_bounded(target, &delta, MAX_STREAM_STEP_BYTES)
        }
        (target, Value::String(delta)) if delta.is_empty() && !target.is_null() => Ok(()),
        (target, delta) => {
            *target = delta;
            Ok(())
        }
    }
}

#[derive(Deserialize)]
struct EventEnvelope {
    event_type: String,
    interaction_id: Option<String>,
    #[serde(flatten)]
    value: Map<String, Value>,
}

#[derive(Deserialize)]
struct InteractionLifecycleEvent {
    interaction: Option<PartialInteractionWire>,
}

#[derive(Default, Deserialize)]
struct PartialInteractionWire {
    #[serde(default)]
    id: Option<String>,
    status: Option<InteractionStatus>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default, alias = "outputs", deserialize_with = "present_steps")]
    steps: Option<Vec<Value>>,
    #[serde(default)]
    usage: Option<InteractionUsageWire>,
    #[serde(default)]
    service_tier: Option<String>,
    #[serde(default)]
    created: Option<String>,
    #[serde(default)]
    updated: Option<String>,
}

fn present_steps<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<Value>>, D::Error> {
    Option::deserialize(deserializer)
}

#[derive(Deserialize)]
struct StatusUpdateEvent {
    #[serde(rename = "status")]
    _status: InteractionStatus,
}

#[derive(Deserialize)]
struct StepStartEvent {
    index: usize,
    step: Value,
}

#[derive(Deserialize)]
struct StepDeltaEvent {
    index: usize,
    delta: Value,
    #[serde(default)]
    metadata: Option<StepDeltaMetadata>,
}

#[derive(Deserialize)]
struct StepDeltaMetadata {
    #[serde(default)]
    total_usage: Option<InteractionUsageWire>,
}

#[derive(Deserialize)]
struct StepStopEvent {
    index: usize,
    #[serde(default)]
    step_usage: Option<InteractionUsageWire>,
    #[serde(default)]
    usage: Option<InteractionUsageWire>,
}

#[derive(Deserialize)]
struct ErrorEvent {
    interaction: Option<ErrorInteractionWire>,
    error: Option<Value>,
}

#[derive(Deserialize)]
struct ErrorInteractionWire {
    id: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{
        ApiModeId, PlatformId, ProtocolId, ProviderId, ReplayDomain, ReplayDomainId,
    };

    fn decoder() -> InteractionsStreamDecoder {
        let scope = ProviderScope::new(ProviderId::new("google").unwrap())
            .with_platform(PlatformId::new("gemini-api").unwrap())
            .with_protocol(ProtocolId::new("gemini-interactions").unwrap())
            .with_api_mode(ApiModeId::new("interactions").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("google-gemini-api").unwrap(),
            ));
        InteractionsStreamDecoder::new(scope, ModelId::new("gemini-3.6-flash").unwrap())
    }

    #[test]
    fn created_accepts_partial_interaction_without_status() {
        let mut decoder = decoder();
        let started = decoder
            .decode(
                r#"{
            "event_type":"interaction.created",
            "interaction":{"id":"interaction-lite","model":"gemini-3.5-flash-lite"}
        }"#,
            )
            .unwrap();
        assert!(matches!(
            started.as_slice(),
            [LanguageStreamEvent::Started { id: Some(id), model: Some(model) }]
                if id == "interaction-lite" && model.as_str() == "gemini-3.5-flash-lite"
        ));
        let terminal = decoder.decode(r#"{
            "event_type":"interaction.completed",
            "interaction":{"id":"interaction-lite","model":"gemini-3.5-flash-lite","status":"completed"}
        }"#).unwrap();
        assert!(matches!(
            terminal.as_slice(),
            [LanguageStreamEvent::Terminal(
                StreamTerminal::Completed { .. }
            )]
        ));
        assert!(decoder.finish().unwrap().is_empty());
    }

    #[test]
    fn replays_live_store_false_stream_without_lifecycle_ids_or_terminal_steps() {
        let mut decoder = decoder();
        let capture = include_str!("../../tests/fixtures/interactions/store-false.sse");
        let frames: Vec<_> = capture
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect();
        assert_eq!(frames.len(), 10);
        let events: Vec<_> = frames
            .into_iter()
            .flat_map(|frame| decoder.decode(frame).unwrap())
            .collect();
        let [
            LanguageStreamEvent::Started {
                id: None,
                model: Some(model),
            },
            LanguageStreamEvent::ProviderOpaque(thought),
            LanguageStreamEvent::TextStart { id: start },
            LanguageStreamEvent::TextDelta {
                id: first_id,
                delta: first,
            },
            LanguageStreamEvent::TextDelta {
                id: second_id,
                delta: second,
            },
            LanguageStreamEvent::TextEnd { id: end },
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }),
        ] = events.as_slice()
        else {
            panic!("unexpected event sequence: {events:?}")
        };
        assert_eq!(model.as_str(), "gemini-3.5-flash-lite");
        assert_eq!(thought.data()["signature"], "...");
        assert_eq!((first.as_str(), second.as_str()), ("1 ", "2 3"));
        assert!(start == first_id && start == second_id && start == end);
        assert_eq!(response.id(), None);
        assert_eq!(response.model(), Some(model));
        assert_eq!(response.output_text().as_deref(), Some("1 2 3"));
        assert_eq!(response.usage().input_tokens_opt(), Some(9));
        assert_eq!(response.usage().output_tokens_opt(), Some(5));
        assert_eq!(response.usage().total_tokens_opt(), Some(14));
        assert_eq!(response.usage().cache_read_tokens_opt(), Some(0));
        assert_eq!(response.usage().reasoning_tokens_opt(), Some(0));
        assert!(decoder.terminal_seen());
        assert!(decoder.finish().unwrap().is_empty());
    }

    #[test]
    fn lifecycle_pins_the_first_explicit_id_and_inherits_it_at_completion() {
        for created in [json!({}), json!({"id": "interaction-1"})] {
            for mismatch in [
                json!({"event_type":"interaction.status_update", "interaction_id":"different", "status":"in_progress"}),
                json!({"event_type":"step.start", "interaction_id":"different", "index":0, "step":{"type":"thought"}}),
                json!({"event_type":"interaction.completed", "interaction":{"id":"different", "status":"completed"}}),
                json!({"event_type":"interaction.failed", "interaction_id":"different"}),
                json!({"event_type":"error", "interaction":{"id":"different"}}),
            ] {
                let mut decoder = decoder();
                decoder
                    .decode(
                        &json!({"event_type":"interaction.created", "interaction":created})
                            .to_string(),
                    )
                    .unwrap();
                decoder.decode(r#"{"event_type":"interaction.status_update", "interaction_id":"interaction-1", "status":"in_progress"}"#).unwrap();
                assert_eq!(
                    decoder.decode(&mismatch.to_string()).unwrap_err().kind(),
                    ErrorKind::ProtocolViolation
                );
            }
        }
        let mut decoder = decoder();
        decoder
            .decode(r#"{"event_type":"interaction.created", "interaction":{}}"#)
            .unwrap();
        decoder.decode(r#"{"event_type":"interaction.status_update", "interaction_id":"interaction-1", "status":"in_progress"}"#).unwrap();
        let terminal = decoder
            .decode(
                r#"{"event_type":"interaction.completed", "interaction":{"status":"completed"}}"#,
            )
            .unwrap();
        assert!(
            matches!(terminal.as_slice(), [LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })] if response.id() == Some("interaction-1"))
        );
    }

    #[test]
    fn explicit_terminal_outputs_must_match_streamed_steps() {
        let step = json!({"type":"model_output", "content":[{"type":"text", "text":"result"}]});
        for (outputs, matches_stream) in [(json!([]), false), (json!([step.clone()]), true)] {
            let mut decoder = decoder();
            decoder
                .decode(r#"{"event_type":"interaction.created", "interaction":{}}"#)
                .unwrap();
            decoder
                .decode(&json!({"event_type":"step.start", "index":0, "step":step}).to_string())
                .unwrap();
            decoder
                .decode(r#"{"event_type":"step.stop", "index":0}"#)
                .unwrap();
            let terminal = decoder.decode(&json!({"event_type":"interaction.completed", "interaction":{"status":"completed", "outputs": outputs}}).to_string());
            if matches_stream {
                assert!(
                    matches!(terminal.unwrap().as_slice(), [LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })] if response.output_text().as_deref() == Some("result"))
                );
            } else {
                assert_eq!(terminal.unwrap_err().kind(), ErrorKind::ProtocolViolation);
            }
        }
    }

    #[test]
    fn terminal_steps_cannot_reorder_builtin_tools_relative_to_text() {
        let call = json!({"type":"google_search_call", "id":"call-1"});
        let output = json!({"type":"model_output", "content":[{"type":"text", "text":"result"}]});
        for status in ["completed", "failed"] {
            let mut decoder = decoder();
            for (index, step) in [&call, &output].into_iter().enumerate() {
                for frame in [
                    json!({"event_type":"step.start", "index":index, "step":step}),
                    json!({"event_type":"step.stop", "index":index}),
                ] {
                    decoder.decode(&frame.to_string()).unwrap();
                }
            }
            let terminal = json!({
                "event_type":format!("interaction.{status}"),
                "interaction":{"status":status, "steps":[output, call]},
            });
            assert_eq!(
                decoder.decode(&terminal.to_string()).unwrap_err().kind(),
                ErrorKind::ProtocolViolation
            );
        }
    }

    #[test]
    fn failure_and_cancellation_without_id_keep_partial_output() {
        for (event_type, kind) in [
            ("interaction.failed", ErrorKind::Provider),
            ("interaction.cancelled", ErrorKind::Cancelled),
            ("error", ErrorKind::Provider),
        ] {
            let mut decoder = decoder();
            decoder
                .decode(r#"{"event_type":"interaction.created", "interaction":{}}"#)
                .unwrap();
            decoder
                .decode(r#"{"event_type":"step.start", "index":0, "step":{"type":"model_output"}}"#)
                .unwrap();
            decoder.decode(r#"{"event_type":"step.delta", "index":0, "delta":{"type":"text", "text":"partial"}}"#).unwrap();
            let events = decoder
                .decode(
                    &json!({"event_type":event_type, "error":{"code":"private-error-content"}})
                        .to_string(),
                )
                .unwrap();
            let partial = match &events[0] {
                LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }) => {
                    assert_eq!(error.kind(), kind);
                    assert!(!format!("{error:?}").contains("private-error-content"));
                    partial
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { partial, .. }) => {
                    assert_eq!(kind, ErrorKind::Cancelled);
                    partial
                }
                event => panic!("expected failure terminal, got {event:?}"),
            };
            assert_eq!(
                partial.as_ref().unwrap().output_text().as_deref(),
                Some("partial")
            );
            assert!(decoder.terminal_seen());
        }
    }

    #[test]
    fn failed_terminal_keeps_step_only_usage_without_portable_content() {
        let mut decoder = decoder();
        for frame in [
            json!({"event_type":"step.start", "index":0, "step":{"type":"model_output"}}),
            json!({"event_type":"step.stop", "index":0, "step_usage":{"total_tokens":0}}),
        ] {
            decoder.decode(&frame.to_string()).unwrap();
        }
        let events = decoder
            .decode(r#"{"event_type":"interaction.failed"}"#)
            .unwrap();
        let Some(StreamTerminal::Failed {
            partial: Some(partial),
            ..
        }) = events.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected a failure with step usage, got {events:?}");
        };
        assert!(partial.content().is_empty());
        assert_eq!(partial.usage().total_tokens_opt(), Some(0));
    }

    #[test]
    fn lifecycle_rejects_non_starting_created_status_and_missing_terminal_status() {
        for (event_type, interaction) in [
            (
                "interaction.created",
                json!({"id":"interaction-1","status":"completed"}),
            ),
            (
                "interaction.created",
                json!({"id":"interaction-1","status":"failed"}),
            ),
            ("interaction.completed", json!({"id":"interaction-1"})),
        ] {
            let error = decoder()
                .decode(&json!({"event_type":event_type,"interaction":interaction}).to_string())
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        }
    }

    #[test]
    fn streamed_tool_arguments_settle_once_as_canonical_json() {
        let mut decoder = decoder();
        let frames = [
            json!({
                "event_type": "interaction.created",
                "interaction": {
                    "id": "interaction-1",
                    "status": "in_progress",
                    "model": "gemini-3.6-flash"
                }
            }),
            json!({
                "event_type": "step.start",
                "index": 0,
                "step": {
                    "type": "function_call",
                    "id": "call/1",
                    "name": "lookup",
                    "arguments": {}
                }
            }),
            json!({
                "event_type": "step.delta",
                "index": 0,
                "delta": {
                    "type": "arguments_delta",
                    "arguments": "{\"key\":\"x\"}"
                }
            }),
            json!({"event_type": "step.stop", "index": 0}),
            json!({
                "event_type": "interaction.completed",
                "interaction": {
                    "id": "interaction-1",
                    "status": "requires_action",
                    "model": "gemini-3.6-flash",
                    "usage": {"total_input_tokens": 4, "total_output_tokens": 1}
                }
            }),
        ];
        let mut events = Vec::new();
        for frame in frames {
            events.extend(decoder.decode(&frame.to_string()).unwrap());
        }

        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        assert!(events.iter().any(|event| {
            matches!(
                event,
                LanguageStreamEvent::ToolCall(call)
                    if call.arguments() == &json!({"key": "x"})
            )
        }));
        assert!(matches!(decoder.finish(), Ok(events) if events.is_empty()));
    }

    #[test]
    fn streamed_builtin_steps_replace_metadata_and_keep_payload_deltas() {
        let cases = [
            (
                json!({"type":"google_search_call", "id":"", "signature":"initial-signature",
                    "search_type":"web_search", "arguments":{"queries":["first"]}}),
                json!({"type":"google_search_call", "id":"search-1", "signature":"search-signature",
                    "search_type":"image_search", "arguments":{"queries":["second"]}}),
                json!({"type":"google_search_call", "id":"", "signature":"", "search_type":""}),
                json!({"type":"google_search_call", "id":"search-1", "signature":"search-signature",
                    "search_type":"image_search", "arguments":{"queries":["first", "second"]}}),
            ),
            (
                json!({"type":"mcp_server_tool_result", "call_id":"", "server_name":"pending-server",
                    "signature":"initial-signature", "is_error":false, "result":[]}),
                json!({"type":"mcp_server_tool_result", "call_id":"mcp-1", "server_name":"tickets",
                    "signature":"result-signature", "is_error":true, "result":[{"type":"text", "text":"not found"}]}),
                json!({"type":"mcp_server_tool_result", "call_id":"", "server_name":"", "signature":""}),
                json!({"type":"mcp_server_tool_result", "call_id":"mcp-1", "server_name":"tickets",
                    "signature":"result-signature", "is_error":true, "result":[{"type":"text", "text":"not found"}]}),
            ),
            (
                json!({"type":"code_execution_result", "call_id":"code-1", "status":"running", "result":"4"}),
                json!({"type":"code_execution_result", "status":"completed", "result":"2\n"}),
                json!({"type":"code_execution_result", "status":""}),
                json!({"type":"code_execution_result", "call_id":"code-1", "status":"completed", "result":"42\n"}),
            ),
            (
                json!({"type":"code_execution_result", "call_id":null, "result":"4"}),
                json!({"type":"code_execution_result", "call_id":"code-2", "result":"4"}),
                json!({"type":"code_execution_result", "call_id":null, "result":""}),
                json!({"type":"code_execution_result", "call_id":"code-2", "result":"44"}),
            ),
            (
                json!({"type":"code_execution_call", "id":"code-3", "arguments":""}),
                json!({"type":"code_execution_call", "arguments":"4"}),
                json!({"type":"code_execution_call", "arguments":"4"}),
                json!({"type":"code_execution_call", "id":"code-3", "arguments":"44"}),
            ),
            (
                json!({"type":"mcp_server_tool_call", "id":"mcp-2", "name":"lookup",
                    "arguments":{"name":"Al", "id":42, "query":"4"}, "content":"4"}),
                json!({"type":"mcp_server_tool_call", "id":"mcp-2", "name":"lookup",
                    "arguments":{"name":"ice", "id":43, "query":"4"}, "content":"4"}),
                json!({"type":"mcp_server_tool_call", "id":"", "name":"",
                    "arguments":{"name":"", "query":""}, "content":""}),
                json!({"type":"mcp_server_tool_call", "id":"mcp-2", "name":"lookup",
                    "arguments":{"name":"Alice", "id":43, "query":"44"}, "content":"44"}),
            ),
        ];
        let steps: Vec<_> = cases.iter().map(|(_, _, _, expected)| expected).collect();
        for include_terminal_steps in [false, true] {
            let mut decoder = decoder();
            for (index, (start, update, next_update, expected)) in cases.iter().enumerate() {
                for frame in [
                    json!({"event_type":"step.start", "index":index, "step":start}),
                    json!({"event_type":"step.delta", "index":index, "delta":update}),
                    json!({"event_type":"step.delta", "index":index, "delta":next_update}),
                ] {
                    assert!(decoder.decode(&frame.to_string()).unwrap().is_empty());
                }
                let events = decoder
                    .decode(&json!({"event_type":"step.stop", "index":index}).to_string())
                    .unwrap();
                let [LanguageStreamEvent::ProviderOpaque(item)] = events.as_slice() else {
                    panic!("expected one provider-native step at step.stop");
                };
                assert_eq!(item.data(), expected);
            }
            let mut interaction = json!({"status":"completed"});
            if include_terminal_steps {
                interaction["steps"] = json!(steps);
            }
            let events = decoder
                .decode(
                    &json!({"event_type":"interaction.completed", "interaction":interaction})
                        .to_string(),
                )
                .unwrap();
            let [StreamTerminal::Completed { response }] = events
                .iter()
                .filter_map(LanguageStreamEvent::terminal)
                .collect::<Vec<_>>()
                .as_slice()
            else {
                panic!("expected one completed interaction");
            };
            let replayed: Vec<_> = response
                .content()
                .iter()
                .filter_map(|part| match part {
                    ContentPart::ProviderOpaque(item) => Some(item.data()),
                    _ => None,
                })
                .collect();
            assert_eq!(replayed, steps);
            assert!(decoder.finish().unwrap().is_empty());
        }
    }

    #[test]
    fn streamed_builtin_step_still_rejects_conflicting_non_empty_identity_field() {
        let mut decoder = decoder();
        assert!(
            decoder
                .decode(
                    &json!({
                        "event_type": "step.start",
                        "index": 0,
                        "step": {
                            "type": "mcp_server_tool_result",
                            "call_id": "mcp-1",
                            "server_name": "tickets"
                        }
                    })
                    .to_string()
                )
                .unwrap()
                .is_empty()
        );
        let error = decoder
            .decode(
                &json!({
                    "event_type": "step.delta",
                    "index": 0,
                    "delta": {
                        "type": "mcp_server_tool_result",
                        "call_id": "mcp-2"
                    }
                })
                .to_string(),
            )
            .expect_err("conflicting non-empty call_id must fail");
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    }

    #[test]
    fn builtin_step_start_and_delta_reject_non_string_metadata() {
        let start = json!({"type":"google_search_call"});
        for field in [
            "id",
            "call_id",
            "name",
            "mime_type",
            "uri",
            "signature",
            "search_type",
            "server_name",
            "status",
        ] {
            let mut invalid = start.clone();
            invalid[field] = json!(42);
            assert_eq!(
                decoder()
                    .decode(
                        &json!({"event_type":"step.start", "index":0, "step":invalid}).to_string()
                    )
                    .unwrap_err()
                    .kind(),
                ErrorKind::ProtocolViolation
            );
            let mut decoder = decoder();
            decoder
                .decode(&json!({"event_type":"step.start", "index":0, "step":start}).to_string())
                .unwrap();
            assert_eq!(
                decoder
                    .decode(
                        &json!({"event_type":"step.delta", "index":0, "delta":invalid}).to_string()
                    )
                    .unwrap_err()
                    .kind(),
                ErrorKind::ProtocolViolation
            );
        }
    }

    #[test]
    fn builtin_delta_rejects_conflicting_step_type() {
        let mut decoder = decoder();
        decoder
            .decode(r#"{"event_type":"step.start","index":0,"step":{"type":"google_search_call"}}"#)
            .unwrap();
        let error = decoder.decode(r#"{"event_type":"step.delta","index":0,"delta":{"type":"mcp_server_tool_result"}}"#).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    }

    #[test]
    fn builtin_delta_bounds_new_subtrees_and_accumulated_arrays() {
        let array = |count| json!({"items":vec![0; count]});
        let nested = |levels| (0..levels).fold(json!("leaf"), |inner, _| json!({"nested":inner}));
        let delta = |arguments| {
            json!({"event_type":"step.delta", "index":0, "delta":{"type":"google_search_call", "arguments":arguments}}).to_string()
        };
        for (arguments, within_limit) in [
            (array(MAX_STREAM_CONTENT_PARTS), true),
            (array(MAX_STREAM_CONTENT_PARTS + 1), false),
            (nested(MAX_STREAM_VALUE_DEPTH - 1), true),
            (nested(MAX_STREAM_VALUE_DEPTH), false),
        ] {
            let mut decoder = decoder();
            decoder
                .decode(
                    r#"{"event_type":"step.start","index":0,"step":{"type":"google_search_call"}}"#,
                )
                .unwrap();
            let result = decoder.decode(&delta(arguments));
            if within_limit {
                assert!(result.unwrap().is_empty());
            } else {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::ResponseLimit);
            }
        }
        let mut decoder = decoder();
        decoder
            .decode(r#"{"event_type":"step.start","index":0,"step":{"type":"google_search_call"}}"#)
            .unwrap();
        decoder
            .decode(&delta(array(MAX_STREAM_CONTENT_PARTS)))
            .unwrap();
        assert_eq!(
            decoder.decode(&delta(array(1))).unwrap_err().kind(),
            ErrorKind::ResponseLimit
        );
    }

    #[test]
    fn builtin_tools_and_local_function_round_trip_in_native_step_order() {
        use super::super::{InteractionLanguageConfig, encode_language_request};
        use siumai_core::LanguageRequest;

        let native_steps = [
            json!({"type":"google_search_call", "id":"search-1", "signature":"search-signature",
                "search_type":"web_search", "arguments":{"queries":["museum"]}}),
            json!({"type":"google_search_result", "call_id":"search-1", "signature":"search-result-signature",
                "result":[{"url":"https://example.com/museum", "title":"Museum"}]}),
            json!({"type":"function_call", "id":"local-1", "name":"lookup", "arguments":{"name":"museum"}}),
            json!({"type":"code_execution_call", "id":"code-1", "arguments":{"code":"print(42)"}}),
            json!({"type":"code_execution_result", "call_id":"code-1", "result":"42\n"}),
            json!({"type":"url_context_call", "id":"url-1", "arguments":{"urls":["https://example.com/museum"]}}),
            json!({"type":"url_context_result", "call_id":"url-1", "result":[{"url":"https://example.com/museum", "status":"success"}]}),
            json!({"type":"file_search_call", "id":"file-1", "arguments":{"queries":["museum"]}}),
            json!({"type":"file_search_result", "call_id":"file-1", "result":[{"file":"guide.pdf"}]}),
            json!({"type":"google_maps_call", "id":"maps-1", "arguments":{"queries":["museum"]}}),
            json!({"type":"google_maps_result", "call_id":"maps-1", "result":[{"places":[{"name":"Museum"}]}]}),
            json!({"type":"mcp_server_tool_call", "id":"mcp-1", "server_name":"tickets", "name":"lookup_ticket",
                "signature":"mcp-signature", "arguments":{"ticket_id":"ticket-1"}}),
        ];
        for (call_id, server_name, expected_server) in [
            ("mcp-1", None, Some("tickets")),
            ("mcp-1", Some(""), Some("tickets")),
            ("mcp-1", Some("reported-server"), Some("reported-server")),
            ("unmatched", None, None),
        ] {
            let mut mcp_result = json!({"type":"mcp_server_tool_result", "call_id":call_id, "name":"lookup_ticket",
                "signature":"mcp-result-signature", "is_error":true, "result":{"error":"not found"}});
            if let Some(server_name) = server_name {
                mcp_result["server_name"] = json!(server_name);
            }
            let mut decoder = decoder();
            let mut events = Vec::new();
            for (index, step) in native_steps.iter().chain([&mcp_result]).enumerate() {
                for frame in [
                    json!({"event_type":"step.start", "index":index, "step":step}),
                    json!({"event_type":"step.stop", "index":index}),
                ] {
                    events.extend(decoder.decode(&frame.to_string()).unwrap());
                }
            }
            let calls: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    LanguageStreamEvent::ToolCall(call) => Some(call),
                    _ => None,
                })
                .collect();
            let [call] = calls.as_slice() else {
                panic!("expected only the caller-executed function call");
            };
            assert_eq!(call.id(), "local-1");
            assert_eq!(call.owner(), &ExecutionOwner::Local);

            let events = decoder.decode(r#"{"event_type":"interaction.completed","interaction":{"status":"requires_action"}}"#).unwrap();
            let response = events
                .iter()
                .find_map(LanguageStreamEvent::terminal)
                .unwrap();
            let StreamTerminal::Completed { response } = response else {
                panic!("expected a completed interaction requiring a local result");
            };
            let history = response.project_assistant_history().into_message().unwrap();
            let replay = encode_language_request(
                &LanguageRequest::new(vec![history]),
                &decoder.requested_model,
                &decoder.scope,
                &InteractionLanguageConfig::default(),
                false,
            )
            .unwrap();
            if let Some(expected_server) = expected_server {
                mcp_result["server_name"] = json!(expected_server);
            }
            let expected: Vec<_> = native_steps.iter().chain([&mcp_result]).collect();
            assert_eq!(replay["input"], json!(expected));
        }
    }

    #[test]
    fn unknown_interaction_events_are_skipped_until_terminal() {
        let mut decoder = decoder();
        for frame in [
            json!({
                "event_type": "interaction.created",
                "interaction": {
                    "id": "interaction-unknown",
                    "status": "in_progress",
                    "model": "gemini-3.6-flash"
                }
            }),
            json!({"event_type": "future.provider.event", "value": {"x": 1}}),
            json!({
                "event_type": "interaction.completed",
                "interaction": {
                    "id": "interaction-unknown",
                    "status": "completed",
                    "model": "gemini-3.6-flash",
                    "steps": []
                }
            }),
        ] {
            decoder.decode(&frame.to_string()).unwrap();
        }
        assert!(decoder.terminal_seen());
    }

    #[test]
    fn streamed_model_output_preserves_media_and_cumulative_usage() {
        let mut decoder = decoder();
        let frames = [
            json!({
                "event_type": "interaction.created",
                "interaction": {
                    "id": "interaction-media",
                    "status": "in_progress",
                    "model": "gemini-3.6-flash"
                }
            }),
            json!({
                "event_type": "step.start",
                "index": 0,
                "step": {
                    "type": "model_output",
                    "content": [
                        {"type": "text", "text": "hello "},
                        {
                            "type": "image",
                            "uri": "https://example.invalid/image.png",
                            "mime_type": "image/png"
                        }
                    ]
                }
            }),
            json!({
                "event_type": "step.delta",
                "index": 0,
                "delta": {"type": "text", "text": "world"},
                "metadata": {
                    "total_usage": {
                        "total_input_tokens": 3,
                        "total_output_tokens": 2,
                        "total_tokens": 5
                    }
                }
            }),
            json!({"event_type": "step.stop", "index": 0}),
            json!({
                "event_type": "interaction.completed",
                "interaction": {
                    "id": "interaction-media",
                    "status": "completed",
                    "model": "gemini-3.6-flash"
                }
            }),
        ];
        let mut events = Vec::new();
        for frame in frames {
            events.extend(decoder.decode(&frame.to_string()).unwrap());
        }

        let terminal = events
            .iter()
            .find_map(LanguageStreamEvent::terminal)
            .unwrap();
        let StreamTerminal::Completed { response } = terminal else {
            panic!("expected completed Gemini stream");
        };
        assert!(matches!(
            &response.content()[0],
            ContentPart::Text { text } if text == "hello "
        ));
        assert!(matches!(
            &response.content()[1],
            ContentPart::Media(media)
                if matches!(&media.data, siumai_core::MediaData::Url(uri) if uri == "https://example.invalid/image.png")
        ));
        assert!(matches!(
            &response.content()[2],
            ContentPart::Text { text } if text == "world"
        ));
        assert_eq!(
            response.usage().total_tokens,
            siumai_core::UsageValue::Known(5)
        );
    }

    #[test]
    fn terminal_replay_state_must_match_streamed_state() {
        let mut decoder = decoder();
        for frame in [
            json!({
                "event_type": "interaction.created",
                "interaction": {
                    "id": "interaction-replay",
                    "status": "in_progress",
                    "model": "gemini-3.6-flash"
                }
            }),
            json!({
                "event_type": "step.start",
                "index": 0,
                "step": {"type": "thought", "signature": "sig-", "summary": []}
            }),
            json!({
                "event_type": "step.delta",
                "index": 0,
                "delta": {"type": "thought_signature", "signature": "stream"}
            }),
            json!({"event_type": "step.stop", "index": 0}),
        ] {
            decoder.decode(&frame.to_string()).unwrap();
        }
        let error = decoder
            .decode(
                &json!({
                    "event_type": "interaction.completed",
                    "interaction": {
                        "id": "interaction-replay",
                        "status": "completed",
                        "model": "gemini-3.6-flash",
                        "steps": [{
                            "type": "thought",
                            "signature": "different",
                            "summary": []
                        }]
                    }
                })
                .to_string(),
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    }

    #[test]
    fn empty_text_delta_and_signature_only_thought_keep_terminal_replay() {
        let output = json!({"type":"model_output","content":[]});
        let thought = json!({"type":"thought","signature":"proof","summary":[]});
        let mut decoder = decoder();
        let frames = [
            json!({"event_type":"interaction.created","interaction":{"id":"empty"}}),
            json!({"event_type":"step.start","index":0,"step":output}),
            json!({"event_type":"step.delta","index":0,"delta":{"type":"text","text":""}}),
            json!({"event_type":"step.stop","index":0}),
            json!({"event_type":"step.start","index":1,"step":thought}),
            json!({"event_type":"step.stop","index":1}),
            json!({"event_type":"interaction.completed","interaction":{"id":"empty","status":"completed","steps":[output,thought]}}),
        ];
        let events: Vec<_> = frames
            .iter()
            .flat_map(|frame| decoder.decode(&frame.to_string()).unwrap())
            .collect();
        assert!(!events.iter().any(|e| matches!(
            e,
            LanguageStreamEvent::ReasoningStart { .. } | LanguageStreamEvent::TextStart { .. }
        )));
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            events.last()
        else {
            panic!("missing completion")
        };
        assert!(
            matches!(response.content(),[ContentPart::ProviderOpaque(item)] if item.data()==&thought)
        );
    }

    #[test]
    fn thought_without_summary_deltas_preserves_native_summary_items() {
        let thought = json!({
            "type":"thought", "signature":"signature", "summary":[
                {"type":"text","text":"first"},
                {"type":"image","uri":"https://example.test/summary.png"},
                {"type":"text","text":"second"}
            ]
        });
        let mut decoder = decoder();
        let frames = [
            json!({"event_type":"interaction.created","interaction":{"id":"thought-summary"}}),
            json!({"event_type":"step.start","index":0,"step":thought}),
            json!({"event_type":"step.delta","index":0,"delta":{"type":"thought_summary","content":{"type":"text","text":""}}}),
            json!({"event_type":"step.stop","index":0}),
            json!({"event_type":"interaction.completed","interaction":{"id":"thought-summary","status":"completed","steps":[thought]}}),
        ];
        let events: Vec<_> = frames
            .iter()
            .flat_map(|frame| decoder.decode(&frame.to_string()).unwrap())
            .collect();
        assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::ReasoningDelta { delta, .. } if delta == "first\nsecond")));
        assert!(!events.iter().any(|event| matches!(event, LanguageStreamEvent::ReasoningDelta{delta,..} if delta.is_empty())));
        assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::ProviderOpaque(item) if item.data() == &thought)));
        assert!(matches!(
            events.last().and_then(LanguageStreamEvent::terminal),
            Some(StreamTerminal::Completed { .. })
        ));
    }

    #[test]
    fn terminal_usage_adds_only_steps_after_the_last_cumulative_snapshot() {
        for expected_terminal in [None, Some(30)] {
            let mut decoder = decoder();
            decoder
                .decode(
                    r#"{"event_type":"interaction.created","interaction":{"id":"usage-steps"}}"#,
                )
                .unwrap();
            for index in 0..3 {
                decoder.decode(&json!({"event_type":"step.start","index":index,"step":{"type":"model_output","content":[]}}).to_string()).unwrap();
                if index == 1 {
                    decoder.decode(&json!({
                        "event_type":"step.delta","index":index,"delta":{"type":"text","text":"step"},
                        "metadata":{"total_usage":{"total_tokens":12}}
                    }).to_string()).unwrap();
                }
                decoder
                    .decode(
                        &json!({
                            "event_type":"step.stop","index":index,"step_usage":{"total_tokens":5}
                        })
                        .to_string(),
                    )
                    .unwrap();
            }
            let mut interaction = json!({"id":"usage-steps","status":"completed"});
            if let Some(terminal_usage) = expected_terminal {
                interaction["usage"] = json!({"total_tokens":terminal_usage});
            }
            let events = decoder
                .decode(
                    &json!({"event_type":"interaction.completed","interaction":interaction})
                        .to_string(),
                )
                .unwrap();
            let Some(StreamTerminal::Completed { response }) =
                events.last().and_then(LanguageStreamEvent::terminal)
            else {
                panic!("expected a completed interaction");
            };
            assert_eq!(
                response.usage().total_tokens_opt(),
                Some(expected_terminal.unwrap_or(17))
            );
        }
    }

    #[test]
    fn eof_without_interaction_completed_is_typed_unexpected_eof() {
        let mut decoder = decoder();
        decoder
            .decode(
                &json!({
                    "event_type": "interaction.created",
                    "interaction": {
                        "id": "interaction-1",
                        "status": "in_progress",
                        "model": "gemini-3.6-flash"
                    }
                })
                .to_string(),
            )
            .unwrap();

        let error = decoder.finish().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    }

    #[test]
    fn in_band_error_keeps_typed_classification_and_safe_diagnostics() {
        let mut decoder = decoder();
        let events = decoder
            .decode(
                &json!({
                    "event_type": "error",
                    "error": {
                        "code": "resource_exhausted",
                        "message": "tenant secret should stay private"
                    }
                })
                .to_string(),
            )
            .unwrap();

        let error = match events.as_slice() {
            [LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. })] => error,
            other => panic!("expected one failed terminal event, got {other:?}"),
        };
        assert_eq!(error.kind(), ErrorKind::RateLimited);
        assert_eq!(
            error
                .diagnostics()
                .and_then(ResponseDiagnostics::provider_code),
            Some("resource_exhausted")
        );
        assert!(!format!("{error:?}").contains("tenant secret"));
    }

    #[test]
    fn accepts_single_trailing_done_sentinel_after_terminal_and_rejects_duplicate_or_early_done() {
        let mut early = decoder();
        assert_eq!(
            early.decode("[DONE]").unwrap_err().kind(),
            ErrorKind::UnexpectedEof
        );

        let mut dec = decoder();
        dec.decode(
            &json!({
                "event_type": "interaction.created",
                "interaction": {
                    "model": "gemini-3.5-flash-lite",
                    "object": "interaction"
                }
            })
            .to_string(),
        )
        .unwrap();
        dec.decode(
            &json!({
                "event_type": "step.start",
                "index": 0,
                "step": {"type": "model_output"}
            })
            .to_string(),
        )
        .unwrap();
        dec.decode(
            &json!({
                "event_type": "step.delta",
                "index": 0,
                "delta": {"type": "text", "text": "ok"}
            })
            .to_string(),
        )
        .unwrap();
        dec.decode(&json!({"event_type": "step.stop", "index": 0}).to_string())
            .unwrap();
        let terminal = dec
            .decode(
                &json!({
                    "event_type": "interaction.completed",
                    "interaction": {
                        "model": "gemini-3.5-flash-lite",
                        "object": "interaction",
                        "status": "completed"
                    }
                })
                .to_string(),
            )
            .unwrap();
        assert_eq!(terminal.len(), 1);
        assert!(dec.decode("[DONE]").unwrap().is_empty());
        assert_eq!(
            dec.decode("[DONE]").unwrap_err().kind(),
            ErrorKind::ProtocolViolation
        );
        assert!(dec.finish().unwrap().is_empty());
        assert_eq!(
            dec.decode("[DONE]").unwrap_err().kind(),
            ErrorKind::Protocol
        );
    }

    #[test]
    fn created_without_model_accepts_resolved_terminal_model_and_preserves_first_model_on_drift() {
        let mut dec = decoder();
        let started = dec
            .decode(r#"{"event_type":"interaction.created","interaction":{"id":"i-1"}}"#)
            .unwrap();
        assert!(matches!(
            started.as_slice(),
            [LanguageStreamEvent::Started { model: Some(model), .. }]
                if model.as_str() == "gemini-3.6-flash"
        ));
        dec.decode(
            r#"{"event_type":"step.start","index":0,"step":{"type":"model_output","content":[{"type":"text","text":"hello"}]}}"#,
        )
        .unwrap();
        dec.decode(r#"{"event_type":"step.stop","index":0}"#)
            .unwrap();
        let terminal = dec
            .decode(
                r#"{"event_type":"interaction.completed","interaction":{"id":"i-1","model":"gemini-3.6-flash-001","status":"completed"}}"#,
            )
            .unwrap();
        let [LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })] =
            terminal.as_slice()
        else {
            panic!("expected completed terminal: {terminal:?}");
        };
        assert_eq!(
            response.model().map(ModelId::as_str),
            Some("gemini-3.6-flash-001")
        );
        assert_eq!(response.output_text().as_deref(), Some("hello"));

        // If an opaque item was already emitted bound to the requested model fallback,
        // keep terminal provenance aligned with the emitted opaque item without failing.
        let mut opaque_dec = decoder();
        opaque_dec
            .decode(r#"{"event_type":"interaction.created","interaction":{"id":"i-2"}}"#)
            .unwrap();
        opaque_dec
            .decode(
                r#"{"event_type":"step.start","index":0,"step":{"type":"thought","signature":"sig"}}"#,
            )
            .unwrap();
        let stopped = opaque_dec
            .decode(r#"{"event_type":"step.stop","index":0}"#)
            .unwrap();
        let emitted_opaque = stopped
            .iter()
            .find_map(|event| match event {
                LanguageStreamEvent::ProviderOpaque(item) => Some(item.clone()),
                _ => None,
            })
            .expect("emitted opaque thought");
        let terminal = opaque_dec
            .decode(
                r#"{"event_type":"interaction.completed","interaction":{"id":"i-2","model":"gemini-3.6-flash-001","status":"completed"}}"#,
            )
            .unwrap();
        let [LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })] =
            terminal.as_slice()
        else {
            panic!("expected completed terminal: {terminal:?}");
        };
        assert_eq!(response.model(), Some(emitted_opaque.provenance().model()));
        assert!(response.content().iter().any(|part| matches!(
            part,
            ContentPart::ProviderOpaque(item) if item.provenance() == emitted_opaque.provenance()
        )));

        // If two lifecycle events declare different non-empty models, preserve the first.
        let mut drift = decoder();
        drift
            .decode(
                r#"{"event_type":"interaction.created","interaction":{"id":"i-3","model":"gemini-3.5-flash"}}"#,
            )
            .unwrap();
        let terminal = drift
            .decode(
                r#"{"event_type":"interaction.completed","interaction":{"id":"i-3","model":"gemini-3.6-flash-001","status":"completed"}}"#,
            )
            .unwrap();
        let [LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })] =
            terminal.as_slice()
        else {
            panic!("expected completed terminal: {terminal:?}");
        };
        assert_eq!(
            response.model().map(ModelId::as_str),
            Some("gemini-3.5-flash")
        );
    }

    #[test]
    fn tolerates_null_outputs_and_empty_keepalive_frames_before_terminal() {
        let mut dec = decoder();
        assert!(dec.decode("").unwrap().is_empty());
        assert!(dec.decode("   \t\n").unwrap().is_empty());
        dec.decode(r#"{"event_type":"interaction.created","interaction":{"id":"i-null"}}"#)
            .unwrap();
        assert!(dec.decode(" ").unwrap().is_empty());
        dec.decode(
            r#"{"event_type":"step.start","index":0,"step":{"type":"model_output","content":[{"type":"text","text":"ok"}]}}"#,
        )
        .unwrap();
        dec.decode(r#"{"event_type":"step.stop","index":0}"#)
            .unwrap();
        let terminal = dec
            .decode(
                r#"{"event_type":"interaction.completed","interaction":{"id":"i-null","status":"completed","outputs":null}}"#,
            )
            .unwrap();
        assert!(matches!(
            terminal.as_slice(),
            [LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
                if response.output_text().as_deref() == Some("ok")
        ));
        assert_eq!(dec.decode("   ").unwrap_err().kind(), ErrorKind::Protocol);
    }
}
