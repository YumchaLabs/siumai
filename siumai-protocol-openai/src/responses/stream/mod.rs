//! Transport-neutral decoder for OpenAI Responses server events.

use std::collections::{BTreeMap, BTreeSet};

use siumai_core::{
    DecoderLifecycle, Error, ErrorKind, LanguageStreamDecoder, LanguageStreamEvent, ModelId,
    ProviderScope, ResponseDiagnostics, Usage, UsageUpdateKind,
};

use crate::usage::record_token_breakdown;

use super::response::{decode_usage, merge_usage, protocol_error};
use super::wire::{AnnotationWire, OutputItem, ResponseStatus, ResponseWire, StreamEventWire};

mod alignment;
mod budget;
mod content;
mod event;
mod items;
mod terminal;
mod tool_input;

use budget::ResponsesTurnBudget;
use content::{CitationId, ContentLaneId};
pub use event::{DecodedResponsesStreamFrame, ResponsesStreamEvent, ResponsesStreamEventKind};
use tool_input::ToolInputAssembly;

/// Describes the documented wire contractions a configured Responses codec may normalize.
///
/// This descriptor is selected by the concrete protocol/dialect owner. It is deliberately
/// independent of support claims, model catalogs, endpoint labels, and lifecycle metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResponsesWireDialect {
    allow_message_position_identity: bool,
    allow_omitted_message_annotations: bool,
    preserve_completed_replay_fields: bool,
}

impl ResponsesWireDialect {
    /// The official OpenAI Responses wire shape.
    pub const fn openai() -> Self {
        Self {
            allow_message_position_identity: false,
            allow_omitted_message_annotations: false,
            preserve_completed_replay_fields: true,
        }
    }

    /// A maintained OpenAI-compatible dialect with the documented abbreviated message shape.
    pub const fn compatible() -> Self {
        Self {
            allow_message_position_identity: true,
            allow_omitted_message_annotations: true,
            preserve_completed_replay_fields: false,
        }
    }

    /// Allow a missing optional message identity to be recovered from one unique output position.
    pub const fn with_message_position_identity(mut self, enabled: bool) -> Self {
        self.allow_message_position_identity = enabled;
        self
    }

    /// Allow omitted output-text annotations to be recovered from the completed stream item.
    pub const fn with_omitted_message_annotations(mut self, enabled: bool) -> Self {
        self.allow_omitted_message_annotations = enabled;
        self
    }

    pub const fn allows_message_position_identity(self) -> bool {
        self.allow_message_position_identity
    }

    pub const fn allows_omitted_message_annotations(self) -> bool {
        self.allow_omitted_message_annotations
    }
}

impl Default for ResponsesWireDialect {
    fn default() -> Self {
        Self::openai()
    }
}

/// Bounded public summary of native replay conflicts observed during reconciliation.
///
/// The summary intentionally contains counts and field classes only. Raw provider values,
/// encrypted reasoning material, fingerprints, and event payloads remain native or sensitive.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct ResponsesReplayStatus {
    settled: bool,
    terminal_resource_available: bool,
    item_identity_conflicts: usize,
    reasoning_state_conflicts: usize,
    provider_item_conflicts: usize,
}

impl ResponsesReplayStatus {
    /// Return whether the turn has not reached a terminal provider outcome yet.
    pub const fn is_pending(self) -> bool {
        !self.settled
    }

    /// Return whether a settled terminal resource remains safe for native replay.
    pub const fn is_available(self) -> bool {
        self.settled
            && self.terminal_resource_available
            && self.item_identity_conflicts == 0
            && self.reasoning_state_conflicts == 0
            && self.provider_item_conflicts == 0
    }

    pub const fn total_conflicts(self) -> usize {
        self.item_identity_conflicts + self.reasoning_state_conflicts + self.provider_item_conflicts
    }

    pub const fn item_identity_conflicts(self) -> usize {
        self.item_identity_conflicts
    }

    pub const fn reasoning_state_conflicts(self) -> usize {
        self.reasoning_state_conflicts
    }

    pub const fn provider_item_conflicts(self) -> usize {
        self.provider_item_conflicts
    }

    fn record_item_identity_conflict(&mut self) {
        self.item_identity_conflicts = self.item_identity_conflicts.saturating_add(1);
    }

    fn record_reasoning_state_conflict(&mut self) {
        self.reasoning_state_conflicts = self.reasoning_state_conflicts.saturating_add(1);
    }

    fn record_provider_item_conflict(&mut self) {
        self.provider_item_conflicts = self.provider_item_conflicts.saturating_add(1);
    }

    fn settle_with_terminal_resource(&mut self) {
        self.settled = true;
        self.terminal_resource_available = true;
    }

    fn settle_without_terminal_resource(&mut self) {
        self.settled = true;
        self.terminal_resource_available = false;
    }
}

impl std::fmt::Debug for ResponsesReplayStatus {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResponsesReplayStatus")
            .field("pending", &self.is_pending())
            .field("available", &self.is_available())
            .field("item_identity_conflicts", &self.item_identity_conflicts)
            .field("reasoning_state_conflicts", &self.reasoning_state_conflicts)
            .field("provider_item_conflicts", &self.provider_item_conflicts)
            .finish()
    }
}

/// Stateful, native Responses stream decoder.
///
/// SSE framing is transport-owned. This type consumes one `data` value at a
/// time, preserves native items, and emits exactly one canonical terminal.
pub struct ResponsesStreamDecoder {
    scope: ProviderScope,
    requested_model: ModelId,
    lifecycle: DecoderLifecycle,
    started: bool,
    response_id: Option<String>,
    response_model: Option<ModelId>,
    last_sequence: Option<u64>,
    items: BTreeMap<u64, OutputItem>,
    item_indices: BTreeMap<String, u64>,
    video_call_indices: BTreeMap<(bool, String), u64>,
    completed_items: BTreeSet<u64>,
    text_started: BTreeSet<ContentLaneId>,
    text_ended: BTreeSet<ContentLaneId>,
    text_values: BTreeMap<ContentLaneId, String>,
    reasoning_started: BTreeSet<ContentLaneId>,
    reasoning_ended: BTreeSet<ContentLaneId>,
    reasoning_values: BTreeMap<ContentLaneId, String>,
    tool_inputs: BTreeMap<String, ToolInputAssembly>,
    started_tool_search_calls: BTreeSet<String>,
    refusals: BTreeMap<ContentLaneId, String>,
    refusal_ended: BTreeSet<ContentLaneId>,
    emitted_refusals: BTreeSet<ContentLaneId>,
    citations: BTreeMap<CitationId, AnnotationWire>,
    turn_budget: ResponsesTurnBudget,
    wire_dialect: ResponsesWireDialect,
    terminal_response: Option<ResponseWire>,
    observed_usage: Usage,
    response_diagnostics: ResponseDiagnostics,
    replay_status: ResponsesReplayStatus,
}

impl std::fmt::Debug for ResponsesStreamDecoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResponsesStreamDecoder")
            .field("scope", &self.scope)
            .field("requested_model", &self.requested_model)
            .field("started", &self.started)
            .field("terminal", &self.lifecycle.terminal_seen())
            .field("finished", &self.lifecycle.finish_seen())
            .field("item_count", &self.items.len())
            .field("turn_event_bytes", &self.turn_budget.event_bytes)
            .field("wire_dialect", &self.wire_dialect)
            .field("replay_status", &self.replay_status)
            .finish()
    }
}

impl ResponsesStreamDecoder {
    pub fn new(scope: ProviderScope, requested_model: ModelId) -> Self {
        Self {
            scope,
            requested_model,
            lifecycle: DecoderLifecycle::default(),
            started: false,
            response_id: None,
            response_model: None,
            last_sequence: None,
            items: BTreeMap::new(),
            item_indices: BTreeMap::new(),
            video_call_indices: BTreeMap::new(),
            completed_items: BTreeSet::new(),
            text_started: BTreeSet::new(),
            text_ended: BTreeSet::new(),
            text_values: BTreeMap::new(),
            reasoning_started: BTreeSet::new(),
            reasoning_ended: BTreeSet::new(),
            reasoning_values: BTreeMap::new(),
            tool_inputs: BTreeMap::new(),
            started_tool_search_calls: BTreeSet::new(),
            refusals: BTreeMap::new(),
            refusal_ended: BTreeSet::new(),
            emitted_refusals: BTreeSet::new(),
            citations: BTreeMap::new(),
            turn_budget: ResponsesTurnBudget::default(),
            wire_dialect: ResponsesWireDialect::default(),
            terminal_response: None,
            observed_usage: Usage::default(),
            response_diagnostics: ResponseDiagnostics::default(),
            replay_status: ResponsesReplayStatus::default(),
        }
    }

    /// Select the provider-owned wire normalization descriptor.
    pub fn with_wire_dialect(mut self, dialect: ResponsesWireDialect) -> Self {
        self.wire_dialect = dialect;
        self
    }

    pub fn with_response_diagnostics(mut self, diagnostics: ResponseDiagnostics) -> Self {
        self.response_diagnostics = diagnostics;
        self
    }

    pub fn decode(&mut self, data: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        <Self as LanguageStreamDecoder>::decode(self, data)
    }

    /// Decode one SSE data value once and retain both its native and portable views.
    pub fn decode_native(&mut self, data: &str) -> Result<DecodedResponsesStreamFrame, Error> {
        self.lifecycle
            .ensure_decode_allowed()
            .map_err(Error::from)?;
        if data.trim() == "[DONE]" {
            return Err(Error::unexpected_eof());
        }
        self.turn_budget.observe_event(data.len())?;
        let wire = serde_json::from_str::<StreamEventWire>(data).map_err(|source| {
            Error::new(
                ErrorKind::Protocol,
                "provider returned malformed OpenAI Responses event JSON",
            )
            .with_source(source)
        })?;
        let mut event = ResponsesStreamEvent::decode(wire)?;
        if !event.kind().is_terminal() {
            self.observe_sequence(event.sequence_number())?;
        }
        let portable_events = self.decode_event(&mut event)?;
        self.lifecycle
            .record(&portable_events)
            .map_err(Error::from)?;
        Ok(DecodedResponsesStreamFrame {
            native: event,
            portable_events,
            replay_status: self.replay_status,
        })
    }

    pub fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        <Self as LanguageStreamDecoder>::finish(self)
    }

    pub fn terminal_seen(&self) -> bool {
        self.lifecycle.terminal_seen()
    }

    /// Return the reconstructed canonical terminal response resource.
    pub fn terminal_response(&self) -> Option<&ResponseWire> {
        self.terminal_response.as_ref()
    }

    /// Return the bounded native replay status observed for this turn.
    pub fn replay_status(&self) -> ResponsesReplayStatus {
        self.replay_status
    }

    fn decode_event(
        &mut self,
        event: &mut ResponsesStreamEvent,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        match event.kind_str() {
            "response.created" | "response.queued" | "response.in_progress" => {
                self.observe_progress_response(event)
            }
            "response.output_item.added" => self.output_item_added(event),
            "response.output_item.done" => self.output_item_done(event),
            "response.output_text.delta" => self.text_delta(event.wire()),
            "response.output_text.done" => self.text_done(event.wire()),
            "response.refusal.delta" => self.refusal_delta(event.wire()),
            "response.refusal.done" => self.refusal_done(event.wire()),
            "response.output_text.annotation.added" => self.annotation_added(event),
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                self.reasoning_delta(event.wire())
            }
            "response.reasoning_summary_text.done" | "response.reasoning_text.done" => {
                self.reasoning_done(event.wire())
            }
            "response.function_call_arguments.delta" => self.tool_input_delta(event.wire(), false),
            "response.function_call_arguments.done" => self.tool_input_done(event.wire(), false),
            "response.custom_tool_call_input.delta" => self.tool_input_delta(event.wire(), true),
            "response.custom_tool_call_input.done" => self.tool_input_done(event.wire(), true),
            "response.completed"
            | "response.incomplete"
            | "response.cancelled"
            | "response.failed" => self.terminal_event(event),
            "error" => self.error_event(event),
            _ => self.opaque_stream_event(event.wire()),
        }
    }

    fn observe_sequence(&mut self, sequence: Option<u64>) -> Result<(), Error> {
        let Some(sequence) = sequence else {
            return Ok(());
        };
        if self
            .last_sequence
            .is_some_and(|previous| sequence <= previous)
        {
            return Err(protocol_error(
                "OpenAI Responses stream sequence numbers were not strictly increasing",
            ));
        }
        self.last_sequence = Some(sequence);
        Ok(())
    }

    fn observe_progress_response(
        &mut self,
        event: &ResponsesStreamEvent,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let response = event.response_resource().ok_or_else(|| {
            protocol_error("OpenAI Responses lifecycle event omitted its response")
        })?;
        if matches!(
            &response.status,
            ResponseStatus::Completed
                | ResponseStatus::Incomplete
                | ResponseStatus::Cancelled
                | ResponseStatus::Failed
        ) {
            return Err(protocol_error(
                "OpenAI Responses progress event carried a terminal response status",
            ));
        }
        let events = self.observe_identity(response)?;
        if let Some(usage) = &response.usage {
            self.observe_usage(&decode_usage(usage));
        }
        Ok(events)
    }

    fn observe_usage(&mut self, usage: &Usage) {
        merge_usage(&mut self.observed_usage, usage, UsageUpdateKind::Snapshot);
        record_token_breakdown(&mut self.observed_usage);
    }

    fn observe_identity(
        &mut self,
        response: &ResponseWire,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        if response.id.trim().is_empty() {
            return Err(protocol_error(
                "OpenAI Responses lifecycle event omitted response identity",
            ));
        }
        if self
            .response_id
            .as_deref()
            .is_some_and(|existing| existing != response.id)
        {
            return Err(protocol_error(
                "OpenAI Responses stream changed its response ID",
            ));
        }
        self.response_id.get_or_insert_with(|| response.id.clone());
        let trimmed_model = response.model.trim();
        if self.response_model.is_none() && !trimmed_model.is_empty() {
            let model = ModelId::new(trimmed_model).map_err(|source| {
                Error::new(
                    ErrorKind::Protocol,
                    "OpenAI Responses stream contained an invalid model ID",
                )
                .with_source(source)
            })?;
            self.response_model = Some(model);
        }
        if self.started {
            return Ok(Vec::new());
        }
        self.started = true;
        Ok(vec![LanguageStreamEvent::Started {
            id: self.response_id.clone(),
            model: self.response_model.clone(),
        }])
    }

    fn opaque_stream_event(
        &mut self,
        _event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        // Native stream consumers already receive the exact bounded event. Portable streams do not
        // publish replay fragments before the turn's replay eligibility is known.
        Ok(Vec::new())
    }
}

impl LanguageStreamDecoder for ResponsesStreamDecoder {
    type ProtocolFrame = str;

    fn set_response_diagnostics(&mut self, diagnostics: ResponseDiagnostics) {
        self.response_diagnostics = diagnostics;
    }

    fn decode(&mut self, frame: &Self::ProtocolFrame) -> Result<Vec<LanguageStreamEvent>, Error> {
        self.lifecycle
            .ensure_decode_allowed()
            .map_err(Error::from)?;
        if frame.trim().is_empty() {
            return Ok(Vec::new());
        }
        Ok(self.decode_native(frame)?.into_portable_events())
    }

    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        if self.lifecycle.begin_finish().map_err(Error::from)? {
            Ok(Vec::new())
        } else {
            Err(Error::unexpected_eof())
        }
    }

    fn terminal_seen(&self) -> bool {
        self.lifecycle.terminal_seen()
    }
}
