//! Model call establishment and pull-driven consumption of established streams.

use std::time::Instant;

use futures::StreamExt;
use sha2::{Digest, Sha256};
use siumai_core::{
    CallOptions, ContentPart, Error, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageModel, LanguageRequest, LanguageResponse, LanguageStream, LanguageStreamEvent,
    LanguageTermination, Message, ModelDescriptor, PartialLanguageOutput,
    PartialLanguageOutputPart, RouteId, StreamTerminal, Usage, UsageUpdate,
};

use crate::provider_deferred::ProviderDeferredStep;
use crate::tool::ToolSet;
use crate::usage::CallUsageReconciler;
use crate::{
    ArrayElementExtractor, BudgetError, BudgetKind, ModelTransitionRecord, OutputMode,
    PreparedWireSchema, RunEvent, RunStopReason, RunTimeoutKind, RunTimeouts,
};

use super::{
    Halt, ModelStep, RepairDefaults, RunEngine, RunMode, WaitResult, checked_deadline,
    classify_deadline, local_history_ids, wait_for,
};

pub(super) enum ModelCall {
    Response(Box<LanguageResponse>),
    Stream {
        stream: LanguageStream,
        deadline: Instant,
    },
}

impl ModelCall {
    pub(super) fn execution_identity(
        &self,
        candidate: &dyn LanguageModel,
    ) -> (ModelDescriptor, Option<RouteId>) {
        let descriptor = match self {
            Self::Response(response) => response.executed_descriptor(),
            Self::Stream { stream, .. } => stream.executed_descriptor(),
        };
        (
            descriptor.unwrap_or_else(|| candidate.descriptor()).clone(),
            self.actual_route().cloned(),
        )
    }

    pub(super) fn actual_route(&self) -> Option<&RouteId> {
        match self {
            Self::Response(response) => response.executed_route(),
            Self::Stream { stream, .. } => stream.executed_route(),
        }
    }

    pub(super) async fn probe_stream(self, timing: StreamTiming) -> Result<Self, Halt> {
        let Self::Stream { stream, deadline } = self else {
            return Ok(self);
        };
        let stream = stream
            .probe_pre_output(|first| {
                let cancellation = &timing.cancellation;
                let (deadline, kind) =
                    chunk_deadline(timing.timeouts, timing.deadline, deadline, first);
                async move {
                    tokio::select! {
                        biased;
                        _ = cancellation.cancelled() => Halt::cancelled(),
                        _ = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => Halt::timeout(kind, None),
                    }
                }
            })
            .await?;
        Ok(Self::Stream { stream, deadline })
    }
}

pub(super) struct StreamTiming {
    cancellation: siumai_core::Cancellation,
    deadline: Instant,
    timeouts: RunTimeouts,
}

pub(super) struct InFlightStep {
    pub(super) call: ModelCall,
    pub(super) pending_transition: Option<ModelTransitionRecord>,
    pub(super) wire: Option<PreparedWireSchema>,
    pub(super) transcript: Vec<Message>,
    pub(super) tools: ToolSet,
    pub(super) index: u32,
    pub(super) suppressed: bool,
    pub(super) is_repair: bool,
    pub(super) replaced_messages: bool,
    pub(super) repair_defaults: Option<RepairDefaults>,
    pub(super) step_span: tracing::Span,
}

pub(super) async fn invoke(
    mode: RunMode,
    model: &dyn LanguageModel,
    request: LanguageRequest,
    options: CallOptions,
    total_deadline: Instant,
    step_deadline: Instant,
) -> Result<ModelCall, Halt> {
    let cancellation = options.cancellation().clone();
    let (deadline, kind) = classify_deadline(
        total_deadline,
        Some(step_deadline),
        RunTimeoutKind::ModelStep,
    );
    let call = async {
        let descriptor = model.descriptor().clone();
        let route = model.route_id().cloned();
        match mode {
            RunMode::Generate => {
                let response = model.generate(request, options).await?;
                response.validate().map_err(|error| {
                    Error::protocol_violation("model returned an invalid response")
                        .with_source(error)
                })?;
                Ok::<_, Error>(ModelCall::Response(Box::new(
                    response.ensure_execution_identity(descriptor, route),
                )))
            }
            RunMode::Stream => {
                let stream = model
                    .stream(request, options)
                    .await?
                    .ensure_execution_identity(descriptor, route);
                Ok(ModelCall::Stream { stream, deadline })
            }
        }
    };
    match wait_for(call, &cancellation, deadline, kind).await {
        WaitResult::Ready(result) => result.map_err(Halt::from),
        WaitResult::TimedOut(kind) => Err(Halt::timeout(kind, None)),
        WaitResult::Cancelled => Err(Halt::cancelled()),
    }
}

impl<T> RunEngine<T> {
    pub(super) fn stream_timing(&self) -> StreamTiming {
        StreamTiming {
            cancellation: self.cancellation.clone(),
            deadline: self.deadline,
            timeouts: self.config.budget.timeouts(),
        }
    }

    pub(super) async fn finish_model_step(
        &mut self,
        flight: InFlightStep,
    ) -> Result<(ModelStep, ToolSet, bool), Halt> {
        let (descriptor, route) = flight.call.execution_identity(self.model.as_ref());
        let maximum = self.config.budget.max_structured_output_bytes();
        let array_extractor = flight
            .wire
            .as_ref()
            .filter(|_| {
                self.output.mode() == OutputMode::Array
                    && self.output.repair_policy() == crate::RepairPolicy::Disabled
            })
            .map(|wire| {
                ArrayElementExtractor::with_limit(wire.unwrap_key(), maximum)
                    .with_eager_containers(true)
            });
        let mut observed = ObservedStream {
            usage: CallUsageReconciler::default(),
            text: String::new(),
            emitted_text_hash: Sha256::new(),
            emitted_text_bytes: 0,
            emitted_retractable_non_text: false,
            last_preview_bytes: 0,
            last_preview_at: None,
            array_extractor,
            array_element_index: 0,
            deferred: self
                .report
                .provider_deferred
                .begin_step(flight.index, &descriptor),
        };
        let scope = StreamScope {
            step: flight.index,
            wire: flight.wire.as_ref(),
            maximum,
        };
        let response = match flight.call {
            ModelCall::Response(response) => Ok(*response),
            ModelCall::Stream { stream, deadline } => {
                self.read_stream(stream, deadline, scope, &mut observed)
                    .await
            }
        }
        .map(|response| response.ensure_execution_identity(descriptor, route));

        let usage = observed.usage.settle(match &response {
            Ok(response) => Some(response.usage()),
            Err(Halt::Failed(error)) => error.partial().map(PartialLanguageOutput::usage),
            Err(Halt::Stop(reason)) => match reason.as_ref() {
                RunStopReason::TimedOut { partial, .. } => {
                    partial.as_deref().map(PartialLanguageOutput::usage)
                }
                _ => None,
            },
        });
        let usage_limit = self.record_usage(&usage);
        self.events
            .emit(RunEvent::Usage {
                step: flight.index,
                usage: usage.clone(),
            })
            .await;
        let response = match response {
            Ok(response) => response,
            Err(failure) => {
                flight.step_span.record(
                    "status",
                    match &failure {
                        Halt::Stop(_) => "stopped",
                        Halt::Failed(_) => "failed",
                    },
                );
                usage_limit?;
                return Err(failure);
            }
        };
        self.ensure_allowed_route(response.executed_route())
            .map_err(Halt::from)?;
        self.set_execution_identity(&response);
        let projected_transcript = if flight.is_repair {
            (!flight.replaced_messages).then_some(flight.transcript)
        } else {
            self.local_call_ids
                .extend(local_history_ids(&flight.transcript));
            self.report.messages = flight.transcript;
            self.report.history_source = response.executed_descriptor().cloned();
            None
        };
        for part in response.content() {
            if let ContentPart::ToolResult(result) = part {
                observed.deferred.resolve_provider_result(&result.call_id);
            }
        }
        let (ledger, _, _, provider_pending) = observed
            .deferred
            .finish_completed(&self.report.provider_deferred)
            .map_err(|error| {
                Error::protocol_violation("invalid provider-deferred tool state").with_source(error)
            })?
            .into_parts();
        self.report.provider_deferred = ledger;
        let step = ModelStep {
            index: flight.index,
            response,
            usage,
            wire: flight.wire,
            is_repair: flight.is_repair,
            replaced_messages: flight.replaced_messages,
            projected_transcript,
            provider_pending,
            repair_defaults: flight.repair_defaults,
            step_span: flight.step_span,
        };
        let limits = usage_limit.and_then(|()| {
            if step.wire.is_some() {
                let bytes = step
                    .response
                    .text_parts()
                    .fold(0usize, |total, part| total.saturating_add(part.len()));
                check_output_bytes(bytes, maximum)?;
            }
            Ok(())
        });
        if let Err(halt) = limits {
            self.record_step(step, Vec::new()).await;
            return Err(halt);
        }
        Ok((step, flight.tools, flight.suppressed))
    }

    async fn read_stream(
        &self,
        mut stream: LanguageStream,
        step_deadline: Instant,
        scope: StreamScope<'_>,
        observed: &mut ObservedStream,
    ) -> Result<LanguageResponse, Halt> {
        let mut first = true;
        let timeouts = self.config.budget.timeouts();
        let restricts_partial_text = stream.restricts_partial_text();
        loop {
            let (deadline, kind) = chunk_deadline(timeouts, self.deadline, step_deadline, first);
            let event = match wait_for(stream.next(), &self.cancellation, deadline, kind).await {
                WaitResult::Ready(Some(event)) => event,
                WaitResult::Ready(None) => {
                    return Err(Error::unexpected_eof()
                        .with_optional_partial(observed.partial(restricts_partial_text, None))
                        .into());
                }
                WaitResult::TimedOut(kind) => {
                    return Err(Halt::timeout(
                        kind,
                        observed.interrupted_partial(&mut stream),
                    ));
                }
                WaitResult::Cancelled => {
                    return Err(Error::cancelled("run was cancelled during model streaming")
                        .with_optional_partial(observed.interrupted_partial(&mut stream))
                        .into());
                }
            };
            first = false;
            match event {
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    self.ensure_allowed_route(response.executed_route())
                        .map_err(Halt::from)?;
                    if scope.wire.is_none() {
                        let final_text = response.output_text();
                        let reset_reason = match response.termination() {
                            LanguageTermination::Completed(LanguageCompletionReason::Refusal) => {
                                Some(crate::StepResetReason::AuthoritativeRefusal)
                            }
                            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(
                                reason,
                            )) if reason == "schema_enforcement_failed" => {
                                Some(crate::StepResetReason::SchemaEnforcementFailed)
                            }
                            _ => None,
                        };
                        if let Some(reason) = reset_reason
                            && final_text.is_none()
                            && !response
                                .content()
                                .iter()
                                .any(|part| matches!(part, ContentPart::Text { .. }))
                            && !super::has_local_calls(&response)
                        {
                            if observed.emitted_text_bytes > 0
                                || observed.emitted_retractable_non_text
                            {
                                self.events
                                    .emit(RunEvent::StepReset {
                                        step: scope.step,
                                        reason,
                                    })
                                    .await;
                                observed.emitted_text_bytes = 0;
                                observed.text.clear();
                            }
                            return Ok(*response);
                        }
                        let final_text = final_text.unwrap_or_default();
                        if observed.emitted_text_bytes == 0 {
                            let suffix = immediate_text_suffix(response.content(), 0);
                            if !suffix.is_empty() {
                                self.events
                                    .emit(RunEvent::TextDelta {
                                        step: scope.step,
                                        delta: suffix,
                                    })
                                    .await;
                            }
                        } else {
                            if observed.emitted_text_bytes > final_text.len()
                                || !final_text.is_char_boundary(observed.emitted_text_bytes)
                            {
                                observed
                                    .usage
                                    .observe(&UsageUpdate::snapshot(response.usage().clone()));
                                return Err(Error::protocol_violation(
                                    "model stream text diverged from terminal response",
                                )
                                .with_optional_partial(
                                    observed.partial(restricts_partial_text, None),
                                )
                                .into());
                            }
                            let prefix_hash = Sha256::digest(
                                &final_text.as_bytes()[..observed.emitted_text_bytes],
                            );
                            let emitted_hash = observed.emitted_text_hash.clone().finalize();
                            if prefix_hash != emitted_hash {
                                observed
                                    .usage
                                    .observe(&UsageUpdate::snapshot(response.usage().clone()));
                                return Err(Error::protocol_violation(
                                    "model stream text diverged from terminal response",
                                )
                                .with_optional_partial(
                                    observed.partial(restricts_partial_text, None),
                                )
                                .into());
                            }
                            if observed.emitted_text_bytes < final_text.len() {
                                let suffix = immediate_text_suffix(
                                    response.content(),
                                    observed.emitted_text_bytes,
                                );
                                if !suffix.is_empty() {
                                    self.events
                                        .emit(RunEvent::TextDelta {
                                            step: scope.step,
                                            delta: suffix,
                                        })
                                        .await;
                                }
                            }
                        }
                    }
                    return Ok(*response);
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }) => {
                    let approved = observed.observe_terminal_partial(partial, error.partial());
                    let partial = observed.partial(restricts_partial_text, approved);
                    return Err(error.with_optional_partial(partial).into());
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { partial, .. }) => {
                    let partial = observed.observe_terminal_partial(partial, None);
                    return Err(Error::cancelled("model stream was cancelled")
                        .with_optional_partial(observed.partial(restricts_partial_text, partial))
                        .into());
                }
                LanguageStreamEvent::Terminal(_) => {
                    return Err(
                        Error::protocol_violation("unsupported model stream terminal").into(),
                    );
                }
                LanguageStreamEvent::TextDelta { delta, .. } => {
                    self.observe_text(observed, &scope, delta).await?
                }
                event => {
                    match &event {
                        LanguageStreamEvent::Usage(update) => observed.usage.observe(update),
                        LanguageStreamEvent::ProviderDeferred { id, state } => {
                            observed.deferred.observe(id, state)
                        }
                        LanguageStreamEvent::ToolResult(result) => {
                            observed.emitted_retractable_non_text = true;
                            observed.deferred.resolve_provider_result(&result.call_id)
                        }
                        LanguageStreamEvent::ReasoningStart { .. }
                        | LanguageStreamEvent::ReasoningDelta { .. }
                        | LanguageStreamEvent::ReasoningEnd { .. }
                        | LanguageStreamEvent::Citation(_)
                        | LanguageStreamEvent::ToolInputStart { .. }
                        | LanguageStreamEvent::ToolInputDelta { .. }
                        | LanguageStreamEvent::ToolCall(_) => {
                            observed.emitted_retractable_non_text = true
                        }
                        _ => {}
                    }
                    self.events
                        .emit(RunEvent::Model {
                            step: scope.step,
                            event,
                        })
                        .await;
                }
            }
        }
    }

    async fn observe_text(
        &self,
        observed: &mut ObservedStream,
        scope: &StreamScope<'_>,
        delta: String,
    ) -> Result<(), Halt> {
        if let Some(wire) = scope.wire {
            check_output_bytes(
                observed.text.len().saturating_add(delta.len()),
                scope.maximum,
            )?;
            observed.text.push_str(&delta);
            if let Some(extractor) = &mut observed.array_extractor {
                for mut value in extractor.push_delta(&delta) {
                    let index = observed.array_element_index;
                    observed.array_element_index = index.saturating_add(1);
                    wire.restore_array_element(index, &mut value);
                    self.events
                        .emit(RunEvent::ArrayElement {
                            step: scope.step,
                            index,
                            value,
                        })
                        .await;
                }
            }
            if !self.output.preview_due(
                observed.text.len() - observed.last_preview_bytes,
                observed.last_preview_at,
            ) {
                return Ok(());
            }
            // Even an unsuccessful prefix repair consumes a scan.
            observed.last_preview_bytes = observed.text.len();
            observed.last_preview_at = Some(Instant::now());
            if let Some(value) =
                crate::repair_partial_json_with_limit(&observed.text, scope.maximum)
                && let Some(value) = wire.unwrap_partial(value)
            {
                self.events
                    .emit(RunEvent::ProvisionalOutput {
                        attempt: scope.step,
                        value,
                    })
                    .await;
            }
        } else {
            observed.emitted_text_hash.update(delta.as_bytes());
            observed.emitted_text_bytes = observed.emitted_text_bytes.saturating_add(delta.len());
            let remaining = MAX_PARTIAL_TEXT_BYTES.saturating_sub(observed.text.len());
            observed
                .text
                .push_str(&delta[..delta.floor_char_boundary(remaining.min(delta.len()))]);
            self.events
                .emit(RunEvent::TextDelta {
                    step: scope.step,
                    delta,
                })
                .await;
        }
        Ok(())
    }
}

const MAX_PARTIAL_TEXT_BYTES: usize =
    siumai_core::language::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT / 8;

fn chunk_deadline(
    timeouts: RunTimeouts,
    total_deadline: Instant,
    step_deadline: Instant,
    first: bool,
) -> (Instant, RunTimeoutKind) {
    let (timeout, chunk_kind) = if first {
        (timeouts.first_chunk(), RunTimeoutKind::FirstChunk)
    } else {
        (timeouts.inter_chunk(), RunTimeoutKind::InterChunk)
    };
    let (deadline, kind) = classify_deadline(
        total_deadline,
        Some(step_deadline),
        RunTimeoutKind::ModelStep,
    );
    checked_deadline(Instant::now(), timeout)
        .filter(|chunk| *chunk < deadline)
        .map_or((deadline, kind), |chunk| (chunk, chunk_kind))
}

/// Collect the text suffix that can be emitted immediately on stream completion
/// without jumping ahead of terminal-only non-text display parts (reasoning,
/// refusal, citation, media) that `StepFinished` projects in response order.
fn immediate_text_suffix(content: &[ContentPart], mut emitted_bytes: usize) -> String {
    let mut suffix = String::new();
    for part in content {
        match part {
            ContentPart::Text { text } => {
                if emitted_bytes >= text.len() {
                    emitted_bytes -= text.len();
                } else {
                    suffix.push_str(&text[emitted_bytes..]);
                    emitted_bytes = 0;
                }
            }
            ContentPart::Reasoning { .. }
            | ContentPart::Refusal { .. }
            | ContentPart::Citation(_)
            | ContentPart::Media(_)
                if emitted_bytes == 0 =>
            {
                break;
            }
            _ => {}
        }
    }
    suffix
}

struct ObservedStream {
    usage: CallUsageReconciler,
    text: String,
    emitted_text_hash: Sha256,
    emitted_text_bytes: usize,
    emitted_retractable_non_text: bool,
    last_preview_bytes: usize,
    last_preview_at: Option<Instant>,
    array_extractor: Option<ArrayElementExtractor>,
    array_element_index: usize,
    deferred: ProviderDeferredStep,
}

impl ObservedStream {
    fn interrupted_partial(
        &mut self,
        stream: &mut LanguageStream,
    ) -> Option<PartialLanguageOutput> {
        let mut partial = None;
        while let Some(event) = stream.take_buffered_event() {
            match event {
                LanguageStreamEvent::Usage(update) => self.usage.observe(&update),
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    self.usage.observe_snapshot(response.usage());
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                    error,
                    partial: terminal,
                }) => {
                    partial = self.observe_terminal_partial(terminal, error.partial());
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                    partial: terminal,
                    ..
                }) => {
                    partial = self.observe_terminal_partial(terminal, None);
                }
                _ => {}
            }
        }
        self.partial(stream.restricts_partial_text(), partial)
    }

    fn observe_terminal_partial(
        &mut self,
        terminal: Option<PartialLanguageOutput>,
        error: Option<&PartialLanguageOutput>,
    ) -> Option<PartialLanguageOutput> {
        for snapshot in error.into_iter().chain(terminal.as_ref()) {
            self.usage.observe_snapshot(snapshot.usage());
        }
        terminal.or_else(|| error.cloned())
    }

    fn partial(
        &self,
        restricts_partial_text: bool,
        terminal: Option<PartialLanguageOutput>,
    ) -> Option<PartialLanguageOutput> {
        let content = if let Some(terminal) = terminal {
            terminal.into_parts().0
        } else if !restricts_partial_text && !self.text.is_empty() {
            let end = self
                .text
                .floor_char_boundary(self.text.len().min(MAX_PARTIAL_TEXT_BYTES));
            vec![PartialLanguageOutputPart::Text {
                text: self.text[..end].to_owned(),
            }]
        } else {
            Vec::new()
        };
        let mut usage = self.usage.current().cloned().unwrap_or_default();
        usage.provider.clear();
        if content.is_empty() && usage == Usage::default() {
            return None;
        }
        PartialLanguageOutput::new(content, usage.clone())
            .or_else(|_| PartialLanguageOutput::new(Vec::new(), usage))
            .ok()
    }
}

struct StreamScope<'a> {
    step: u32,
    wire: Option<&'a PreparedWireSchema>,
    maximum: usize,
}

fn check_output_bytes(actual: usize, maximum: usize) -> Result<(), Halt> {
    if actual > maximum {
        Err(BudgetError::Exceeded {
            kind: BudgetKind::StructuredOutputBytes,
            actual: actual as u64,
            maximum: maximum as u64,
        }
        .into())
    } else {
        Ok(())
    }
}
