//! Observability, reports, and streaming consumers for the run engine.

mod progress;
pub use progress::ResumedStepProgress;

use std::collections::VecDeque;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use futures::future::BoxFuture;
use futures::{Stream, StreamExt};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    AssistantHistoryOmission, Cancellation, Citation, Error, ErrorKind, LanguageResponse,
    LanguageStreamEvent, LanguageTermination, Message, ModelDescriptor, PartialLanguageOutput,
    PublicDiagnosticText, RouteId, ToolCall, ToolOutcome, ToolResult, Usage, Warning,
};
use tokio::sync::mpsc;

use crate::provider_deferred::ProviderDeferredLedger;
use crate::smooth_stream::{TextBuffer, wait_for_chunk};
use crate::tool::{ApprovalRequest, ToolExecutionError};
use crate::{
    ApprovalSuspension, BudgetError, BudgetLedger, OutputMode, ProjectionLoss, ProjectionPolicy,
    ProjectionScope, ProviderDeferredObservation, SmoothStreamOptions, StepUsageSummary,
    StructuredOutputFailureKind,
};

/// Settlement of a proposed model step or one candidate in a fallback plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ModelTransitionOutcome {
    Applied,
    Rejected,
    Failed(ErrorKind),
}

/// Projection and execution evidence for a model transition or fallback candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelTransitionRecord {
    pub step: u32,
    pub attempt: usize,
    pub source: Option<ModelDescriptor>,
    pub target: ModelDescriptor,
    pub route: Option<RouteId>,
    pub policy: ProjectionPolicy,
    pub scope: ProjectionScope,
    pub outcome: ModelTransitionOutcome,
    pub losses: Vec<ProjectionLoss>,
}

impl ModelTransitionRecord {
    pub fn is_applied(&self) -> bool {
        self.outcome == ModelTransitionOutcome::Applied
    }

    pub fn is_lossy(&self) -> bool {
        !self.losses.is_empty()
    }
}

/// One completed model step, including its local tool results in model order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    index: u32,
    response: LanguageResponse,
    tool_results: Vec<ToolResult>,
    usage: Usage,
    is_repair: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executed_descriptor: Option<ModelDescriptor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executed_route: Option<RouteId>,
}

impl StepRecord {
    pub(crate) fn new(
        index: u32,
        response: LanguageResponse,
        tool_results: Vec<ToolResult>,
        usage: Usage,
        is_repair: bool,
    ) -> Self {
        let executed_descriptor = response.executed_descriptor().cloned();
        let executed_route = response.executed_route().cloned();
        Self {
            index,
            response,
            tool_results,
            usage,
            is_repair,
            executed_descriptor,
            executed_route,
        }
    }

    pub fn index(&self) -> u32 {
        self.index
    }
    pub fn response(&self) -> &LanguageResponse {
        &self.response
    }
    pub fn tool_results(&self) -> &[ToolResult] {
        &self.tool_results
    }
    pub fn usage(&self) -> &Usage {
        &self.usage
    }
    pub fn is_repair(&self) -> bool {
        self.is_repair
    }

    pub fn executed_descriptor(&self) -> Option<&ModelDescriptor> {
        self.executed_descriptor
            .as_ref()
            .or_else(|| self.response.executed_descriptor())
    }
    pub fn executed_route(&self) -> Option<&RouteId> {
        self.executed_route
            .as_ref()
            .or_else(|| self.response.executed_route())
    }

    pub fn assistant_history_omissions(&self) -> Vec<AssistantHistoryOmission> {
        self.response
            .project_assistant_history()
            .omissions()
            .to_vec()
    }
}

/// Shared trace of a completed, stopped, or suspended run.
///
/// The transcript includes input messages and committed assistant and tool messages, with any
/// history replacements made by `prepare_step`. Agent instructions and repair-only messages
/// are request-scoped and are excluded. A suspended approval step is available separately on
/// the continuation until it can be settled atomically.
#[derive(Clone, Default)]
pub struct RunReport {
    pub(crate) messages: Vec<Message>,
    pub(crate) history_source: Option<ModelDescriptor>,
    pub(crate) steps: Vec<StepRecord>,
    pub(crate) model_transitions: Vec<ModelTransitionRecord>,
    pub(crate) usage_summary: StepUsageSummary,
    pub(crate) warnings: Vec<Warning>,
    pub(crate) executed_descriptor: Option<ModelDescriptor>,
    pub(crate) executed_route: Option<RouteId>,
    pub(crate) budget: BudgetLedger,
    pub(crate) provider_deferred: ProviderDeferredLedger,
}

impl fmt::Debug for RunReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunReport")
            .field("message_count", &self.messages.len())
            .field("step_count", &self.steps.len())
            .field("executed_descriptor", &self.executed_descriptor)
            .field("executed_route", &self.executed_route)
            .finish_non_exhaustive()
    }
}

impl RunReport {
    /// Committed transcript. Message overrides supplied by `prepare_step` during repair
    /// affect that request only and never replace conversation history.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }
    pub fn steps(&self) -> &[StepRecord] {
        &self.steps
    }
    pub fn total_usage(&self) -> &Usage {
        self.usage_summary.total_usage()
    }
    pub fn usage_summary(&self) -> &StepUsageSummary {
        &self.usage_summary
    }
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }
    pub fn model_transitions(&self) -> &[ModelTransitionRecord] {
        &self.model_transitions
    }
    pub fn executed_descriptor(&self) -> Option<&ModelDescriptor> {
        self.executed_descriptor.as_ref()
    }
    pub fn executed_route(&self) -> Option<&RouteId> {
        self.executed_route.as_ref()
    }
    pub fn budget(&self) -> &BudgetLedger {
        &self.budget
    }
    pub fn provider_deferred(&self) -> &[ProviderDeferredObservation] {
        self.provider_deferred.observations()
    }
    pub fn final_response(&self) -> Option<&LanguageResponse> {
        self.steps.last().map(StepRecord::response)
    }
}

/// A validated final output with its transcript and execution provenance.
pub struct RunResult<T> {
    pub output: T,
    pub text: String,
    pub finish_reason: LanguageTermination,
    pub(crate) report: RunReport,
}

impl<T> fmt::Debug for RunResult<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunResult")
            .field("text_bytes", &self.text.len())
            .field("finish_reason", &self.finish_reason)
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}

impl<T> std::ops::Deref for RunResult<T> {
    type Target = RunReport;
    fn deref(&self) -> &RunReport {
        &self.report
    }
}

impl<T> RunResult<T> {
    pub fn output(&self) -> &T {
        &self.output
    }
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn finish_reason(&self) -> &LanguageTermination {
        &self.finish_reason
    }
    pub fn into_output(self) -> T {
        self.output
    }
    pub fn response(&self) -> &LanguageResponse {
        self.report
            .final_response()
            .expect("a completed run has a final model step")
    }
    pub fn was_repaired(&self) -> bool {
        self.report.steps.iter().any(StepRecord::is_repair)
    }
    pub fn report(&self) -> &RunReport {
        &self.report
    }

    /// Return the concatenated reasoning text emitted by the final step, if any.
    pub fn reasoning_text(&self) -> Option<String> {
        self.response().reasoning_text()
    }

    /// Borrow all citations emitted across the run's steps in chronological order.
    pub fn citations(&self) -> Vec<&Citation> {
        self.report
            .steps
            .iter()
            .flat_map(|step| step.response().citations())
            .collect()
    }

    /// Borrow all executable tool calls emitted across the run's steps in chronological order.
    pub fn tool_calls(&self) -> Vec<&ToolCall> {
        self.report
            .steps
            .iter()
            .flat_map(|step| step.response().tool_calls())
            .collect()
    }
}

/// Runtime-owned timeout classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RunTimeoutKind {
    Total,
    ModelStep,
    FirstChunk,
    InterChunk,
    Tool,
}

/// The condition that prevented a run from producing a final output.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RunStopReason {
    Predicate,
    Budget(BudgetError),
    TimedOut {
        kind: RunTimeoutKind,
        partial: Option<Box<PartialLanguageOutput>>,
    },
    ToolOutcome {
        call_id: String,
        outcome: ToolOutcome,
    },
    AwaitingProvider {
        pending: usize,
    },
}

/// Known work retained when a run stops before final output.
#[derive(Debug, Clone)]
pub struct RunStopReport {
    pub reason: RunStopReason,
    pub report: RunReport,
}

impl RunStopReport {
    fn into_error(self) -> Error {
        match self.reason {
            RunStopReason::Budget(error) => {
                Error::new(ErrorKind::LimitExceeded, "run budget exhausted").with_source(error)
            }
            RunStopReason::TimedOut { partial, .. } => {
                Error::new(ErrorKind::Timeout, "run timed out")
                    .with_optional_partial(partial.map(|partial| *partial))
            }
            RunStopReason::ToolOutcome { .. } => Error::tool("run stopped after a tool outcome"),
            RunStopReason::AwaitingProvider { .. } => {
                Error::unsupported("run is awaiting a provider-side continuation")
            }
            RunStopReason::Predicate => Error::new(
                ErrorKind::PartialResult,
                "run stopped at a business predicate",
            ),
        }
    }
}

/// The single outcome produced by generation, streaming, or approval resumption.
#[derive(Debug)]
#[non_exhaustive]
pub enum RunOutcome<T> {
    Completed(RunResult<T>),
    Suspended(ApprovalSuspension<T>),
    Stopped(RunStopReport),
}

impl<T> RunOutcome<T> {
    pub fn report(&self) -> &RunReport {
        match self {
            Self::Completed(result) => result.report(),
            Self::Suspended(suspension) => suspension.report(),
            Self::Stopped(stopped) => &stopped.report,
        }
    }

    /// Require a completed output when the caller cannot handle pauses or partial reports.
    pub fn into_completed(self) -> Result<RunResult<T>, Error> {
        match self {
            Self::Completed(result) => Ok(result),
            Self::Suspended(_) => Err(Error::new(
                ErrorKind::Authorization,
                "run is awaiting tool approval",
            )),
            Self::Stopped(stopped) => Err(stopped.into_error()),
        }
    }

    pub fn status(&self) -> RunStatus {
        match self {
            Self::Completed(_) => RunStatus::Completed,
            Self::Suspended(_) => RunStatus::Suspended,
            Self::Stopped(_) => RunStatus::Stopped,
        }
    }
}

/// The settlement represented by a finish callback or terminal stream event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RunStatus {
    Completed,
    Suspended,
    Stopped,
    Failed,
}

/// Why provisional content from the current step was withdrawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StepResetReason {
    /// A terminal refusal replaced the streamed draft.
    AuthoritativeRefusal,
    /// The provider discarded a draft that failed schema enforcement.
    SchemaEnforcementFailed,
}

/// A canonical event from one run. Structured text is emitted only after validation.
#[non_exhaustive]
pub enum RunEvent {
    Started {
        descriptor: ModelDescriptor,
        route: Option<RouteId>,
    },
    StepStarted {
        index: u32,
        descriptor: ModelDescriptor,
        route: Option<RouteId>,
        is_repair: bool,
    },
    /// Discard all displayed parts since this step started.
    StepReset {
        step: u32,
        reason: StepResetReason,
    },
    ModelTransition {
        transition: Box<ModelTransitionRecord>,
    },
    Model {
        step: u32,
        event: LanguageStreamEvent,
    },
    TextDelta {
        step: u32,
        delta: String,
    },
    ToolPrepared {
        step: u32,
        ordinal: usize,
        call: ToolCall,
    },
    ToolStarted {
        step: u32,
        ordinal: usize,
        call: ToolCall,
    },
    ToolProgress {
        call_id: String,
        tool_name: String,
        payload: Value,
    },
    ToolCompleted {
        step: u32,
        ordinal: usize,
        result: ToolResult,
    },
    ToolFailed {
        step: u32,
        ordinal: usize,
        call_id: String,
        kind: ErrorKind,
    },
    ApprovalRequested {
        request: Box<ApprovalRequest>,
    },
    ApprovalDecided {
        call_id: String,
        approved: bool,
    },
    RepairStarted {
        attempt: u32,
        failure: StructuredOutputFailureKind,
    },
    ProvisionalOutput {
        attempt: u32,
        value: Value,
    },
    /// One incrementally completed element scanned from a streaming [`crate::Output::array`].
    ArrayElement {
        step: u32,
        index: usize,
        value: Value,
    },
    OutputValidated {
        attempt: u32,
        value: Value,
    },
    Usage {
        step: u32,
        usage: Usage,
    },
    StepFinished {
        record: Box<StepRecord>,
    },
    Terminal {
        status: RunStatus,
        reason: Option<Box<RunStopReason>>,
    },
}

impl fmt::Debug for RunEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Started { .. } => "Started",
            Self::StepStarted { .. } => "StepStarted",
            Self::StepReset { .. } => "StepReset",
            Self::ModelTransition { .. } => "ModelTransition",
            Self::Model { .. } => "Model",
            Self::TextDelta { .. } => "TextDelta",
            Self::ToolPrepared { .. } => "ToolPrepared",
            Self::ToolStarted { .. } => "ToolStarted",
            Self::ToolProgress { .. } => "ToolProgress",
            Self::ToolCompleted { .. } => "ToolCompleted",
            Self::ToolFailed { .. } => "ToolFailed",
            Self::ApprovalRequested { .. } => "ApprovalRequested",
            Self::ApprovalDecided { .. } => "ApprovalDecided",
            Self::RepairStarted { .. } => "RepairStarted",
            Self::ProvisionalOutput { .. } => "ProvisionalOutput",
            Self::ArrayElement { .. } => "ArrayElement",
            Self::OutputValidated { .. } => "OutputValidated",
            Self::Usage { .. } => "Usage",
            Self::StepFinished { .. } => "StepFinished",
            Self::Terminal { .. } => "Terminal",
        };
        formatter.debug_struct(name).finish_non_exhaustive()
    }
}

/// Pull-driven stream. All views advance the same cursor and `finish()` drains any remainder.
///
/// One terminal event reports completion, suspension, or a policy/budget stop. An execution
/// failure is the last item as `Err`. Dropping an active stream cancels in-flight work.
pub struct RunStream<T = String> {
    driver: Option<BoxFuture<'static, Result<RunOutcome<T>, Error>>>,
    events: mpsc::Receiver<RunEvent>,
    startup_events: VecDeque<RunEvent>,
    outcome: Option<Result<Box<RunOutcome<T>>, Arc<Error>>>,
    cancellation: Cancellation,
    mode: OutputMode,
    terminal_seen: bool,
    progress: ResumedStepProgress,
    resumed_step_progress: Option<ResumedStepProgress>,
    smooth_buffer: TextBuffer,
}

impl<T> fmt::Debug for RunStream<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunStream")
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl<T> RunStream<T> {
    pub(crate) fn new(
        driver: BoxFuture<'static, Result<RunOutcome<T>, Error>>,
        events: mpsc::Receiver<RunEvent>,
        cancellation: Cancellation,
        mode: OutputMode,
        startup_events: VecDeque<RunEvent>,
        resumed_step_progress: Option<ResumedStepProgress>,
    ) -> Self {
        Self {
            driver: Some(driver),
            events,
            startup_events,
            outcome: None,
            cancellation,
            mode,
            terminal_seen: false,
            progress: ResumedStepProgress::resumed(resumed_step_progress.as_ref()),
            resumed_step_progress,
            smooth_buffer: TextBuffer::default(),
        }
    }

    /// Return `true` when this run emits ordinary assistant text rather than validated structured output.
    pub fn is_text_output(&self) -> bool {
        self.mode == OutputMode::Text
    }

    /// Progress inherited from the prior stream at an approval boundary.
    pub fn resumed_step_progress(&self) -> Option<&ResumedStepProgress> {
        self.resumed_step_progress.as_ref()
    }

    fn track_event(&mut self, event: &RunEvent) {
        match event {
            RunEvent::StepStarted { index, .. } => {
                self.progress = ResumedStepProgress::new(*index);
            }
            RunEvent::StepReset { step, .. } => {
                self.progress = ResumedStepProgress::new(*step);
                self.smooth_buffer = TextBuffer::default();
            }
            RunEvent::Model { event, .. } => self.progress.model(event),
            RunEvent::ToolPrepared { call, .. } => self.progress.call(call.id()),
            RunEvent::ApprovalRequested { request } => self.progress.call(request.call_id()),
            RunEvent::ToolCompleted { result, .. } => self.progress.result(&result.call_id),
            RunEvent::TextDelta { delta, .. } => {
                self.progress.text_bytes = self.progress.text_bytes.saturating_add(delta.len());
            }
            _ => {}
        }
    }

    /// Step, model, tool, approval, repair, usage, and terminal events.
    pub fn full_stream(&mut self) -> &mut Self {
        self
    }

    /// Read the next canonical event from the shared stream cursor.
    pub async fn next_event(&mut self) -> Option<Result<RunEvent, Error>> {
        self.next().await
    }

    /// Incremental assistant text. Structured runs emit only canonical validated JSON.
    pub fn text_stream(&mut self) -> impl Stream<Item = Result<String, Error>> + Send + '_
    where
        T: Send,
    {
        async_stream::stream! {
            if let Some(buffered) = self.smooth_buffer.take_remaining() {
                yield Ok(buffered);
            }
            while let Some(delta) = self.next_text_delta().await {
                yield delta;
            }
        }
    }

    async fn next_text_delta(&mut self) -> Option<Result<String, Error>> {
        while let Some(event) = self.next().await {
            match event {
                Ok(RunEvent::TextDelta { delta, .. }) => return Some(Ok(delta)),
                Ok(RunEvent::StepFinished { record }) if self.mode == OutputMode::Text => {
                    if let Some(final_text) = record.response().output_text()
                        && self.progress.text_bytes < final_text.len()
                        && final_text.is_char_boundary(self.progress.text_bytes)
                    {
                        let remainder = final_text[self.progress.text_bytes..].to_owned();
                        self.progress.text_bytes = final_text.len();
                        return Some(Ok(remainder));
                    }
                }
                Ok(_) => {}
                Err(error) => return Some(Err(error)),
            }
        }
        None
    }

    pub fn smooth_text_stream(
        &mut self,
        options: SmoothStreamOptions,
    ) -> impl Stream<Item = Result<String, Error>> + Send + '_
    where
        T: Send,
    {
        async_stream::try_stream! {
            let mut scanned = 0;
            let mut eof = false;
            loop {
                if let Some(end) = self.smooth_buffer.chunk_end(options.chunking, &mut scanned, eof) {
                    wait_for_chunk(options.delay, std::future::pending()).await;
                    scanned = 0;
                    yield self.smooth_buffer.take_prefix(end);
                } else if eof {
                    break;
                } else {
                    let next = self.next_text_delta().await;
                    if self.smooth_buffer.is_empty() {
                        scanned = 0;
                    }
                    match next {
                        Some(Ok(delta)) => self.smooth_buffer.append(delta),
                        Some(Err(error)) => {
                            self.smooth_buffer = TextBuffer::default();
                            Err(error)?;
                        }
                        None => eof = true,
                    }
                }
            }
        }
    }

    /// Parsed previews when enabled on [`crate::Output`], followed by the validated JSON.
    /// Use [`Self::full_stream`] for the attempt index of each preview.
    pub fn partial_output_stream(&mut self) -> impl Stream<Item = Result<Value, Error>> + Send + '_
    where
        T: Send,
    {
        self.filter_map(|event| async {
            match event {
                Ok(
                    RunEvent::ProvisionalOutput { value, .. }
                    | RunEvent::OutputValidated { value, .. },
                ) => Some(Ok(value)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            }
        })
    }

    /// Drain remaining events and return the same outcome available to a generation caller.
    pub async fn finish(mut self) -> Result<RunOutcome<T>, Error> {
        while self.next().await.is_some() {}
        match self.outcome.take() {
            Some(Ok(outcome)) => Ok(*outcome),
            Some(Err(error)) => Err(Arc::try_unwrap(error).unwrap_or_else(snapshot_error)),
            None => Err(Error::unexpected_eof()),
        }
    }
}

impl<T: DeserializeOwned + Send> RunStream<Vec<T>> {
    /// Incrementally yield completed elements of a streaming [`crate::Output::array`] as
    /// each element finishes arriving, validating each item against `T` immediately.
    ///
    /// For non-chunked providers that only deliver a single terminal response, elements are
    /// yielded once whole-output validation completes.
    pub fn element_stream(&mut self) -> impl Stream<Item = Result<T, Error>> + Send + '_ {
        async_stream::stream! {
            let mut active_step: Option<u32> = None;
            let mut emitted_in_step: usize = 0;

            while let Some(event) = self.next().await {
                match event {
                    Ok(RunEvent::StepStarted { index, .. }) => {
                        active_step = Some(index);
                        emitted_in_step = 0;
                    }
                    Ok(RunEvent::StepReset { step, .. }) => {
                        active_step = Some(step);
                        emitted_in_step = 0;
                    }
                    Ok(RunEvent::ArrayElement { step, index, value })
                        if self.mode == OutputMode::Array =>
                    {
                        if active_step != Some(step) {
                            active_step = Some(step);
                            emitted_in_step = 0;
                        }
                        if index >= emitted_in_step {
                            emitted_in_step = index.saturating_add(1);
                            yield serde_json::from_value(value).map_err(|error| {
                                Error::structured_output(
                                    "streamed array element could not be decoded",
                                )
                                .with_source(error)
                            });
                        }
                    }
                    Ok(RunEvent::OutputValidated { attempt, value })
                        if self.mode == OutputMode::Array =>
                    {
                        if active_step != Some(attempt) {
                            active_step = Some(attempt);
                            emitted_in_step = 0;
                        }
                        if let Value::Array(items) = value {
                            let total = items.len();
                            for item in items.into_iter().skip(emitted_in_step) {
                                yield serde_json::from_value(item).map_err(|error| {
                                    Error::structured_output(
                                        "validated array element could not be decoded",
                                    )
                                    .with_source(error)
                                });
                            }
                            emitted_in_step = emitted_in_step.max(total);
                        }
                    }
                    Ok(_) => {}
                    Err(error) => yield Err(error),
                }
            }
        }
    }
}

impl<T> Stream for RunStream<T> {
    type Item = Result<RunEvent, Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.terminal_seen {
            return Poll::Ready(None);
        }
        if let Some(event) = self.startup_events.pop_front() {
            self.track_event(&event);
            return Poll::Ready(Some(Ok(event)));
        }
        // Do not poll the driver past an available event. Dropping after a lifecycle
        // event thus prevents work that would only begin on the next consumer poll.
        if let Poll::Ready(Some(event)) = self.events.poll_recv(cx) {
            self.track_event(&event);
            return Poll::Ready(Some(Ok(event)));
        }
        if let Some(driver) = &mut self.driver
            && let Poll::Ready(outcome) = driver.as_mut().poll(cx)
        {
            self.driver = None;
            self.outcome = Some(outcome.map(Box::new).map_err(Arc::new));
        }
        if let Poll::Ready(Some(event)) = self.events.poll_recv(cx) {
            self.track_event(&event);
            return Poll::Ready(Some(Ok(event)));
        }
        if self.outcome.is_none() {
            return Poll::Pending;
        }
        // The driver may settle before the last approval events leave the queue.
        let this = &mut *self;
        if let Some(Ok(outcome)) = &mut this.outcome
            && let RunOutcome::Suspended(suspension) = outcome.as_mut()
        {
            suspension.set_progress(std::mem::take(&mut this.progress));
        }
        self.terminal_seen = true;
        Poll::Ready(self.outcome.as_ref().map(|outcome| match outcome {
            Ok(outcome) => Ok(RunEvent::Terminal {
                status: outcome.status(),
                reason: match outcome.as_ref() {
                    RunOutcome::Stopped(stopped) => Some(Box::new(stopped.reason.clone())),
                    _ => None,
                },
            }),
            Err(error) => Err(snapshot_error(Arc::clone(error))),
        }))
    }
}

impl<T> Drop for RunStream<T> {
    fn drop(&mut self) {
        if self.driver.is_some() {
            self.cancellation.cancel();
        }
    }
}

pub(crate) fn snapshot_error(error: Arc<Error>) -> Error {
    let message =
        PublicDiagnosticText::new(error.message()).unwrap_or_else(|_| "run failed".into());
    let mut snapshot = Error::new(error.kind(), message).with_context(error.context().clone());
    if let Some(detail) = error.detail() {
        snapshot = snapshot.with_detail(detail.clone());
    }
    if let Some(diagnostics) = error.diagnostics() {
        snapshot = snapshot.with_diagnostics(diagnostics.clone());
    }
    if let Some(partial) = error.partial() {
        snapshot = snapshot.with_partial(partial.clone());
    }
    snapshot.with_source(error)
}

/// An effect that crossed dispatch but has no reliable completed checkpoint.
///
/// Use [`Self::from_error`] to inspect this evidence on an SDK tool error.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("tool effect is indeterminate after dispatch")]
pub struct IndeterminateEffect {
    pub call_id: String,
    pub binding_fingerprint: String,
    pub reason: String,
}

impl fmt::Debug for IndeterminateEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IndeterminateEffect")
            .finish_non_exhaustive()
    }
}

impl IndeterminateEffect {
    /// Inspect an SDK error for an interrupted side effect and its frozen binding fingerprint.
    pub fn from_error(error: &Error) -> Option<&Self> {
        Self::find_in_error(error, true)
    }

    pub(crate) fn from_dispatch_error(error: &Error) -> Option<&Self> {
        Self::find_in_error(error, false)
    }

    fn find_in_error(error: &Error, allow_bare_evidence: bool) -> Option<&Self> {
        let mut source: &(dyn std::error::Error + 'static) = error;
        // Error sources may be supplied by callers. Bound traversal even if a chain cycles.
        for _ in 0..16 {
            if allow_bare_evidence && let Some(effect) = source.downcast_ref::<Self>() {
                return Some(effect);
            }
            if let Some(failure) = source.downcast_ref::<IndeterminateToolError>() {
                return Some(&failure.effect);
            }
            if let Some(ToolExecutionError::IndeterminateDelegation { source, .. }) =
                source.downcast_ref::<ToolExecutionError>()
            {
                return Some(source.effect());
            }
            source = match source.downcast_ref::<Error>() {
                Some(error) => error.sensitive_source()?.expose(),
                None => source.source()?,
            };
        }
        None
    }

    pub(crate) fn into_tool_error(
        self,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Error {
        Error::tool("tool effect is indeterminate after dispatch").with_source(
            IndeterminateToolError {
                effect: self,
                source: Box::new(source),
            },
        )
    }
}

#[derive(thiserror::Error)]
#[error("{effect}")]
struct IndeterminateToolError {
    effect: IndeterminateEffect,
    #[source]
    source: Box<dyn std::error::Error + Send + Sync>,
}

impl fmt::Debug for IndeterminateToolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IndeterminateToolError")
            .field("effect", &self.effect)
            .finish_non_exhaustive()
    }
}
