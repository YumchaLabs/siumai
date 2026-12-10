//! Shared run lifecycle for generation, streaming, and approval resumption.

mod completed_step;
mod continuation;
mod model_step;
mod prepare;
mod tool_dispatch;

use std::collections::BTreeMap;
use std::future::{Future, poll_fn};
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use siumai_core::{
    CallOptions, Cancellation, ContentPart, Error, ErrorKind, GenerationConfig, LanguageModel,
    LanguageRequest, LanguageResponse, LanguageTermination, Message, ModelDescriptor,
    PartialLanguageOutput, ToolResult, Usage,
};
use tokio::sync::mpsc;

use crate::call::CancelOnDrop;
use crate::output::permits_local_tools;
use crate::sdk::RunConfig;
use crate::tool::{Delegation, ToolSet, ToolVisibility};
use crate::{
    BudgetError, FinishEvent, IndeterminateEffect, Output, RunEvent, RunOutcome, RunReport,
    RunResult, RunStartEvent, RunStatus, RunStopReason, RunStopReport, RunStream, RunTimeoutKind,
    StepRecord, StepSummary, StructuredOutputAttemptKind, StructuredOutputRepair,
};

use self::completed_step::ToolPlan;
pub use self::continuation::{ApprovalContinuation, ApprovalSuspension};
use self::model_step::InFlightStep;
use self::tool_dispatch::{ToolDispatchContext, dispatch_tools};

const EVENT_CAPACITY: usize = 64;

#[derive(Clone, Copy)]
pub(crate) enum RunMode {
    Generate,
    Stream,
}

pub(crate) struct RunEngine<T> {
    config: RunConfig,
    output: Output<T>,
    request: LanguageRequest,
    model: Arc<dyn LanguageModel>,
    mode: RunMode,
    tools: ToolSet,
    visibility: Option<ToolVisibility>,
    history_source: Option<ModelDescriptor>,
    options: CallOptions,
    deadline: Instant,
    cancellation: Cancellation,
    _cancel_on_drop: CancelOnDrop,
    delegation: Delegation,
    report: RunReport,
    repair: Option<RepairStep>,
    events: Events,
}

impl<T> RunEngine<T> {
    pub(crate) fn new(
        config: RunConfig,
        mut output: Output<T>,
        mut request: LanguageRequest,
        model: Arc<dyn LanguageModel>,
        mode: RunMode,
        history_source: Option<ModelDescriptor>,
        delegation: Option<Delegation>,
    ) -> Result<Self, Error> {
        if let Some(spec) = request.structured_output.take() {
            output.set_request_spec(spec)?;
        }
        let (tools, visibility) = config.catalog(&request.tools)?;
        let options = config.call_options.clone().resolve_deadline()?;
        let cancellation = options.cancellation().child();
        let delegation =
            delegation.unwrap_or_else(|| Delegation::root(config.budget.max_steps(), 0));
        let deadline = config
            .budget
            .deadline_from(Instant::now(), options.deadline());
        let deadline = delegation
            .deadline()
            .map_or(deadline, |parent| deadline.min(parent));
        let options = options
            .with_cancellation(cancellation.clone())
            .with_deadline(deadline);
        let report = RunReport {
            messages: std::mem::take(&mut request.messages),
            ..RunReport::default()
        };
        Ok(Self {
            config,
            output,
            request,
            model,
            mode,
            tools,
            visibility,
            history_source,
            options,
            deadline,
            cancellation: cancellation.clone(),
            _cancel_on_drop: CancelOnDrop(cancellation),
            delegation,
            report,
            repair: None,
            events: Events::default(),
        })
    }

    async fn start(&mut self) -> Result<InFlightStep, Halt> {
        let start = RunStartEvent {
            descriptor: self.model.descriptor().clone(),
            route: self.model.route_id().cloned(),
        };
        if let Some(hook) = &self.config.callbacks.start {
            hook(&start);
        }
        self.events
            .emit(RunEvent::Started {
                descriptor: start.descriptor,
                route: start.route,
            })
            .await;
        self.begin_step().await
    }

    fn check_active(&self) -> Result<(), Halt> {
        if self.cancellation.is_cancelled() {
            return Err(Halt::cancelled());
        }
        if Instant::now() >= self.deadline {
            return Err(Halt::timeout(RunTimeoutKind::Total, None));
        }
        Ok(())
    }

    fn record_usage(&mut self, usage: &Usage) -> Result<(), Halt> {
        self.report.usage_summary.record(usage);
        self.report
            .budget
            .charge_usage(usage, &self.config.budget)?;
        Ok(())
    }

    fn set_execution_identity(&mut self, response: &LanguageResponse) {
        self.report.executed_descriptor = response.executed_descriptor().cloned();
        self.report.executed_route = response.executed_route().cloned();
        self.report.warnings.extend_from_slice(response.warnings());
    }

    async fn record_step(&mut self, step: ModelStep, tool_results: Vec<ToolResult>) {
        let record = StepRecord::new(
            step.index,
            step.response,
            tool_results,
            step.usage,
            step.is_repair,
        );
        if let Some(hook) = &self.config.callbacks.step_finish {
            hook(&record);
        }
        if self.events.0.is_some() {
            self.events
                .emit(RunEvent::StepFinished {
                    record: Box::new(record.clone()),
                })
                .await;
        }
        self.report.steps.push(record);
    }

    fn commit_assistant(
        &mut self,
        response: &LanguageResponse,
        canonical_text: Option<&str>,
        results: Vec<ToolResult>,
    ) {
        if let Some(mut message) = response.project_assistant_history().into_message() {
            if let Some(text) = canonical_text {
                message
                    .content_mut()
                    .retain(|part| !matches!(part.content(), ContentPart::Text { .. }));
                message
                    .content_mut()
                    .insert(0, siumai_core::MessagePart::text(text));
            }
            self.report.messages.push(message);
        }
        if !results.is_empty() {
            self.report.messages.push(Message::new(
                siumai_core::MessageRole::Tool,
                results.into_iter().map(ContentPart::ToolResult),
            ));
        }
        self.history_source = response.executed_descriptor().cloned();
    }

    fn predicate_matches(&self, step: &ModelStep) -> bool {
        let tool_calls: Vec<_> = step
            .response
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call.name().to_owned()),
                _ => None,
            })
            .collect();
        self.config.stop_when.matches(&StepSummary {
            step_index: step.index,
            steps_completed: step.index + 1,
            has_tool_calls: !tool_calls.is_empty(),
            tool_calls,
            finish_reason: step.response.termination().clone(),
        })
    }

    fn notify_finish(
        &self,
        status: RunStatus,
        text: &str,
        stop_reason: Option<&RunStopReason>,
        error: Option<&Error>,
    ) {
        if let Some(hook) = &self.config.callbacks.finish {
            hook(&FinishEvent {
                status,
                text,
                steps: self.report.steps(),
                total_usage: self.report.total_usage(),
                finish_reason: self
                    .report
                    .final_response()
                    .map(LanguageResponse::termination),
                was_repaired: self.report.steps().iter().any(StepRecord::is_repair),
                report: &self.report,
                stop_reason,
                error,
            });
        }
    }
}

struct ModelStep {
    index: u32,
    response: LanguageResponse,
    usage: Usage,
    wire: Option<crate::PreparedWireSchema>,
    is_repair: bool,
    provider_pending: usize,
    repair_defaults: Option<RepairDefaults>,
}

struct RepairDefaults {
    model: Arc<dyn LanguageModel>,
    instructions: Vec<Message>,
    generation: GenerationConfig,
    options: CallOptions,
}

struct RepairStep {
    prompt: StructuredOutputRepair,
    defaults: RepairDefaults,
}

struct PendingStep {
    model: ModelStep,
    tools: ToolPlan,
}

enum Stage {
    Model(Box<InFlightStep>),
    Tools(Box<PendingStep>),
    Resume {
        step: Box<PendingStep>,
        decisions: BTreeMap<String, crate::tool::ApprovalDecision>,
    },
}

enum Settlement<T> {
    Completed {
        output: T,
        text: String,
        finish_reason: LanguageTermination,
    },
    Suspended(Box<PendingStep>),
}

impl<T: Send + 'static> RunEngine<T> {
    pub(crate) async fn generate(mut self) -> Result<RunOutcome<T>, Error> {
        let initial = self
            .start()
            .await
            .map(|flight| Stage::Model(Box::new(flight)));
        self.drive(initial).await
    }

    pub(crate) async fn stream(mut self) -> Result<RunStream<T>, Error> {
        let receiver = self.open_events();
        let initial = self
            .start()
            .await
            .map(|flight| Stage::Model(Box::new(flight)));
        if let Err(Halt::Failed(error)) = initial {
            self.notify_finish(RunStatus::Failed, "", None, Some(&error));
            return Err(error);
        }
        Ok(self.into_stream(receiver, initial))
    }

    fn open_events(&mut self) -> mpsc::Receiver<RunEvent> {
        let (sender, receiver) = mpsc::channel(EVENT_CAPACITY);
        self.events = Events(Some(sender), false);
        receiver
    }

    fn into_stream(
        mut self,
        receiver: mpsc::Receiver<RunEvent>,
        initial: Result<Stage, Halt>,
    ) -> RunStream<T> {
        self.mode = RunMode::Stream;
        self.events.1 = true;
        let mode = self.output.mode();
        let cancellation = self.cancellation.clone();
        RunStream::new(Box::pin(self.drive(initial)), receiver, cancellation, mode)
    }

    async fn drive(mut self, initial: Result<Stage, Halt>) -> Result<RunOutcome<T>, Error> {
        let settlement = match initial {
            Ok(stage) => self.drive_steps(stage).await,
            Err(halt) => Err(halt),
        };
        match settlement {
            Ok(Settlement::Completed {
                output,
                text,
                finish_reason,
            }) => {
                self.notify_finish(RunStatus::Completed, &text, None, None);
                Ok(RunOutcome::Completed(RunResult {
                    output,
                    text,
                    finish_reason,
                    report: self.report,
                }))
            }
            Ok(Settlement::Suspended(step)) => {
                self.notify_finish(RunStatus::Suspended, "", None, None);
                self.events = Events::default();
                Ok(RunOutcome::Suspended(ApprovalSuspension::new(self, step)))
            }
            Err(Halt::Stop(reason)) => {
                self.notify_finish(RunStatus::Stopped, "", Some(&reason), None);
                Ok(RunOutcome::Stopped(RunStopReport {
                    reason: *reason,
                    report: self.report,
                }))
            }
            Err(Halt::Failed(error)) => {
                self.notify_finish(RunStatus::Failed, "", None, Some(&error));
                Err(error)
            }
        }
    }

    async fn drive_steps(&mut self, mut stage: Stage) -> Result<Settlement<T>, Halt> {
        loop {
            match stage {
                Stage::Model(flight) => {
                    let (step, tools, suppressed) = self.finish_model_step(*flight).await?;
                    if !suppressed
                        && permits_local_tools(&step.response)
                        && has_local_calls(&step.response)
                    {
                        let tools = match self.plan_tools(&step.response, &tools, step.index).await
                        {
                            Ok(tools) => tools,
                            Err(halt) => {
                                self.record_step(step, Vec::new()).await;
                                return Err(halt);
                            }
                        };
                        if tools.stop.is_none() && !tools.pending.is_empty() {
                            return Ok(Settlement::Suspended(Box::new(PendingStep {
                                model: step,
                                tools,
                            })));
                        }
                        stage = Stage::Tools(Box::new(PendingStep { model: step, tools }));
                        continue;
                    }
                    if suppressed
                        && step.wire.is_none()
                        && permits_local_tools(&step.response)
                        && has_local_calls(&step.response)
                    {
                        self.record_step(step, Vec::new()).await;
                        return Err(Error::tool(
                            "model requested a local tool with tools disabled",
                        )
                        .into());
                    }
                    if let Some(completed) = self.settle_output(step).await? {
                        return Ok(completed);
                    }
                }
                Stage::Tools(step) => self.settle_tools(*step).await?,
                Stage::Resume {
                    mut step,
                    decisions,
                } => {
                    if let Err(halt) = self
                        .apply_approvals(&mut step.tools, decisions, step.model.index)
                        .await
                    {
                        self.record_step(step.model, Vec::new()).await;
                        return Err(halt);
                    }
                    self.settle_tools(*step).await?;
                }
            }
            stage = Stage::Model(Box::new(self.begin_step().await?));
        }
    }

    async fn settle_tools(&mut self, pending: PendingStep) -> Result<(), Halt> {
        let PendingStep { model, mut tools } = pending;
        let halt = match tools.stop.take() {
            Some(reason) => Some(reason.into()),
            None => {
                dispatch_tools(
                    ToolDispatchContext {
                        budget: &mut self.report.budget,
                        budget_limits: &self.config.budget,
                        cancellation: &self.cancellation,
                        total_deadline: self.deadline,
                        outcome_policy: self.config.tool_outcome_policy,
                        delegation: &self.delegation,
                        callbacks: &self.config.callbacks,
                        events: &self.events,
                        step: model.index,
                    },
                    tools.authorized,
                    &mut tools.results,
                )
                .await
            }
        };
        for _ in tools.pending {
            self.report.budget.release_pending_approval();
        }
        let results: Vec<_> = tools.results.into_iter().map(|item| item.result).collect();
        if local_call_count(&model.response) == results.len() {
            self.commit_assistant(&model.response, None, results.clone());
        }
        let stop = response_stop(self.predicate_matches(&model), model.provider_pending);
        self.record_step(model, results).await;
        halt.or(stop).map_or(Ok(()), Err)
    }

    async fn settle_output(&mut self, mut step: ModelStep) -> Result<Option<Settlement<T>>, Halt> {
        if let Some(halt) = response_stop(self.predicate_matches(&step), step.provider_pending) {
            if !step.is_repair && step.wire.is_none() && !has_local_calls(&step.response) {
                self.commit_assistant(&step.response, None, Vec::new());
            }
            self.record_step(step, Vec::new()).await;
            return Err(halt);
        }

        let finish_reason = step.response.termination().clone();
        let (output, text) = if let Some(wire) = &step.wire {
            let text = step.response.output_text().unwrap_or_default();
            let attempt = if step.is_repair {
                StructuredOutputAttemptKind::Repair
            } else {
                StructuredOutputAttemptKind::Initial
            };
            match self
                .output
                .decode_structured(&step.response, wire, text, attempt)
            {
                Ok((output, value)) => {
                    let text = value.to_string();
                    self.events
                        .emit(RunEvent::OutputValidated {
                            attempt: step.index,
                            value,
                        })
                        .await;
                    self.events
                        .emit(RunEvent::TextDelta {
                            step: step.index,
                            delta: text.clone(),
                        })
                        .await;
                    self.commit_assistant(&step.response, Some(&text), Vec::new());
                    (output, text)
                }
                Err(error) => {
                    let defaults = step.repair_defaults.take();
                    self.record_step(step, Vec::new()).await;
                    if self.output.repair_policy().allows(&error)
                        && let Some(defaults) = defaults
                    {
                        self.repair = Some(RepairStep {
                            prompt: StructuredOutputRepair::new(error),
                            defaults,
                        });
                        return Ok(None);
                    }
                    return Err(
                        Error::structured_output("structured output validation failed")
                            .with_source(error)
                            .into(),
                    );
                }
            }
        } else {
            let text = step.response.output_text().unwrap_or_default();
            let output = self.output.decode_text(text.clone())?;
            if !has_local_calls(&step.response) {
                self.commit_assistant(&step.response, None, Vec::new());
            }
            (output, text)
        };
        self.record_step(step, Vec::new()).await;
        Ok(Some(Settlement::Completed {
            output,
            text,
            finish_reason,
        }))
    }
}

fn response_stop(predicate: bool, provider_pending: usize) -> Option<Halt> {
    if predicate {
        Some(RunStopReason::Predicate.into())
    } else if provider_pending > 0 {
        Some(
            RunStopReason::AwaitingProvider {
                pending: provider_pending,
            }
            .into(),
        )
    } else {
        None
    }
}

fn local_call_count(response: &LanguageResponse) -> usize {
    response.content().iter().filter(|part| matches!(part, ContentPart::ToolCall(call) if call.owner() == &siumai_core::ExecutionOwner::Local)).count()
}

fn has_local_calls(response: &LanguageResponse) -> bool {
    local_call_count(response) > 0
}

#[derive(Clone, Default)]
struct Events(Option<mpsc::Sender<RunEvent>>, bool);

impl Events {
    async fn emit(&self, event: RunEvent) {
        if let Some(sender) = &self.0 {
            let _ = sender.send(event).await;
            if self.1 {
                // Yield once so the pull-driven consumer can act on lifecycle events
                // before the next operation begins. The stream also drains tool progress.
                let mut yielded = false;
                poll_fn(|cx| {
                    if std::mem::replace(&mut yielded, true) {
                        Poll::Ready(())
                    } else {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
            }
        }
    }
}

enum Halt {
    Stop(Box<RunStopReason>),
    Failed(Error),
}

impl Halt {
    fn cancelled() -> Self {
        Error::cancelled("run was cancelled").into()
    }

    fn timeout(kind: RunTimeoutKind, partial: Option<PartialLanguageOutput>) -> Self {
        RunStopReason::TimedOut {
            kind,
            partial: partial.map(Box::new),
        }
        .into()
    }

    fn indeterminate(effect: IndeterminateEffect) -> Self {
        let source = std::io::Error::other("tool dispatch checkpoint unavailable");
        effect.into_tool_error(source).into()
    }

    fn kind(&self) -> ErrorKind {
        match self {
            Self::Failed(error) => error.kind(),
            Self::Stop(reason) => match reason.as_ref() {
                RunStopReason::Budget(_) => ErrorKind::LimitExceeded,
                RunStopReason::TimedOut { .. } => ErrorKind::Timeout,
                _ => ErrorKind::Tool,
            },
        }
    }
}

impl From<Error> for Halt {
    fn from(error: Error) -> Self {
        Self::Failed(error)
    }
}

impl From<BudgetError> for Halt {
    fn from(error: BudgetError) -> Self {
        RunStopReason::Budget(error).into()
    }
}

impl From<RunStopReason> for Halt {
    fn from(reason: RunStopReason) -> Self {
        Self::Stop(Box::new(reason))
    }
}

enum WaitResult<T> {
    Ready(T),
    TimedOut(RunTimeoutKind),
    Cancelled,
}

async fn wait_for<T>(
    future: impl Future<Output = T>,
    cancellation: &Cancellation,
    deadline: Instant,
    kind: RunTimeoutKind,
) -> WaitResult<T> {
    tokio::select! {
        biased;
        _ = cancellation.cancelled() => WaitResult::Cancelled,
        _ = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => WaitResult::TimedOut(kind),
        value = future => WaitResult::Ready(value),
    }
}

fn checked_deadline(now: Instant, duration: Duration) -> Instant {
    now.checked_add(duration).unwrap_or(now)
}

fn classify_deadline(
    total: Instant,
    local: Instant,
    kind: RunTimeoutKind,
) -> (Instant, RunTimeoutKind) {
    if total <= local {
        (total, RunTimeoutKind::Total)
    } else {
        (local, kind)
    }
}
