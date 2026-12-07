mod completed_step;
mod model_step;
mod tool_dispatch;

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;
use std::time::Instant;

use futures::{Stream, stream};
use siumai_core::{
    CallOptions, Cancellation, ContentPart, Error, ErrorKind, LanguageModel, LanguageRequest,
    LanguageResponse, Message, MessagePart, MessageRole, ToolChoice, ToolResult, Usage,
};

use crate::provider_deferred::ProviderDeferredStep;
use crate::selection::{
    PreparedStepModel, SelectedStepModel, prepare_selected_step_model, select_step_model,
};
use crate::tool::Delegation;
use crate::tool::{
    ApprovalDecider, PreparedVisibleToolCatalog, ToolSet, VisibleToolCatalogError,
    prepare_visible_tool_catalog,
};
use crate::tool_loop::ToolOutcomePolicy;
use crate::{
    ModelTarget, ProjectionPolicy, RunBudget, RunEvent, RunReport, RunStopReason, RunTerminal,
    RunTimeoutKind, Runtime, StepModelSelector, StepOptions, StepRecord, SuspensionReason,
};

use self::completed_step::{
    CompletedStepContext, CompletedStepPlan, CompletedStepPlanningError, plan_completed_step,
};
use self::model_step::{ModelStepContext, ModelStepPoll, ModelStepState};
pub(crate) use self::tool_dispatch::execution_error_outcome;
use self::tool_dispatch::{
    IndexedAuthorizedCall, IndexedResult, PendingApprovalCall, ToolDispatchContext,
    ToolDispatchOutcome, ToolDispatchStop as ExecutionStop, dispatch_tools,
};

pub(crate) struct StepEngine {
    runtime: Runtime,
    model: Arc<dyn LanguageModel>,
    tools: ToolSet,
    visible_tools: PreparedVisibleToolCatalog,
    request: LanguageRequest,
    step_options: StepOptions,
    call_options: CallOptions,
    outcome_policy: ToolOutcomePolicy,
    approval_decider: Arc<dyn ApprovalDecider>,
    model_selector: Option<Arc<dyn StepModelSelector>>,
    projection_policy: ProjectionPolicy,
    tool_handling: ToolHandling,
    budget: RunBudget,
    delegation: Delegation,
    cancellation: Cancellation,
    target: ModelTarget,
    total_deadline: Instant,
    report: RunReport,
    step: u32,
    phase: EnginePhase,
    pending: VecDeque<RunEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolHandling {
    Execute,
    ObserveOnly,
}

enum EnginePhase {
    Transitioning,
    Streaming(Box<ModelStepState>),
    Tools(Box<PendingToolPhase>),
    ReadyForModel,
    Terminal,
}

impl StepEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn establish(
        runtime: Runtime,
        model: Arc<dyn LanguageModel>,
        tools: ToolSet,
        request: LanguageRequest,
        step_options: StepOptions,
        options: CallOptions,
        outcome_policy: ToolOutcomePolicy,
        approval_decider: Arc<dyn ApprovalDecider>,
        model_selector: Option<Arc<dyn StepModelSelector>>,
        projection_policy: ProjectionPolicy,
        tool_handling: ToolHandling,
    ) -> Result<Self, Error> {
        let target = ModelTarget::from_model(model.as_ref());
        let report = RunReport::new(target, request.messages.clone());
        Self::establish_seeded_inner(
            runtime,
            model,
            tools,
            request,
            step_options,
            options,
            outcome_policy,
            approval_decider,
            model_selector,
            projection_policy,
            tool_handling,
            report,
            0,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn establish_seeded(
        runtime: Runtime,
        model: Arc<dyn LanguageModel>,
        tools: ToolSet,
        request: LanguageRequest,
        step_options: StepOptions,
        options: CallOptions,
        outcome_policy: ToolOutcomePolicy,
        approval_decider: Arc<dyn ApprovalDecider>,
        model_selector: Option<Arc<dyn StepModelSelector>>,
        projection_policy: ProjectionPolicy,
        tool_handling: ToolHandling,
        report: RunReport,
        step: u32,
    ) -> Result<Self, Error> {
        Self::establish_seeded_inner(
            runtime,
            model,
            tools,
            request,
            step_options,
            options,
            outcome_policy,
            approval_decider,
            model_selector,
            projection_policy,
            tool_handling,
            report,
            step,
            true,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn establish_seeded_inner(
        runtime: Runtime,
        model: Arc<dyn LanguageModel>,
        tools: ToolSet,
        mut request: LanguageRequest,
        step_options: StepOptions,
        options: CallOptions,
        outcome_policy: ToolOutcomePolicy,
        approval_decider: Arc<dyn ApprovalDecider>,
        model_selector: Option<Arc<dyn StepModelSelector>>,
        projection_policy: ProjectionPolicy,
        tool_handling: ToolHandling,
        report: RunReport,
        step: u32,
        establishment_failure_as_terminal: bool,
    ) -> Result<Self, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        let suppress_tools =
            options.tools_disabled() || request.tool_choice == Some(ToolChoice::None);
        let (tools, tool_handling) = if suppress_tools {
            request.tools.clear();
            if options.tools_disabled() {
                request.tool_choice = None;
            }
            (ToolSet::default(), ToolHandling::ObserveOnly)
        } else {
            (tools, tool_handling)
        };
        let visible_tools =
            prepare_visible_tool_catalog(std::mem::take(&mut request.tools), &tools)
                .map_err(visible_catalog_error)?;
        request.tools = visible_tools.specs().to_vec();

        let budget = runtime.run_budget().clone();
        let delegation = Delegation::root(budget.max_model_steps(), report.budget().model_steps());
        let cancellation = options.cancellation().child();
        let total_deadline = budget.deadline_from(Instant::now(), options.deadline());
        let call_options = options
            .with_cancellation(cancellation.clone())
            .with_deadline(total_deadline);
        let target = ModelTarget::from_model(model.as_ref());
        if report.current_target() != &target {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "seeded run report targets a different active model",
            ));
        }
        request.messages = report.messages().to_vec();
        let mut pending = VecDeque::new();
        if step == 0 {
            pending.push_back(RunEvent::Started {
                target: target.clone(),
            });
        }
        pending.push_back(RunEvent::StepStarted {
            index: step,
            target: target.clone(),
        });
        let mut engine = Self {
            runtime,
            model,
            tools,
            visible_tools,
            request,
            step_options,
            call_options,
            outcome_policy,
            approval_decider,
            model_selector,
            projection_policy,
            tool_handling,
            budget,
            delegation,
            cancellation,
            target: target.clone(),
            total_deadline,
            report,
            step,
            phase: EnginePhase::Transitioning,
            pending,
        };

        if let Err(error) = engine.charge_model_step() {
            if establishment_failure_as_terminal {
                engine.queue_terminal(RunTerminal::BudgetExceeded {
                    error,
                    report: Box::new(engine.report.clone()),
                });
                return Ok(engine);
            }
            return Err(budget_start_error(error));
        }
        match engine.establish_model_stream(step == 0).await {
            Ok(stream) => {
                engine.phase = EnginePhase::Streaming(Box::new(stream));
                Ok(engine)
            }
            Err(error) if establishment_failure_as_terminal => {
                engine.queue_handshake_failure(error);
                Ok(engine)
            }
            Err(error) => Err(error),
        }
    }

    pub(crate) fn cancellation(&self) -> &Cancellation {
        &self.cancellation
    }

    pub(crate) fn report(&self) -> &RunReport {
        &self.report
    }

    pub(crate) fn into_stream(
        self,
    ) -> impl Stream<Item = Result<RunEvent, Error>> + Send + 'static {
        stream::unfold(self, |mut engine| async move {
            let event = engine.next_event().await?;
            Some((Ok(event), engine))
        })
    }

    async fn next_event(&mut self) -> Option<RunEvent> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Some(event);
            }
            if matches!(self.phase, EnginePhase::Terminal) {
                return None;
            }
            let model_stream_active = matches!(self.phase, EnginePhase::Streaming(_));
            if self.cancellation.is_cancelled() && !model_stream_active {
                self.queue_terminal(RunTerminal::Cancelled {
                    reason: "tool loop cancelled".to_string(),
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
                continue;
            }
            if Instant::now() >= self.total_deadline && !model_stream_active {
                self.queue_terminal(RunTerminal::TimedOut {
                    kind: RunTimeoutKind::Total,
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
                continue;
            }
            match std::mem::replace(&mut self.phase, EnginePhase::Transitioning) {
                EnginePhase::Streaming(stream) => self.poll_model_stream(*stream).await,
                EnginePhase::Tools(prepared) => self.execute_prepared_step(*prepared).await,
                EnginePhase::ReadyForModel => {
                    self.step = self.step.saturating_add(1);
                    self.establish_later_step().await;
                }
                EnginePhase::Terminal => return None,
                EnginePhase::Transitioning => self.queue_terminal(RunTerminal::Failed {
                    error: Error::new(
                        ErrorKind::Internal,
                        "tool loop reached an invalid engine phase",
                    ),
                    partial: None,
                    report: Box::new(self.report.clone()),
                }),
            }
        }
    }

    async fn establish_model_stream(&mut self, first: bool) -> Result<ModelStepState, Error> {
        let mut request = self.request.clone();
        request.messages = self.report.messages().to_vec();
        request.tools = self.visible_tools.specs().to_vec();
        ModelStepState::establish(ModelStepContext {
            runtime: &self.runtime,
            model: self.model.as_ref(),
            step_options: &self.step_options,
            request,
            call_options: self.call_options.clone(),
            cancellation: self.cancellation.clone(),
            total_deadline: self.total_deadline,
            model_step_timeout: self.budget.timeouts().model_step(),
            first_chunk_timeout: self.budget.timeouts().first_chunk(),
            inter_chunk_timeout: self.budget.timeouts().inter_chunk(),
            provider_deferred: self
                .report
                .provider_deferred_ledger()
                .begin_step(self.step, &self.target),
            first,
        })
        .await
    }

    async fn establish_later_step(&mut self) {
        let selected = match self.select_next_model() {
            Ok(selected) => selected,
            Err(error) => {
                self.queue_terminal(RunTerminal::Failed {
                    error,
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
                return;
            }
        };
        match self.prepare_next_model(selected) {
            Ok(true) => {}
            Ok(false) => return,
            Err(error) => {
                self.queue_terminal(RunTerminal::Failed {
                    error,
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
                return;
            }
        }
        if let Err(error) = self.charge_model_step() {
            self.queue_terminal(RunTerminal::BudgetExceeded {
                error,
                report: Box::new(self.report.clone()),
            });
            return;
        }
        match self.establish_model_stream(false).await {
            Ok(stream) => {
                self.pending.push_back(RunEvent::StepStarted {
                    index: self.step,
                    target: self.target.clone(),
                });
                self.phase = EnginePhase::Streaming(Box::new(stream));
            }
            Err(error) => self.queue_handshake_failure(error),
        }
    }

    fn select_next_model(&self) -> Result<SelectedStepModel, Error> {
        let previous_step = self.report.steps().last().ok_or_else(|| {
            Error::new(
                ErrorKind::Internal,
                "model selection requires a completed previous step",
            )
        })?;
        select_step_model(
            self.model_selector.as_deref(),
            Arc::clone(&self.model),
            self.step,
            &self.target,
            previous_step,
            &self.report,
        )
    }

    fn prepare_next_model(&mut self, selected: SelectedStepModel) -> Result<bool, Error> {
        let mut request = self.request.clone();
        request.messages = self.report.messages().to_vec();
        request.tools = self.visible_tools.specs().to_vec();
        match prepare_selected_step_model(
            selected,
            request,
            self.step,
            &self.target,
            self.projection_policy,
        ) {
            PreparedStepModel::Ready(ready) => {
                let crate::selection::PreparedStepModelReady {
                    model,
                    target,
                    request,
                    transition,
                } = *ready;
                self.model = model;
                self.target = target;
                self.report.replace_messages(request.messages.clone());
                self.request = request;
                if let Some(transition) = transition {
                    self.report.model_transitions_mut().push(transition.clone());
                    self.pending.push_back(RunEvent::ModelTransition {
                        transition: Box::new(transition),
                    });
                }
                Ok(true)
            }
            PreparedStepModel::Rejected { transition } => {
                let transition = *transition;
                self.report.model_transitions_mut().push(transition.clone());
                self.pending.push_back(RunEvent::ModelTransition {
                    transition: Box::new(transition.clone()),
                });
                self.queue_terminal(RunTerminal::HistoryProjectionRejected {
                    transition: Box::new(transition),
                    report: Box::new(self.report.clone()),
                });
                Ok(false)
            }
        }
    }

    fn queue_handshake_failure(&mut self, error: Error) {
        match error.kind() {
            ErrorKind::Cancelled => self.queue_terminal(RunTerminal::Cancelled {
                reason: "tool loop cancelled during model handshake".to_string(),
                partial: None,
                report: Box::new(self.report.clone()),
            }),
            ErrorKind::Timeout => {
                let kind = if Instant::now() >= self.total_deadline {
                    RunTimeoutKind::Total
                } else {
                    RunTimeoutKind::ModelStep
                };
                self.queue_terminal(RunTerminal::TimedOut {
                    kind,
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
            }
            _ => self.queue_terminal(RunTerminal::Failed {
                error,
                partial: None,
                report: Box::new(self.report.clone()),
            }),
        }
    }

    async fn poll_model_stream(&mut self, state: ModelStepState) {
        match state.poll().await {
            ModelStepPoll::Event { event, state } => {
                self.phase = EnginePhase::Streaming(Box::new(state));
                self.pending.push_back(RunEvent::Model {
                    step: self.step,
                    event,
                });
            }
            ModelStepPoll::Completed {
                response,
                usage,
                provider_deferred,
            } => {
                if let Err(error) = self.settle_model_usage(usage) {
                    self.queue_terminal(RunTerminal::BudgetExceeded {
                        error,
                        report: Box::new(self.report.clone()),
                    });
                } else {
                    self.prepare_completed_response(response, provider_deferred)
                        .await;
                }
            }
            ModelStepPoll::Failed {
                error,
                partial,
                usage,
                timeout,
            } => {
                if let Err(error) = self.settle_model_usage(usage) {
                    self.queue_terminal(RunTerminal::BudgetExceeded {
                        error,
                        report: Box::new(self.report.clone()),
                    });
                } else if error.kind() == ErrorKind::Timeout {
                    if let Some(kind) = timeout {
                        self.queue_terminal(RunTerminal::TimedOut {
                            kind,
                            partial,
                            report: Box::new(self.report.clone()),
                        });
                    } else {
                        self.queue_terminal(RunTerminal::Failed {
                            error,
                            partial,
                            report: Box::new(self.report.clone()),
                        });
                    }
                } else {
                    self.queue_terminal(RunTerminal::Failed {
                        error,
                        partial,
                        report: Box::new(self.report.clone()),
                    });
                }
            }
            ModelStepPoll::Cancelled {
                reason,
                partial,
                usage,
            } => {
                if let Err(error) = self.settle_model_usage(usage) {
                    self.queue_terminal(RunTerminal::BudgetExceeded {
                        error,
                        report: Box::new(self.report.clone()),
                    });
                } else {
                    self.queue_terminal(RunTerminal::Cancelled {
                        reason,
                        partial,
                        report: Box::new(self.report.clone()),
                    });
                }
            }
        }
    }

    async fn prepare_completed_response(
        &mut self,
        response: LanguageResponse,
        provider_deferred: ProviderDeferredStep,
    ) {
        let provider_commit =
            match provider_deferred.finish_completed(self.report.provider_deferred_ledger()) {
                Ok(commit) => commit,
                Err(error) => {
                    self.queue_terminal(RunTerminal::Failed {
                        error: Error::new(
                            ErrorKind::Protocol,
                            "provider-deferred state could not be committed",
                        )
                        .with_source(error),
                        partial: None,
                        report: Box::new(self.report.clone()),
                    });
                    return;
                }
            };
        let plan = match plan_completed_step(
            CompletedStepContext {
                step: self.step,
                target: &self.target,
                tool_handling: self.tool_handling,
                tools: &self.tools,
                approval_decider: &self.approval_decider,
                cancellation: &self.cancellation,
                deadline: self.total_deadline,
                budget_limits: &self.budget,
                current_budget: self.report.budget(),
                outcome_policy: self.outcome_policy,
            },
            response,
            provider_commit,
        )
        .await
        {
            Ok(plan) => plan,
            Err(CompletedStepPlanningError::Budget(error)) => {
                self.queue_terminal(RunTerminal::BudgetExceeded {
                    error,
                    report: Box::new(self.report.clone()),
                });
                return;
            }
            Err(CompletedStepPlanningError::Failed(error)) => {
                self.queue_terminal(RunTerminal::Failed {
                    error,
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
                return;
            }
            Err(CompletedStepPlanningError::TimedOut(kind)) => {
                self.queue_terminal(RunTerminal::TimedOut {
                    kind,
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
                return;
            }
            Err(CompletedStepPlanningError::Cancelled) => {
                self.queue_terminal(RunTerminal::Cancelled {
                    reason: "tool loop cancelled during approval decision".to_string(),
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
                return;
            }
        };
        let CompletedStepPlan {
            response,
            assistant_message,
            budget,
            provider_ledger,
            provider_pending_count,
            requests,
            immediate_results,
            pending_approvals,
            events,
            stop,
        } = plan;

        *self.report.budget_mut() = budget;
        self.report
            .replace_provider_deferred_ledger(provider_ledger);
        if let Some(message) = assistant_message {
            self.report.messages_mut().push(message);
        }
        self.pending.extend(events);

        if let Some((call_id, outcome)) = stop {
            self.finish_step(
                response,
                immediate_results
                    .into_iter()
                    .map(|result| result.result)
                    .collect(),
            );
            self.queue_terminal(RunTerminal::Stopped {
                reason: RunStopReason::ToolOutcome { call_id, outcome },
                report: Box::new(self.report.clone()),
            });
            return;
        }

        if requests.is_empty() && pending_approvals.is_empty() {
            let continued = !immediate_results.is_empty();
            let tool_results = immediate_results
                .into_iter()
                .map(|result| result.result)
                .collect::<Vec<_>>();
            if provider_pending_count > 0 {
                self.append_tool_results_history(&tool_results);
                self.queue_terminal(RunTerminal::Suspended {
                    reason: SuspensionReason::AwaitingProvider {
                        pending: provider_pending_count,
                    },
                    report: Box::new(self.report.clone()),
                });
                return;
            }
            self.finish_step(response, tool_results);
            if continued {
                self.phase = EnginePhase::ReadyForModel;
            } else {
                self.queue_terminal(RunTerminal::Completed {
                    report: Box::new(self.report.clone()),
                });
            }
        } else if requests.is_empty() {
            let call_ids = pending_approvals
                .iter()
                .map(|approval| approval.request.call_id().to_string())
                .collect();
            self.finish_step(
                response,
                immediate_results
                    .into_iter()
                    .map(|result| result.result)
                    .collect(),
            );
            self.queue_terminal(RunTerminal::Suspended {
                reason: SuspensionReason::AwaitingApproval { call_ids },
                report: Box::new(self.report.clone()),
            });
        } else {
            self.phase = EnginePhase::Tools(Box::new(PendingToolPhase {
                response,
                requests,
                results: immediate_results,
                pending_approvals,
                provider_pending_count,
            }));
        }
    }

    async fn execute_prepared_step(&mut self, prepared: PendingToolPhase) {
        let PendingToolPhase {
            response,
            requests,
            results,
            pending_approvals,
            provider_pending_count,
        } = prepared;
        let ToolDispatchOutcome {
            results,
            completed,
            pending_approvals,
            stop,
        } = dispatch_tools(
            ToolDispatchContext {
                report: &mut self.report,
                budget_limits: &self.budget,
                cancellation: &self.cancellation,
                total_deadline: self.total_deadline,
                outcome_policy: self.outcome_policy,
                delegation: &self.delegation,
            },
            requests,
            results,
            pending_approvals,
        )
        .await;
        for result in completed {
            self.pending.push_back(RunEvent::ToolCompleted {
                step: self.step,
                ordinal: result.ordinal,
                result: result.result.clone(),
            });
        }
        if stop.is_none() && !pending_approvals.is_empty() {
            let call_ids = pending_approvals
                .iter()
                .map(|approval| approval.request.call_id().to_string())
                .collect();
            self.finish_step(
                response,
                results.into_iter().map(|result| result.result).collect(),
            );
            self.queue_terminal(RunTerminal::Suspended {
                reason: SuspensionReason::AwaitingApproval { call_ids },
                report: Box::new(self.report.clone()),
            });
            return;
        }

        let tool_results = results
            .iter()
            .map(|result| result.result.clone())
            .collect::<Vec<_>>();
        if stop.is_none() && provider_pending_count > 0 {
            self.append_tool_results_history(&tool_results);
            self.queue_terminal(RunTerminal::Suspended {
                reason: SuspensionReason::AwaitingProvider {
                    pending: provider_pending_count,
                },
                report: Box::new(self.report.clone()),
            });
            return;
        }
        self.finish_step(response, tool_results);

        match stop {
            None => self.phase = EnginePhase::ReadyForModel,
            Some(ExecutionStop::Policy { call_id, outcome }) => {
                self.queue_terminal(RunTerminal::Stopped {
                    reason: RunStopReason::ToolOutcome { call_id, outcome },
                    report: Box::new(self.report.clone()),
                });
            }
            Some(ExecutionStop::Budget(error)) => {
                self.queue_terminal(RunTerminal::BudgetExceeded {
                    error,
                    report: Box::new(self.report.clone()),
                });
            }
            Some(ExecutionStop::TimedOut(kind)) => {
                self.queue_terminal(RunTerminal::TimedOut {
                    kind,
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
            }
            Some(ExecutionStop::Cancelled) => {
                self.queue_terminal(RunTerminal::Cancelled {
                    reason: "tool loop cancelled during tool execution".to_string(),
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
            }
            Some(ExecutionStop::Indeterminate(effect)) => {
                self.queue_terminal(RunTerminal::Indeterminate {
                    effect,
                    report: Box::new(self.report.clone()),
                });
            }
            Some(ExecutionStop::Failed(error)) => {
                self.queue_terminal(RunTerminal::Failed {
                    error,
                    partial: None,
                    report: Box::new(self.report.clone()),
                });
            }
        }
    }

    fn settle_model_usage(&mut self, usage: Usage) -> Result<(), crate::BudgetError> {
        self.report.accumulate_usage(&usage);
        self.report.budget_mut().charge_usage(&usage, &self.budget)
    }

    fn charge_model_step(&mut self) -> Result<(), crate::BudgetError> {
        self.delegation.budget.charge_step()?;
        self.report.budget_mut().charge_model_step(&self.budget)
    }

    fn finish_step(&mut self, response: LanguageResponse, results: Vec<ToolResult>) {
        self.append_tool_results_history(&results);
        let record = StepRecord::new(self.step, self.target.clone(), response, results);
        self.report.steps_mut().push(record.clone());
        self.pending.push_back(RunEvent::StepFinished {
            record: Box::new(record),
        });
    }

    fn append_tool_results_history(&mut self, results: &[ToolResult]) {
        if !results.is_empty() {
            self.report.messages_mut().push(Message::new(
                MessageRole::Tool,
                results
                    .iter()
                    .cloned()
                    .map(ContentPart::ToolResult)
                    .map(MessagePart::from),
            ));
        }
    }

    fn queue_terminal(&mut self, mut terminal: RunTerminal) {
        if matches!(self.phase, EnginePhase::Terminal) {
            return;
        }
        while self.report.budget().pending_approvals() > 0 {
            self.report.budget_mut().release_pending_approval();
        }
        let current_report = Box::new(self.report.clone());
        match &mut terminal {
            RunTerminal::Completed { report }
            | RunTerminal::Stopped { report, .. }
            | RunTerminal::Suspended { report, .. }
            | RunTerminal::BudgetExceeded { report, .. }
            | RunTerminal::TimedOut { report, .. }
            | RunTerminal::Indeterminate { report, .. }
            | RunTerminal::HistoryProjectionRejected { report, .. }
            | RunTerminal::Failed { report, .. }
            | RunTerminal::Cancelled { report, .. } => *report = current_report,
            RunTerminal::ResumeConflict { .. } => {}
        }
        self.phase = EnginePhase::Terminal;
        self.pending.push_back(RunEvent::Terminal(terminal));
    }
}

struct PendingToolPhase {
    response: LanguageResponse,
    requests: Vec<IndexedAuthorizedCall>,
    results: Vec<IndexedResult>,
    pending_approvals: Vec<PendingApprovalCall>,
    provider_pending_count: usize,
}

enum WaitResult<T> {
    Ready(T),
    TimedOut(RunTimeoutKind),
    Cancelled,
}

async fn wait_for<F, T>(
    future: F,
    cancellation: &Cancellation,
    deadline: Instant,
    timeout_kind: RunTimeoutKind,
) -> WaitResult<T>
where
    F: Future<Output = T>,
{
    tokio::select! {
        biased;
        _ = cancellation.cancelled() => WaitResult::Cancelled,
        _ = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => {
            WaitResult::TimedOut(timeout_kind)
        }
        output = future => WaitResult::Ready(output),
    }
}

fn visible_catalog_error(error: VisibleToolCatalogError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "model-visible tool catalog is incompatible with trusted local bindings",
    )
    .with_source(error)
}

fn budget_start_error(error: crate::BudgetError) -> Error {
    Error::new(
        ErrorKind::LimitExceeded,
        "tool loop could not reserve its first model step",
    )
    .with_source(error)
}

fn checked_deadline(now: Instant, duration: std::time::Duration) -> Instant {
    now.checked_add(duration).unwrap_or(now)
}

fn classify_deadline(
    total_deadline: Instant,
    local_deadline: Instant,
    local_kind: RunTimeoutKind,
) -> (Instant, RunTimeoutKind) {
    if total_deadline <= local_deadline {
        (total_deadline, RunTimeoutKind::Total)
    } else {
        (local_deadline, local_kind)
    }
}
