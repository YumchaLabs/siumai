//! In-memory tool scheduling and attempt settlement for one engine step.

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::time::Instant;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use siumai_core::{Cancellation, ToolOutcome, ToolResult};
use tracing::Instrument;

use crate::sdk::Callbacks;
use crate::tool::{
    AuthorizedToolCall, Delegation, EffectCertainty, ToolConcurrency, ToolEffect,
    ToolExecutionError, ToolExecutionRequest,
};
use crate::{
    BudgetLedger, IndeterminateEffect, RunBudget, RunEvent, RunStopReason, RunTimeoutKind,
    ToolEndEvent, ToolOutcomeAction, ToolOutcomePolicy, ToolStartEvent,
};

use super::completed_step::charge_result;
use super::{Events, Halt, WaitResult, checked_deadline, classify_deadline, wait_for};

type BoxToolFuture = Pin<Box<dyn Future<Output = ToolAttempt> + Send + 'static>>;

pub(super) struct IndexedAuthorizedCall {
    pub(super) ordinal: usize,
    pub(super) call: AuthorizedToolCall,
}

#[derive(Clone)]
pub(super) struct IndexedResult {
    pub(super) ordinal: usize,
    pub(super) result: ToolResult,
}

pub(super) struct ToolDispatchContext<'a> {
    pub(super) budget: &'a mut BudgetLedger,
    pub(super) budget_limits: &'a RunBudget,
    pub(super) cancellation: &'a Cancellation,
    pub(super) total_deadline: Instant,
    pub(super) outcome_policy: ToolOutcomePolicy,
    pub(super) delegation: &'a Delegation,
    pub(super) callbacks: &'a Callbacks,
    pub(super) events: &'a Events,
    pub(super) step: u32,
}

pub(super) async fn dispatch_tools(
    mut context: ToolDispatchContext<'_>,
    requests: Vec<IndexedAuthorizedCall>,
    results: &mut Vec<IndexedResult>,
) -> Option<Halt> {
    context.execute_requests(requests, results).await
}

impl ToolDispatchContext<'_> {
    async fn execute_requests(
        &mut self,
        requests: Vec<IndexedAuthorizedCall>,
        results: &mut Vec<IndexedResult>,
    ) -> Option<Halt> {
        let mut queue = VecDeque::from(requests);

        while let Some(front) = queue.front() {
            if is_parallel_safe(front.call.request()) {
                let mut batch = Vec::new();
                while queue
                    .front()
                    .is_some_and(|request| is_parallel_safe(request.call.request()))
                {
                    if let Some(request) = queue.pop_front() {
                        batch.push(request);
                    }
                }
                if let Some(stop) = self.execute_parallel_batch(batch, results).await {
                    return Some(stop);
                }
            } else if let Some(request) = queue.pop_front() {
                if let Some(stop) = self.pre_dispatch_stop() {
                    return Some(stop);
                }
                let attempt = self.attempt_context().run(request).await;
                let progress = self.process_attempt(attempt).await;
                results.extend(progress.results);
                if let Some(stop) = progress.stop {
                    return Some(stop);
                }
            }
        }

        None
    }

    async fn execute_parallel_batch(
        &mut self,
        requests: Vec<IndexedAuthorizedCall>,
        results: &mut Vec<IndexedResult>,
    ) -> Option<Halt> {
        let mut pending = VecDeque::from(requests);
        let mut active = FuturesUnordered::<BoxToolFuture>::new();
        let mut active_by_binding = BTreeMap::<String, usize>::new();
        let batch_cancellation = self.cancellation.child();
        let mut policy_stop: Option<(usize, Halt)> = None;
        let mut fatal_stop: Option<Halt> = None;
        let max_concurrent = self.budget_limits.max_concurrent_tools();

        loop {
            while fatal_stop.is_none() && policy_stop.is_none() && active.len() < max_concurrent {
                if let Some(stop) = self.pre_dispatch_stop() {
                    fatal_stop = Some(stop);
                    batch_cancellation.cancel();
                    break;
                }
                let eligible = pending.iter().position(|candidate| {
                    let key = binding_key(candidate.call.request());
                    let active_count = active_by_binding.get(&key).copied().unwrap_or(0);
                    active_count < binding_parallel_limit(candidate.call.request())
                });
                let Some(position) = eligible else {
                    break;
                };
                let Some(request) = pending.remove(position) else {
                    break;
                };
                let key = binding_key(request.call.request());
                *active_by_binding.entry(key).or_default() += 1;
                let mut context = self.attempt_context();
                context.cancellation = batch_cancellation.clone();
                active.push(Box::pin(context.run(request)));
            }

            if active.is_empty() {
                break;
            }
            let Some(attempt) = active.next().await else {
                break;
            };
            let key = binding_key(&attempt.request);
            if let Some(count) = active_by_binding.get_mut(&key) {
                *count = count.saturating_sub(1);
            }
            let progress = self.process_attempt(attempt).await;
            let ordinal = progress
                .results
                .first()
                .map_or(usize::MAX, |result| result.ordinal);
            results.extend(progress.results);
            if let Some(stop) = progress.stop {
                match stop {
                    Halt::Stop(ref reason)
                        if matches!(reason.as_ref(), RunStopReason::ToolOutcome { .. }) =>
                    {
                        let replace = policy_stop
                            .as_ref()
                            .is_none_or(|(current, _)| ordinal < *current);
                        if replace {
                            policy_stop = Some((ordinal, stop));
                        }
                    }
                    terminal => {
                        if fatal_stop.as_ref().is_none_or(|current| {
                            !current.is_indeterminate() && terminal.is_indeterminate()
                        }) {
                            fatal_stop = Some(terminal);
                        }
                        batch_cancellation.cancel();
                    }
                }
            }
        }

        fatal_stop.or_else(|| policy_stop.map(|(_, stop)| stop))
    }

    fn attempt_context(&self) -> ToolAttemptContext {
        ToolAttemptContext {
            cancellation: self.cancellation.clone(),
            total_deadline: self.total_deadline,
            tool_timeout: self.budget_limits.timeouts().tool(),
            delegation: self.delegation.clone(),
            callbacks: self.callbacks.clone(),
            events: self.events.clone(),
            step: self.step,
        }
    }

    async fn process_attempt(&mut self, attempt: ToolAttempt) -> ExecutionProgress {
        let call = attempt.request.call();
        let ordinal = attempt.ordinal;
        let result = self.measure_attempt(&attempt.request, attempt.outcome);
        let error_kind = result.as_ref().err().map(Halt::kind);
        if let Some(hook) = &self.callbacks.tool_end {
            hook(&ToolEndEvent {
                step: self.step,
                ordinal,
                call,
                result: result.as_ref().ok(),
                error_kind,
            });
        }
        let result = match result {
            Ok(result) => result,
            Err(stop) => {
                self.events
                    .emit(RunEvent::ToolFailed {
                        step: self.step,
                        ordinal,
                        call_id: call.id().to_owned(),
                        kind: stop.kind(),
                    })
                    .await;
                return ExecutionProgress::stopped(stop);
            }
        };
        self.events
            .emit(RunEvent::ToolCompleted {
                step: self.step,
                ordinal,
                result: result.clone(),
            })
            .await;
        let stop =
            (self.outcome_policy.action(&result.outcome) == ToolOutcomeAction::Stop).then(|| {
                RunStopReason::ToolOutcome {
                    call_id: result.call_id.clone(),
                    outcome: result.outcome.clone(),
                }
                .into()
            });
        ExecutionProgress {
            results: vec![IndexedResult { ordinal, result }],
            stop,
        }
    }

    fn measure_attempt(
        &mut self,
        request: &ToolExecutionRequest,
        outcome: ToolAttemptOutcome,
    ) -> Result<ToolResult, Halt> {
        let effect = |reason: &str| IndeterminateEffect {
            call_id: request.call_id().to_owned(),
            binding_fingerprint: request.binding_identity().fingerprint.clone(),
            reason: reason.to_owned(),
        };
        let result = match outcome {
            ToolAttemptOutcome::Completed(Ok(result)) => result,
            ToolAttemptOutcome::Completed(Err(ToolExecutionError::IndeterminateDelegation {
                source,
                ..
            })) => {
                return Err(Halt::indeterminate(source.into_effect()));
            }
            ToolAttemptOutcome::Completed(Err(error)) => {
                let error = match error.into_fatal() {
                    Ok(fatal) => return Err(fatal.into()),
                    Err(error) => error,
                };
                if error.effect_certainty() == EffectCertainty::Indeterminate
                    && request.effect() == ToolEffect::SideEffecting
                {
                    return Err(Halt::indeterminate(effect(
                        "tool effect is indeterminate after executor failure",
                    )));
                }
                ToolResult {
                    call_id: request.call_id().to_owned(),
                    name: request.name().to_owned(),
                    outcome: execution_error_outcome(error),
                }
            }
            ToolAttemptOutcome::Stopped(stop) => return Err(stop),
        };
        if let Err(halt) = charge_result(self.budget, self.budget_limits, &result) {
            return Err(if request.effect() == ToolEffect::SideEffecting {
                Halt::indeterminate(effect("tool result could not be recorded within budget"))
            } else {
                halt
            });
        }
        Ok(result)
    }

    fn pre_dispatch_stop(&self) -> Option<Halt> {
        if self.cancellation.is_cancelled() {
            Some(Halt::cancelled())
        } else if Instant::now() >= self.total_deadline {
            Some(Halt::timeout(RunTimeoutKind::Total, None))
        } else {
            None
        }
    }
}

struct ToolAttempt {
    ordinal: usize,
    request: ToolExecutionRequest,
    outcome: ToolAttemptOutcome,
}

enum ToolAttemptOutcome {
    Completed(Result<ToolResult, ToolExecutionError>),
    Stopped(Halt),
}

struct ExecutionProgress {
    results: Vec<IndexedResult>,
    stop: Option<Halt>,
}

impl ExecutionProgress {
    fn stopped(stop: Halt) -> Self {
        Self {
            results: Vec::new(),
            stop: Some(stop),
        }
    }
}

struct ToolAttemptContext {
    cancellation: Cancellation,
    total_deadline: Instant,
    tool_timeout: std::time::Duration,
    delegation: Delegation,
    callbacks: Callbacks,
    events: Events,
    step: u32,
}

impl ToolAttemptContext {
    async fn run(self, request: IndexedAuthorizedCall) -> ToolAttempt {
        let (deadline, kind) = classify_deadline(
            self.total_deadline,
            checked_deadline(Instant::now(), self.tool_timeout),
            RunTimeoutKind::Tool,
        );
        let IndexedAuthorizedCall { ordinal, mut call } = request;
        let request = call.request().clone();
        let tool_span = tracing::info_span!(
            "siumai.agent.tool",
            step = self.step,
            tool.name = %request.name(),
            tool.call_id_present = !request.call_id().is_empty(),
            status = tracing::field::Empty,
        );
        if let Some(hook) = &self.callbacks.tool_start {
            hook(&ToolStartEvent {
                step: self.step,
                ordinal,
                call: request.call(),
            });
        }
        self.events
            .emit(RunEvent::ToolStarted {
                step: self.step,
                ordinal,
                call: request.call().clone(),
            })
            .await;
        if let Events::Live(sender) = &self.events {
            call = call.with_progress_sender(sender.clone());
        }
        let dispatch = self
            .delegation
            .start_attempt(&request, Some(deadline), None);
        let outcome = match wait_for(
            call.dispatch(&self.cancellation, &self.delegation, &dispatch)
                .instrument(tool_span.clone()),
            &self.cancellation,
            deadline,
            kind,
        )
        .await
        {
            WaitResult::Ready(result) => ToolAttemptOutcome::Completed(result),
            WaitResult::TimedOut(kind) => ToolAttemptOutcome::Stopped(
                dispatch
                    .interrupt("tool execution timed out after dispatch")
                    .map_or_else(|| Halt::timeout(kind, None), Halt::indeterminate),
            ),
            WaitResult::Cancelled => ToolAttemptOutcome::Stopped(
                dispatch
                    .interrupt("tool execution was cancelled after dispatch")
                    .map_or_else(Halt::cancelled, Halt::indeterminate),
            ),
        };
        let status = match &outcome {
            ToolAttemptOutcome::Completed(Ok(result)) => match &result.outcome {
                ToolOutcome::Success { .. } => "success",
                ToolOutcome::Parts { .. } => "parts",
                ToolOutcome::Denied { .. } => "denied",
                ToolOutcome::ExecutionFailed { .. } => "execution_failed",
                ToolOutcome::Cancelled { .. } => "cancelled",
                _ => "other",
            },
            ToolAttemptOutcome::Completed(Err(_)) => "failed",
            ToolAttemptOutcome::Stopped(_) => "stopped",
        };
        tool_span.record("status", status);
        self.delegation.finish_attempt(&dispatch);
        ToolAttempt {
            ordinal,
            request,
            outcome,
        }
    }
}

fn is_parallel_safe(request: &ToolExecutionRequest) -> bool {
    request.effect() == ToolEffect::ReadOnly
        && matches!(request.concurrency(), ToolConcurrency::SafeParallel { .. })
}

fn binding_key(request: &ToolExecutionRequest) -> String {
    request.binding_identity().fingerprint.clone()
}

fn binding_parallel_limit(request: &ToolExecutionRequest) -> usize {
    match request.concurrency() {
        ToolConcurrency::Sequential => 1,
        ToolConcurrency::SafeParallel { max_in_flight } => max_in_flight.get(),
    }
}

pub(crate) fn execution_error_outcome(error: ToolExecutionError) -> ToolOutcome {
    match error {
        ToolExecutionError::ExecutorFailed {
            message, retryable, ..
        } => ToolOutcome::ExecutionFailed {
            message,
            retryable,
            details: None,
        },
        ToolExecutionError::InvalidArguments { message, .. } => ToolOutcome::ExecutionFailed {
            message,
            retryable: false,
            details: None,
        },
        other => ToolOutcome::ExecutionFailed {
            message: other.to_string(),
            retryable: false,
            details: None,
        },
    }
}
