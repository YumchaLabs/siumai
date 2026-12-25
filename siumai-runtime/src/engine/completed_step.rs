//! Freeze the local work in an authoritative model response before dispatching any of it.

use siumai_core::{
    ContentPart, Error, ExecutionOwner, LanguageResponse, ToolCall, ToolOutcome, ToolResult,
};

use crate::tool::{
    ApprovalDecision, ApprovalPolicy, ApprovalRequest, InvalidArgumentsPolicy, ToolExecutionError,
    ToolSet, ValidatedToolCall,
};
use crate::typed_tool::sanitize_argument_diagnostic;
use crate::{
    BudgetLedger, RunBudget, RunEvent, RunStopReason, RunTimeoutKind, ToolCallRepairContext,
    ToolCallRepairFailureKind, ToolOutcomeAction,
};

use super::tool_dispatch::{IndexedAuthorizedCall, IndexedResult, execution_error_outcome};
use super::{Halt, RunEngine, WaitResult, wait_for};

pub(super) struct PendingApproval {
    pub(super) request: ApprovalRequest,
    pub(super) validated: ValidatedToolCall,
}

#[derive(Default)]
pub(super) struct ToolPlan {
    pub(super) authorized: Vec<IndexedAuthorizedCall>,
    pub(super) results: Vec<IndexedResult>,
    pub(super) pending: Vec<PendingApproval>,
    pub(super) stop: Option<RunStopReason>,
}

impl<T> RunEngine<T> {
    pub(super) async fn plan_tools(
        &mut self,
        response: &mut LanguageResponse,
        tools: &ToolSet,
        step: u32,
    ) -> Result<ToolPlan, Halt> {
        let mut plan = ToolPlan::default();
        let mut budget = self.report.budget.clone();
        let mut validated = Vec::new();
        let mut events = Vec::new();
        let mut repaired_calls: Vec<(usize, ToolCall)> = Vec::new();

        let local_calls: Vec<(usize, usize, ToolCall)> = response
            .content()
            .iter()
            .enumerate()
            .filter_map(|(content_idx, part)| match part {
                ContentPart::ToolCall(call) if call.owner() == &ExecutionOwner::Local => {
                    Some((content_idx, call.clone()))
                }
                _ => None,
            })
            .enumerate()
            .map(|(ordinal, (content_idx, call))| (ordinal, content_idx, call))
            .collect();

        for (ordinal, content_idx, call) in local_calls {
            if !self.local_call_ids.insert(call.id().to_owned()) {
                return Err(Error::protocol_violation(
                    "duplicate local tool call identifier in run",
                )
                .into());
            }
            if tools.get(call.name()).is_none() && self.tools.get(call.name()).is_some() {
                return Err(
                    Error::tool("model called a local tool outside the active catalog").into(),
                );
            }
            budget.charge_tool_call(call.input().encoded_json_bytes(), &self.config.budget)?;

            let initial = match tools.resolve(call.clone()) {
                Ok(request) => request.into_validated(),
                Err(error) => Err(error),
            };
            let initial_error = match initial {
                Ok(request) => {
                    validated.push((ordinal, request));
                    continue;
                }
                Err(error) => error,
            };

            let failure_kind = match &initial_error {
                ToolExecutionError::UnknownLocalTool { .. } => {
                    Some(ToolCallRepairFailureKind::UnknownTool)
                }
                ToolExecutionError::InvalidArguments { .. } => {
                    Some(ToolCallRepairFailureKind::InvalidArguments)
                }
                _ => None,
            };

            if let Some(failure_kind) = failure_kind
                && let Some(repaired) = self
                    .try_repair_tool_call(
                        step,
                        &call,
                        failure_kind,
                        &initial_error,
                        tools,
                        &mut budget,
                    )
                    .await?
            {
                let repaired_call = repaired.request().call().clone();
                repaired_calls.push((content_idx, repaired_call));
                validated.push((ordinal, repaired));
                continue;
            }

            match initial_error {
                error @ ToolExecutionError::UnknownLocalTool { .. } => {
                    let result = ToolResult {
                        call_id: call.id().to_owned(),
                        name: call.name().to_owned(),
                        outcome: execution_error_outcome(error),
                    };
                    if plan.stop.is_none() {
                        self.plan_result(
                            &mut plan,
                            &mut budget,
                            ordinal,
                            result,
                            step,
                            &mut events,
                        )?;
                    }
                }
                error @ ToolExecutionError::InvalidArguments { .. } => {
                    if self.config.tool_outcome_policy.invalid_arguments()
                        == InvalidArgumentsPolicy::Fatal
                    {
                        return Err(invalid_tool_work(error).into());
                    }
                    let message = sanitized_invalid_arguments_message(&error);
                    let result = ToolResult {
                        call_id: call.id().to_owned(),
                        name: call.name().to_owned(),
                        outcome: ToolOutcome::ExecutionFailed {
                            message,
                            retryable: false,
                            details: None,
                        },
                    };
                    if plan.stop.is_none() {
                        self.plan_result(
                            &mut plan,
                            &mut budget,
                            ordinal,
                            result,
                            step,
                            &mut events,
                        )?;
                    }
                }
                error => return Err(invalid_tool_work(error).into()),
            }
        }

        if !repaired_calls.is_empty() {
            let mut content = response.content().to_vec();
            for (content_idx, repaired_call) in repaired_calls {
                content[content_idx] = ContentPart::ToolCall(repaired_call);
            }
            *response = response
                .clone()
                .with_content(content)
                .map_err(invalid_tool_work)?;
        }

        if plan.stop.is_none() {
            for (ordinal, validated) in validated {
                let call = validated.request();
                events.push(RunEvent::ToolPrepared {
                    step,
                    ordinal,
                    call: call.call().clone(),
                });
                if call.approval_policy() == ApprovalPolicy::NotRequired {
                    let call = validated
                        .authorize_not_required()
                        .map_err(invalid_tool_work)?;
                    plan.authorized
                        .push(IndexedAuthorizedCall { ordinal, call });
                    continue;
                }
                let descriptor = response
                    .executed_descriptor()
                    .unwrap_or_else(|| self.model.descriptor())
                    .clone();
                let request = ApprovalRequest::from_frozen(
                    step,
                    ordinal,
                    descriptor,
                    response.executed_route().cloned(),
                    call,
                );
                for event in events.drain(..) {
                    self.events.emit(event).await;
                }
                self.events
                    .emit(RunEvent::ApprovalRequested {
                        request: Box::new(request.clone()),
                    })
                    .await;
                match wait_for(
                    self.config.approval_decider.decide(&request),
                    &self.cancellation,
                    self.deadline,
                    RunTimeoutKind::Total,
                )
                .await
                {
                    WaitResult::Ready(Ok(ApprovalDecision::Approve)) => {
                        events.push(RunEvent::ApprovalDecided {
                            call_id: call.call_id().to_owned(),
                            approved: true,
                        });
                        plan.authorized.push(IndexedAuthorizedCall {
                            ordinal,
                            call: validated.authorize_host_auto_approved(),
                        });
                    }
                    WaitResult::Ready(Ok(ApprovalDecision::Deny(denial))) => {
                        events.push(RunEvent::ApprovalDecided {
                            call_id: call.call_id().to_owned(),
                            approved: false,
                        });
                        let result = ToolResult {
                            call_id: call.call_id().to_owned(),
                            name: call.name().to_owned(),
                            outcome: ToolOutcome::Denied {
                                reason: denial.reason().to_owned(),
                            },
                        };
                        self.plan_result(
                            &mut plan,
                            &mut budget,
                            ordinal,
                            result,
                            step,
                            &mut events,
                        )?;
                        if plan.stop.is_some() {
                            break;
                        }
                    }
                    WaitResult::Ready(Ok(ApprovalDecision::AwaitExternal)) => {
                        budget.reserve_pending_approval(&self.config.budget)?;
                        plan.pending.push(PendingApproval { request, validated });
                    }
                    WaitResult::Ready(Err(error)) => {
                        return Err(Error::configuration("host approval decision failed")
                            .with_source(error)
                            .into());
                    }
                    WaitResult::TimedOut(kind) => return Err(Halt::timeout(kind, None)),
                    WaitResult::Cancelled => return Err(Halt::cancelled()),
                }
            }
        }
        self.report.budget = budget;
        for event in events {
            self.events.emit(event).await;
        }
        Ok(plan)
    }

    async fn try_repair_tool_call(
        &self,
        step: u32,
        original_call: &ToolCall,
        failure_kind: ToolCallRepairFailureKind,
        initial_error: &ToolExecutionError,
        tools: &ToolSet,
        budget: &mut BudgetLedger,
    ) -> Result<Option<ValidatedToolCall>, Halt> {
        let Some(hook) = &self.config.repair_tool_call else {
            return Ok(None);
        };
        let error_message = match initial_error {
            ToolExecutionError::InvalidArguments { .. } => {
                sanitized_invalid_arguments_message(initial_error)
            }
            ToolExecutionError::UnknownLocalTool { tool, .. } => {
                format!("unknown local tool `{tool}`")
            }
            _ => initial_error.to_string(),
        };
        let context = ToolCallRepairContext {
            step_index: step,
            call: original_call.clone(),
            failure_kind,
            error_message,
            available_tools: tools.specs().to_vec(),
            messages: self.report.messages.clone(),
            cancellation: self.cancellation.clone(),
        };
        let repaired = match wait_for(
            hook(context),
            &self.cancellation,
            self.deadline,
            RunTimeoutKind::Total,
        )
        .await
        {
            WaitResult::Ready(Some(repaired)) => repaired,
            WaitResult::Ready(None) => return Ok(None),
            WaitResult::TimedOut(kind) => return Err(Halt::timeout(kind, None)),
            WaitResult::Cancelled => return Err(Halt::cancelled()),
        };

        // Preserve call identity and active-catalog boundaries.
        if repaired.id() != original_call.id()
            || repaired.owner() != &ExecutionOwner::Local
            || (tools.get(repaired.name()).is_none() && self.tools.get(repaired.name()).is_some())
        {
            return Ok(None);
        }

        let repaired_bytes = repaired.input().encoded_json_bytes();
        let original_bytes = original_call.input().encoded_json_bytes();
        if repaired_bytes > original_bytes {
            let mut candidate_budget = budget.clone();
            candidate_budget
                .charge_tool_call(repaired_bytes - original_bytes, &self.config.budget)?;
            // Only replace the byte accounting if the repaired call actually validates.
            let Ok(request) = tools.resolve(repaired) else {
                return Ok(None);
            };
            let Ok(validated) = request.into_validated() else {
                return Ok(None);
            };
            *budget = candidate_budget;
            return Ok(Some(validated));
        }

        let Ok(request) = tools.resolve(repaired) else {
            return Ok(None);
        };
        let Ok(validated) = request.into_validated() else {
            return Ok(None);
        };
        Ok(Some(validated))
    }

    pub(super) fn plan_result(
        &self,
        plan: &mut ToolPlan,
        budget: &mut BudgetLedger,
        ordinal: usize,
        result: ToolResult,
        step: u32,
        events: &mut Vec<RunEvent>,
    ) -> Result<(), Halt> {
        charge_result(budget, &self.config.budget, &result)?;
        if plan.stop.is_none()
            && self.config.tool_outcome_policy.action(&result.outcome) == ToolOutcomeAction::Stop
        {
            plan.stop = Some(RunStopReason::ToolOutcome {
                call_id: result.call_id.clone(),
                outcome: result.outcome.clone(),
            });
        }
        events.push(RunEvent::ToolCompleted {
            step,
            ordinal,
            result: result.clone(),
        });
        plan.results.push(IndexedResult { ordinal, result });
        Ok(())
    }
}

fn sanitized_invalid_arguments_message(error: &ToolExecutionError) -> String {
    match error {
        ToolExecutionError::InvalidArguments { message, .. } => {
            sanitize_argument_diagnostic(message)
        }
        _ => "invalid tool arguments".to_owned(),
    }
}

fn invalid_tool_work(error: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::tool("completed model step contains invalid local tool work").with_source(error)
}

pub(super) fn charge_result(
    budget: &mut BudgetLedger,
    limits: &RunBudget,
    result: &ToolResult,
) -> Result<(), Halt> {
    let bytes = crate::tool::tool_result_bytes(result).map_err(|source| {
        Error::tool("tool result could not be measured for budget accounting").with_source(source)
    })?;
    budget.charge_tool_result(bytes, limits).map_err(Halt::from)
}
