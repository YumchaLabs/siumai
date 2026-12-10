//! Freeze the local work in an authoritative model response before dispatching any of it.

use std::collections::BTreeSet;

use siumai_core::{
    ContentPart, Error, ErrorKind, ExecutionOwner, LanguageResponse, ToolOutcome, ToolResult,
};

use crate::tool::{
    ApprovalDecision, ApprovalPolicy, ApprovalRequest, ToolExecutionError, ToolSet,
    ValidatedToolCall,
};
use crate::{BudgetLedger, RunBudget, RunEvent, RunStopReason, RunTimeoutKind, ToolOutcomeAction};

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
        response: &LanguageResponse,
        tools: &ToolSet,
        step: u32,
    ) -> Result<ToolPlan, Halt> {
        if let Some(allowed) = &self.config.allowed_route
            && response
                .executed_route()
                .is_some_and(|actual| actual != allowed)
        {
            return Err(Error::new(
                ErrorKind::Configuration,
                "model response executed on a route that is not authorized for local tools",
            )
            .into());
        }
        let mut plan = ToolPlan::default();
        let mut budget = self.report.budget.clone();
        let mut ids = BTreeSet::new();
        let mut validated = Vec::new();
        let mut events = Vec::new();

        for (ordinal, call) in response
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolCall(call) if call.owner() == &ExecutionOwner::Local => Some(call),
                _ => None,
            })
            .enumerate()
        {
            if !ids.insert(call.id()) {
                return Err(Error::protocol_violation(
                    "duplicate local tool call identifiers in model step",
                )
                .into());
            }
            if tools.get(call.name()).is_none() && self.tools.get(call.name()).is_some() {
                return Err(
                    Error::tool("model called a local tool outside the active catalog").into(),
                );
            }
            budget.charge_tool_call(call.input().encoded_json_bytes(), &self.config.budget)?;
            match tools.resolve(call.clone()) {
                Ok(request) => {
                    let request = request.into_validated().map_err(invalid_tool_work)?;
                    validated.push((ordinal, request));
                }
                Err(error @ ToolExecutionError::UnknownLocalTool { .. }) => {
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
                Err(error) => return Err(invalid_tool_work(error).into()),
            }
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
