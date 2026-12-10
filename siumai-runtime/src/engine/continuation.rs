//! Single-use approval state and decisions supplied by the host.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::time::Instant;

use siumai_core::{Error, LanguageResponse, StructuredOutputSpec, ToolOutcome, ToolResult};

use crate::tool::{ApprovalDecision, ApprovalRequest};
use crate::{OutputMode, RunBudget, RunEvent, RunOutcome, RunReport, RunStream};

use super::completed_step::ToolPlan;
use super::tool_dispatch::IndexedAuthorizedCall;
use super::{Halt, PendingStep, RunEngine, RunMode, Stage};

/// A run paused for a trusted host decision. Its pending tools have not been dispatched.
///
/// Resume with one decision per pending call ID. The suspension is consumed to prevent
/// dispatching the same frozen tool work twice.
pub struct ApprovalSuspension<T = String> {
    continuation: ApprovalContinuation<T>,
}

impl<T> fmt::Debug for ApprovalSuspension<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("ApprovalSuspension")
            .field(&self.continuation)
            .finish()
    }
}

impl<T> ApprovalSuspension<T> {
    pub(super) fn new(engine: RunEngine<T>, step: Box<PendingStep>) -> Self {
        let requests = step
            .tools
            .pending
            .iter()
            .map(|pending| pending.request.clone())
            .collect();
        Self {
            continuation: ApprovalContinuation {
                state: Box::new(SuspendedState {
                    engine,
                    step,
                    requests,
                    step_emitted_text_bytes: 0,
                }),
            },
        }
    }

    pub fn pending_requests(&self) -> &[ApprovalRequest] {
        self.continuation.pending_requests()
    }
    pub fn report(&self) -> &RunReport {
        self.continuation.report()
    }
    pub fn continuation(&self) -> &ApprovalContinuation<T> {
        &self.continuation
    }
    pub fn into_continuation(self) -> ApprovalContinuation<T> {
        self.continuation
    }

    pub(crate) fn set_step_emitted_text_bytes(&mut self, bytes: usize) {
        self.continuation.state.step_emitted_text_bytes = bytes;
    }
}

impl<T: Send + 'static> ApprovalSuspension<T> {
    pub async fn resume(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<RunOutcome<T>, Error> {
        self.continuation.resume(decisions).await
    }

    pub fn resume_stream(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<RunStream<T>, Error> {
        self.continuation.resume_stream(decisions)
    }
}

/// Frozen, in-memory execution state at an approval boundary.
///
/// This holds the original tool revisions, model response and configuration, transcript,
/// structured output contract, and consumed budget. The original total deadline remains in effect
/// while awaiting approval. The host supplies decisions directly and owns any external persistence.
pub struct ApprovalContinuation<T = String> {
    state: Box<SuspendedState<T>>,
}

struct SuspendedState<T> {
    engine: RunEngine<T>,
    step: Box<PendingStep>,
    requests: Vec<ApprovalRequest>,
    step_emitted_text_bytes: usize,
}

impl<T> fmt::Debug for ApprovalContinuation<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ApprovalContinuation")
            .field("step", &self.state.step.model.index)
            .field("pending_count", &self.state.requests.len())
            .finish_non_exhaustive()
    }
}

impl<T> ApprovalContinuation<T> {
    pub fn pending_requests(&self) -> &[ApprovalRequest] {
        &self.state.requests
    }
    pub fn report(&self) -> &RunReport {
        &self.state.engine.report
    }
    pub fn step_response(&self) -> &LanguageResponse {
        &self.state.step.model.response
    }
    pub fn budget(&self) -> &RunBudget {
        &self.state.engine.config.budget
    }
    pub fn remaining_steps(&self) -> u32 {
        self.state.engine.delegation.budget.remaining_steps()
    }
    pub fn deadline(&self) -> Instant {
        self.state.engine.deadline
    }
    pub fn output_mode(&self) -> OutputMode {
        self.state.engine.output.mode()
    }
    pub fn output_schema(&self) -> Option<&StructuredOutputSpec> {
        self.state.engine.output.spec()
    }

    fn prepare_resume(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<(RunEngine<T>, Stage, usize), Error> {
        let mut by_id = BTreeMap::new();
        for (id, decision) in decisions {
            let id = id.as_ref();
            if !self
                .pending_requests()
                .iter()
                .any(|request| request.call_id() == id)
            {
                return Err(Error::invalid_input(
                    "approval decision refers to an unknown pending call",
                ));
            }
            if decision == ApprovalDecision::AwaitExternal
                || by_id.insert(id.to_owned(), decision).is_some()
            {
                return Err(Error::invalid_input(
                    "expected exactly one final approval decision for each call",
                ));
            }
        }
        if by_id.len() != self.pending_requests().len() {
            return Err(Error::invalid_input(
                "one or more pending calls are missing an approval decision",
            ));
        }
        let SuspendedState {
            engine,
            step,
            step_emitted_text_bytes,
            ..
        } = *self.state;
        Ok((
            engine,
            Stage::Resume {
                step,
                decisions: by_id,
            },
            step_emitted_text_bytes,
        ))
    }
}

impl<T: Send + 'static> ApprovalContinuation<T> {
    pub async fn resume(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<RunOutcome<T>, Error> {
        let (mut engine, stage, _) = self.prepare_resume(decisions)?;
        engine.mode = RunMode::Generate;
        engine.drive(Ok(stage)).await
    }

    pub fn resume_stream(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<RunStream<T>, Error> {
        let (engine, stage, step_emitted_text_bytes) = self.prepare_resume(decisions)?;
        Ok(engine.into_stream(Ok(stage), VecDeque::new(), step_emitted_text_bytes))
    }
}

impl<T> RunEngine<T> {
    pub(super) async fn apply_approvals(
        &mut self,
        tools: &mut ToolPlan,
        mut decisions: BTreeMap<String, ApprovalDecision>,
        step: u32,
    ) -> Result<(), Halt> {
        let pending = std::mem::take(&mut tools.pending);
        for _ in &pending {
            self.report.budget.release_pending_approval();
        }
        self.check_active()?;
        let mut budget = self.report.budget.clone();
        let mut events = Vec::new();
        for approval in pending {
            let id = approval.request.call_id();
            let ordinal = approval.request.ordinal();
            let decision = decisions
                .remove(id)
                .ok_or_else(|| Error::invalid_input("missing approval decision"))?;
            events.push(RunEvent::ApprovalDecided {
                call_id: id.to_owned(),
                approved: decision == ApprovalDecision::Approve,
            });
            match decision {
                ApprovalDecision::Approve => tools.authorized.push(IndexedAuthorizedCall {
                    ordinal,
                    call: approval.validated.authorize_host_auto_approved(),
                }),
                ApprovalDecision::Deny(denial) => {
                    let result = ToolResult {
                        call_id: id.to_owned(),
                        name: approval.request.call().name().to_owned(),
                        outcome: ToolOutcome::Denied {
                            reason: denial.reason().to_owned(),
                        },
                    };
                    self.plan_result(tools, &mut budget, ordinal, result, step, &mut events)?;
                }
                ApprovalDecision::AwaitExternal => {
                    return Err(Error::invalid_input("expected a final approval decision").into());
                }
            }
        }
        self.report.budget = budget;
        tools.authorized.sort_unstable_by_key(|call| call.ordinal);
        for event in events {
            self.events.emit(event).await;
        }
        Ok(())
    }
}
