//! Single-use approval state and decisions supplied by the host.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::time::Instant;

use siumai_core::{Error, LanguageResponse, StructuredOutputSpec, ToolOutcome, ToolResult};

use crate::tool::{ApprovalDecision, ApprovalRequest};
use crate::{
    OutputMode, ResumedStepProgress, RunBudget, RunEvent, RunOutcome, RunReport, RunStream,
};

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
                    progress: None,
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

    pub(crate) fn set_progress(&mut self, progress: ResumedStepProgress) {
        self.continuation.state.progress = Some(progress);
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
    progress: Option<ResumedStepProgress>,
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

    /// Check for exactly one final decision per pending call without consuming this continuation.
    pub fn validate_decisions(
        &self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<(), Error> {
        self.validate_decision_map(decisions).map(|_| ())
    }

    fn validate_decision_map(
        &self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<BTreeMap<String, ApprovalDecision>, Error> {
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
        Ok(by_id)
    }

    fn prepare_resume(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<PreparedResume<T>, (Self, Error)> {
        let decisions = match self.validate_decision_map(decisions) {
            Ok(decisions) => decisions,
            Err(error) => return Err((self, error)),
        };
        let SuspendedState {
            engine,
            step,
            progress,
            ..
        } = *self.state;
        Ok(PreparedResume {
            engine,
            stage: Stage::Resume { step, decisions },
            progress,
        })
    }
}

struct PreparedResume<T> {
    engine: RunEngine<T>,
    stage: Stage,
    progress: Option<ResumedStepProgress>,
}

impl<T: Send + 'static> ApprovalContinuation<T> {
    pub async fn resume(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<RunOutcome<T>, Error> {
        self.try_resume(decisions)
            .await
            .map_err(|(_, error)| error)?
    }

    /// Return the intact continuation on invalid input. Once accepted, execution
    /// consumes it permanently, including when the inner result is an error.
    pub async fn try_resume(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<Result<RunOutcome<T>, Error>, (Self, Error)> {
        let PreparedResume {
            mut engine, stage, ..
        } = self.prepare_resume(decisions)?;
        engine.mode = RunMode::Generate;
        Ok(engine.drive(Ok(stage)).await)
    }

    pub fn resume_stream(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<RunStream<T>, Error> {
        self.try_resume_stream(decisions)
            .map_err(|(_, error)| error)
    }

    /// Return the intact continuation on invalid decisions. The returned stream
    /// owns execution and reports all subsequent failures.
    pub fn try_resume_stream(
        self,
        decisions: impl IntoIterator<Item = (impl AsRef<str>, ApprovalDecision)>,
    ) -> Result<RunStream<T>, (Self, Error)> {
        let PreparedResume {
            engine,
            stage,
            progress,
        } = self.prepare_resume(decisions)?;
        Ok(engine.into_stream(Ok(stage), VecDeque::new(), progress))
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
