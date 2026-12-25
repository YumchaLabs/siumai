//! Validated limits and accounting for one high-level run.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use siumai_core::{Usage, UsageValue};
use thiserror::Error;

const MAX_DELEGATION_DEPTH: u8 = 8;

/// A step budget for a run and all its descendants. Siblings share the same ancestor limits.
#[derive(Clone)]
pub(crate) struct DelegationBudget(Arc<DelegationScope>);

struct DelegationScope {
    parent: Option<DelegationBudget>,
    depth: u8,
    max_steps: u32,
    remaining: Mutex<u32>,
}

impl DelegationBudget {
    pub(crate) fn root(max_steps: u32, steps_used: u32) -> Self {
        Self(Arc::new(DelegationScope {
            parent: None,
            depth: 0,
            max_steps,
            remaining: Mutex::new(max_steps.saturating_sub(steps_used)),
        }))
    }

    pub(crate) fn child(&self, max_steps: u32) -> Option<Self> {
        (self.0.depth < MAX_DELEGATION_DEPTH).then(|| {
            Self(Arc::new(DelegationScope {
                parent: Some(self.clone()),
                depth: self.0.depth + 1,
                max_steps,
                remaining: Mutex::new(max_steps),
            }))
        })
    }

    pub(crate) fn remaining_steps(&self) -> u32 {
        let remaining = *self
            .0
            .remaining
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.0
            .parent
            .as_ref()
            .map_or(remaining, |parent| remaining.min(parent.remaining_steps()))
    }

    pub(crate) fn charge_step(&self) -> Result<(), BudgetError> {
        // Lock only from the current run toward the root. Charge each ancestor exactly once
        // and leave every counter unchanged if any limit is exhausted.
        let mut remaining = self
            .0
            .remaining
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if *remaining == 0 {
            let maximum = u64::from(self.0.max_steps);
            return Err(BudgetError::Exceeded {
                kind: BudgetKind::ModelSteps,
                actual: maximum + 1,
                maximum,
            });
        }
        if let Some(parent) = &self.0.parent {
            parent.charge_step()?;
        }
        *remaining -= 1;
        Ok(())
    }
}

/// The bounded resource that stopped a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BudgetKind {
    ModelSteps,
    ToolCalls,
    ArgumentBytesPerCall,
    ArgumentBytesTotal,
    ResultBytesPerCall,
    ResultBytesTotal,
    StructuredOutputBytes,
    PendingApprovals,
    KnownTokens,
    KnownCostMicrounits,
}

/// Invalid budget configuration or an exhausted run limit.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum BudgetError {
    #[error("run budget field `{field}` must be greater than zero")]
    InvalidZero { field: &'static str },
    #[error("run budget exceeded {kind:?}: actual {actual}, maximum {maximum}")]
    Exceeded {
        kind: BudgetKind,
        actual: u64,
        maximum: u64,
    },
    #[error("run budget accounting overflowed for {kind:?}")]
    Overflow { kind: BudgetKind },
}

/// Timeout classes owned by the high-level runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunTimeouts {
    total: Duration,
    model_step: Duration,
    first_chunk: Duration,
    inter_chunk: Duration,
    tool: Duration,
}

impl RunTimeouts {
    pub fn new(
        total: Duration,
        model_step: Duration,
        first_chunk: Duration,
        inter_chunk: Duration,
        tool: Duration,
    ) -> Result<Self, BudgetError> {
        validate_duration("total_timeout", total)?;
        validate_duration("model_step_timeout", model_step)?;
        validate_duration("first_chunk_timeout", first_chunk)?;
        validate_duration("inter_chunk_timeout", inter_chunk)?;
        validate_duration("tool_timeout", tool)?;
        Ok(Self {
            total,
            model_step,
            first_chunk,
            inter_chunk,
            tool,
        })
    }

    pub fn total(self) -> Duration {
        self.total
    }

    pub fn model_step(self) -> Duration {
        self.model_step
    }

    pub fn first_chunk(self) -> Duration {
        self.first_chunk
    }

    pub fn inter_chunk(self) -> Duration {
        self.inter_chunk
    }

    pub fn tool(self) -> Duration {
        self.tool
    }
}

impl Default for RunTimeouts {
    fn default() -> Self {
        Self {
            total: Duration::from_secs(10 * 60),
            model_step: Duration::from_secs(2 * 60),
            first_chunk: Duration::from_secs(30),
            inter_chunk: Duration::from_secs(60),
            tool: Duration::from_secs(2 * 60),
        }
    }
}

/// Immutable limits for one run, including repair steps and approval continuations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunBudget {
    max_steps: u32,
    max_tool_calls: u32,
    max_concurrent_tools: usize,
    max_argument_bytes_per_call: usize,
    max_argument_bytes_total: usize,
    max_result_bytes_per_call: usize,
    max_result_bytes_total: usize,
    max_pending_approvals: u32,
    max_structured_output_bytes: usize,
    max_known_tokens: Option<u64>,
    max_known_cost_microunits: Option<u64>,
    timeouts: RunTimeouts,
}

impl RunBudget {
    pub fn builder() -> RunBudgetBuilder {
        RunBudgetBuilder::default()
    }

    pub fn max_steps(&self) -> u32 {
        self.max_steps
    }

    pub fn max_tool_calls(&self) -> u32 {
        self.max_tool_calls
    }

    pub fn max_concurrent_tools(&self) -> usize {
        self.max_concurrent_tools
    }

    pub fn max_argument_bytes_per_call(&self) -> usize {
        self.max_argument_bytes_per_call
    }

    pub fn max_argument_bytes_total(&self) -> usize {
        self.max_argument_bytes_total
    }

    pub fn max_result_bytes_per_call(&self) -> usize {
        self.max_result_bytes_per_call
    }

    pub fn max_result_bytes_total(&self) -> usize {
        self.max_result_bytes_total
    }

    pub fn max_pending_approvals(&self) -> u32 {
        self.max_pending_approvals
    }

    /// Maximum bytes of candidate structured output retained for each model step.
    pub fn max_structured_output_bytes(&self) -> usize {
        self.max_structured_output_bytes
    }

    pub(crate) fn set_max_steps(&mut self, value: u32) {
        self.max_steps = value;
    }

    pub fn max_known_tokens(&self) -> Option<u64> {
        self.max_known_tokens
    }

    pub fn max_known_cost_microunits(&self) -> Option<u64> {
        self.max_known_cost_microunits
    }

    pub fn timeouts(&self) -> RunTimeouts {
        self.timeouts
    }

    pub fn ledger(&self) -> BudgetLedger {
        BudgetLedger::default()
    }

    /// Select the earliest total deadline without extending a caller deadline.
    ///
    /// An unrepresentable total duration does not constrain a caller deadline. Without one,
    /// it uses a representable far-future deadline.
    pub fn deadline_from(&self, now: Instant, caller_deadline: Option<Instant>) -> Instant {
        let mut duration = self.timeouts.total;
        if let Some(budget_deadline) = now.checked_add(duration) {
            return caller_deadline
                .map_or(budget_deadline, |deadline| deadline.min(budget_deadline));
        }
        if let Some(deadline) = caller_deadline {
            return deadline;
        }
        loop {
            duration /= 2;
            if let Some(deadline) = now.checked_add(duration) {
                return deadline;
            }
        }
    }
}

impl Default for RunBudget {
    fn default() -> Self {
        RunBudgetBuilder::default().budget
    }
}

/// Mutable construction for [`RunBudget`].
#[derive(Debug, Clone)]
pub struct RunBudgetBuilder {
    budget: RunBudget,
}

impl Default for RunBudgetBuilder {
    fn default() -> Self {
        Self {
            budget: RunBudget {
                max_steps: 16,
                max_tool_calls: 64,
                max_concurrent_tools: 4,
                max_argument_bytes_per_call: 256 * 1024,
                max_argument_bytes_total: 2 * 1024 * 1024,
                max_result_bytes_per_call: 1024 * 1024,
                max_result_bytes_total: 8 * 1024 * 1024,
                max_pending_approvals: 32,
                max_structured_output_bytes: crate::DEFAULT_MAX_PARTIAL_JSON_BYTES,
                max_known_tokens: None,
                max_known_cost_microunits: None,
                timeouts: RunTimeouts::default(),
            },
        }
    }
}

impl RunBudgetBuilder {
    pub fn max_steps(mut self, value: u32) -> Self {
        self.budget.max_steps = value;
        self
    }

    pub fn max_tool_calls(mut self, value: u32) -> Self {
        self.budget.max_tool_calls = value;
        self
    }

    pub fn max_concurrent_tools(mut self, value: usize) -> Self {
        self.budget.max_concurrent_tools = value;
        self
    }

    pub fn max_argument_bytes(mut self, per_call: usize, total: usize) -> Self {
        self.budget.max_argument_bytes_per_call = per_call;
        self.budget.max_argument_bytes_total = total;
        self
    }

    pub fn max_result_bytes(mut self, per_call: usize, total: usize) -> Self {
        self.budget.max_result_bytes_per_call = per_call;
        self.budget.max_result_bytes_total = total;
        self
    }

    pub fn max_pending_approvals(mut self, value: u32) -> Self {
        self.budget.max_pending_approvals = value;
        self
    }

    pub fn max_structured_output_bytes(mut self, value: usize) -> Self {
        self.budget.max_structured_output_bytes = value;
        self
    }

    /// Limit known total tokens across all model attempts, including input and output.
    /// Reaching this limit prevents another call and permits the current call to finish.
    pub fn max_known_total_tokens(self, maximum: u64) -> Self {
        self.max_tokens(maximum)
    }

    /// Set the run-wide limit on reported total tokens. See [`Self::max_known_total_tokens`].
    pub fn max_tokens(self, value: u64) -> Self {
        self.max_known_tokens(Some(value))
    }

    pub fn max_known_tokens(mut self, value: Option<u64>) -> Self {
        self.budget.max_known_tokens = value;
        self
    }

    pub fn max_known_cost_microunits(mut self, value: Option<u64>) -> Self {
        self.budget.max_known_cost_microunits = value;
        self
    }

    pub fn timeouts(mut self, value: RunTimeouts) -> Self {
        self.budget.timeouts = value;
        self
    }

    pub fn build(self) -> Result<RunBudget, BudgetError> {
        validate_nonzero("max_steps", self.budget.max_steps as u64)?;
        validate_nonzero("max_tool_calls", self.budget.max_tool_calls as u64)?;
        validate_nonzero(
            "max_concurrent_tools",
            self.budget.max_concurrent_tools as u64,
        )?;
        validate_nonzero(
            "max_argument_bytes_per_call",
            self.budget.max_argument_bytes_per_call as u64,
        )?;
        validate_nonzero(
            "max_argument_bytes_total",
            self.budget.max_argument_bytes_total as u64,
        )?;
        validate_nonzero(
            "max_result_bytes_per_call",
            self.budget.max_result_bytes_per_call as u64,
        )?;
        validate_nonzero(
            "max_result_bytes_total",
            self.budget.max_result_bytes_total as u64,
        )?;
        validate_nonzero(
            "max_pending_approvals",
            self.budget.max_pending_approvals as u64,
        )?;
        validate_duration("total_timeout", self.budget.timeouts.total)?;
        validate_duration("model_step_timeout", self.budget.timeouts.model_step)?;
        validate_duration("first_chunk_timeout", self.budget.timeouts.first_chunk)?;
        validate_duration("inter_chunk_timeout", self.budget.timeouts.inter_chunk)?;
        validate_duration("tool_timeout", self.budget.timeouts.tool)?;
        Ok(self.budget)
    }
}

/// Serializable resource consumption recorded in a run snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetLedger {
    model_steps: u32,
    tool_calls: u32,
    argument_bytes: u64,
    result_bytes: u64,
    pending_approvals: u32,
    known_tokens: u64,
    usage_steps_with_unknown_tokens: u32,
    known_cost_microunits: u64,
}

impl BudgetLedger {
    /// Reject a new model call once known usage has reached a configured limit.
    pub fn check_before_model_step(&self, budget: &RunBudget) -> Result<(), BudgetError> {
        for (kind, actual, limit) in [
            (
                BudgetKind::KnownTokens,
                self.known_tokens,
                budget.max_known_tokens,
            ),
            (
                BudgetKind::KnownCostMicrounits,
                self.known_cost_microunits,
                budget.max_known_cost_microunits,
            ),
        ] {
            if let Some(maximum) = limit
                && actual >= maximum
            {
                return Err(BudgetError::Exceeded {
                    kind,
                    actual,
                    maximum,
                });
            }
        }
        Ok(())
    }

    pub fn model_steps(&self) -> u32 {
        self.model_steps
    }

    pub fn tool_calls(&self) -> u32 {
        self.tool_calls
    }

    pub fn argument_bytes(&self) -> u64 {
        self.argument_bytes
    }

    pub fn result_bytes(&self) -> u64 {
        self.result_bytes
    }

    pub fn pending_approvals(&self) -> u32 {
        self.pending_approvals
    }

    pub fn known_tokens(&self) -> u64 {
        self.known_tokens
    }

    pub fn usage_steps_with_unknown_tokens(&self) -> u32 {
        self.usage_steps_with_unknown_tokens
    }

    pub fn known_cost_microunits(&self) -> u64 {
        self.known_cost_microunits
    }

    pub fn charge_model_step(&mut self, budget: &RunBudget) -> Result<(), BudgetError> {
        let next = checked_increment(self.model_steps, BudgetKind::ModelSteps)?;
        enforce(BudgetKind::ModelSteps, next as u64, budget.max_steps as u64)?;
        self.model_steps = next;
        Ok(())
    }

    pub fn charge_tool_call(
        &mut self,
        argument_bytes: usize,
        budget: &RunBudget,
    ) -> Result<(), BudgetError> {
        enforce(
            BudgetKind::ArgumentBytesPerCall,
            usize_to_u64(argument_bytes, BudgetKind::ArgumentBytesPerCall)?,
            usize_to_u64(
                budget.max_argument_bytes_per_call,
                BudgetKind::ArgumentBytesPerCall,
            )?,
        )?;
        let next_calls = checked_increment(self.tool_calls, BudgetKind::ToolCalls)?;
        enforce(
            BudgetKind::ToolCalls,
            next_calls as u64,
            budget.max_tool_calls as u64,
        )?;
        let next_argument_bytes = checked_add(
            self.argument_bytes,
            usize_to_u64(argument_bytes, BudgetKind::ArgumentBytesTotal)?,
            BudgetKind::ArgumentBytesTotal,
        )?;
        enforce(
            BudgetKind::ArgumentBytesTotal,
            next_argument_bytes,
            usize_to_u64(
                budget.max_argument_bytes_total,
                BudgetKind::ArgumentBytesTotal,
            )?,
        )?;
        self.tool_calls = next_calls;
        self.argument_bytes = next_argument_bytes;
        Ok(())
    }

    /// Adjust argument byte accounting for an already-charged tool call whose arguments
    /// were replaced by a repair hook without double-charging `BudgetKind::ToolCalls`.
    pub(crate) fn adjust_tool_call_bytes(
        &mut self,
        original_bytes: usize,
        repaired_bytes: usize,
        budget: &RunBudget,
    ) -> Result<(), BudgetError> {
        enforce(
            BudgetKind::ArgumentBytesPerCall,
            usize_to_u64(repaired_bytes, BudgetKind::ArgumentBytesPerCall)?,
            usize_to_u64(
                budget.max_argument_bytes_per_call,
                BudgetKind::ArgumentBytesPerCall,
            )?,
        )?;
        if repaired_bytes > original_bytes {
            let delta = repaired_bytes - original_bytes;
            let next_argument_bytes = checked_add(
                self.argument_bytes,
                usize_to_u64(delta, BudgetKind::ArgumentBytesTotal)?,
                BudgetKind::ArgumentBytesTotal,
            )?;
            enforce(
                BudgetKind::ArgumentBytesTotal,
                next_argument_bytes,
                usize_to_u64(
                    budget.max_argument_bytes_total,
                    BudgetKind::ArgumentBytesTotal,
                )?,
            )?;
            self.argument_bytes = next_argument_bytes;
        }
        Ok(())
    }

    pub fn charge_tool_result(
        &mut self,
        result_bytes: usize,
        budget: &RunBudget,
    ) -> Result<(), BudgetError> {
        enforce(
            BudgetKind::ResultBytesPerCall,
            usize_to_u64(result_bytes, BudgetKind::ResultBytesPerCall)?,
            usize_to_u64(
                budget.max_result_bytes_per_call,
                BudgetKind::ResultBytesPerCall,
            )?,
        )?;
        let next = checked_add(
            self.result_bytes,
            usize_to_u64(result_bytes, BudgetKind::ResultBytesTotal)?,
            BudgetKind::ResultBytesTotal,
        )?;
        enforce(
            BudgetKind::ResultBytesTotal,
            next,
            usize_to_u64(budget.max_result_bytes_total, BudgetKind::ResultBytesTotal)?,
        )?;
        self.result_bytes = next;
        Ok(())
    }

    pub fn reserve_pending_approval(&mut self, budget: &RunBudget) -> Result<(), BudgetError> {
        let next = checked_increment(self.pending_approvals, BudgetKind::PendingApprovals)?;
        enforce(
            BudgetKind::PendingApprovals,
            next as u64,
            budget.max_pending_approvals as u64,
        )?;
        self.pending_approvals = next;
        Ok(())
    }

    pub fn release_pending_approval(&mut self) {
        self.pending_approvals = self.pending_approvals.saturating_sub(1);
    }

    pub fn charge_usage(&mut self, usage: &Usage, budget: &RunBudget) -> Result<(), BudgetError> {
        match usage.total_tokens {
            UsageValue::Known(tokens) => {
                let next = checked_add(self.known_tokens, tokens, BudgetKind::KnownTokens)?;
                if let Some(maximum) = budget.max_known_tokens {
                    enforce(BudgetKind::KnownTokens, next, maximum)?;
                }
                self.known_tokens = next;
            }
            UsageValue::Unknown => {
                let next = checked_increment(
                    self.usage_steps_with_unknown_tokens,
                    BudgetKind::KnownTokens,
                )?;
                self.usage_steps_with_unknown_tokens = next;
            }
        }
        Ok(())
    }

    /// Charge host-calculated cost to this ledger. The run engine has no provider
    /// pricing tables and never calls this method automatically. Hosts can maintain
    /// a ledger with their own rates or enforce cost quotas externally before calls.
    pub fn charge_known_cost(
        &mut self,
        microunits: u64,
        budget: &RunBudget,
    ) -> Result<(), BudgetError> {
        let next = checked_add(
            self.known_cost_microunits,
            microunits,
            BudgetKind::KnownCostMicrounits,
        )?;
        if let Some(maximum) = budget.max_known_cost_microunits {
            enforce(BudgetKind::KnownCostMicrounits, next, maximum)?;
        }
        self.known_cost_microunits = next;
        Ok(())
    }
}

fn validate_nonzero(field: &'static str, value: u64) -> Result<(), BudgetError> {
    if value == 0 {
        Err(BudgetError::InvalidZero { field })
    } else {
        Ok(())
    }
}

fn validate_duration(field: &'static str, value: Duration) -> Result<(), BudgetError> {
    if value.is_zero() {
        Err(BudgetError::InvalidZero { field })
    } else {
        Ok(())
    }
}

fn enforce(kind: BudgetKind, actual: u64, maximum: u64) -> Result<(), BudgetError> {
    if actual > maximum {
        Err(BudgetError::Exceeded {
            kind,
            actual,
            maximum,
        })
    } else {
        Ok(())
    }
}

fn checked_increment(value: u32, kind: BudgetKind) -> Result<u32, BudgetError> {
    value.checked_add(1).ok_or(BudgetError::Overflow { kind })
}

fn checked_add(left: u64, right: u64, kind: BudgetKind) -> Result<u64, BudgetError> {
    left.checked_add(right)
        .ok_or(BudgetError::Overflow { kind })
}

fn usize_to_u64(value: usize, kind: BudgetKind) -> Result<u64, BudgetError> {
    u64::try_from(value).map_err(|_| BudgetError::Overflow { kind })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_are_checked_before_accounting_can_continue() {
        let budget = RunBudget::builder()
            .max_steps(1)
            .max_tool_calls(1)
            .max_argument_bytes(4, 4)
            .max_result_bytes(4, 4)
            .build()
            .unwrap();
        let mut ledger = budget.ledger();

        ledger.charge_model_step(&budget).unwrap();
        assert!(matches!(
            ledger.charge_model_step(&budget),
            Err(BudgetError::Exceeded {
                kind: BudgetKind::ModelSteps,
                ..
            })
        ));
        ledger.charge_tool_call(4, &budget).unwrap();
        assert!(matches!(
            ledger.charge_tool_result(5, &budget),
            Err(BudgetError::Exceeded {
                kind: BudgetKind::ResultBytesPerCall,
                ..
            })
        ));
    }

    #[test]
    fn unknown_usage_is_not_invented_as_zero() {
        let budget = RunBudget::builder()
            .max_known_tokens(Some(4))
            .build()
            .unwrap();
        let mut ledger = budget.ledger();

        ledger.charge_usage(&Usage::default(), &budget).unwrap();
        assert_eq!(ledger.known_tokens(), 0);
        assert_eq!(ledger.usage_steps_with_unknown_tokens(), 1);

        let usage = Usage::default().with_total_tokens(5_u64);
        assert!(matches!(
            ledger.charge_usage(&usage, &budget),
            Err(BudgetError::Exceeded {
                kind: BudgetKind::KnownTokens,
                ..
            })
        ));
    }

    #[test]
    fn caller_deadline_is_never_extended() {
        let budget = RunBudget::default();
        let now = Instant::now();
        let caller = now + Duration::from_secs(1);
        assert_eq!(budget.deadline_from(now, Some(caller)), caller);
    }

    #[test]
    fn overflowing_total_timeout_preserves_caller_deadline_or_remains_far_in_future() {
        let timeouts = RunTimeouts::new(
            Duration::MAX,
            Duration::from_secs(1),
            Duration::from_secs(1),
            Duration::from_secs(1),
            Duration::from_secs(1),
        )
        .unwrap();
        let budget = RunBudget::builder().timeouts(timeouts).build().unwrap();
        let now = Instant::now();
        let caller = now + Duration::from_secs(1);
        assert_eq!(budget.deadline_from(now, Some(caller)), caller);
        assert!(budget.deadline_from(now, None) > caller);
    }

    #[test]
    fn timeout_matrix_rejects_zero_durations_at_construction() {
        let error = RunTimeouts::new(
            Duration::from_secs(1),
            Duration::from_secs(1),
            Duration::ZERO,
            Duration::from_secs(1),
            Duration::from_secs(1),
        )
        .unwrap_err();

        assert_eq!(
            error,
            BudgetError::InvalidZero {
                field: "first_chunk_timeout"
            }
        );
    }

    #[test]
    fn adjust_tool_call_bytes_charges_delta_without_double_counting_tool_calls() {
        let budget = RunBudget::builder()
            .max_tool_calls(1)
            .max_argument_bytes(16, 16)
            .build()
            .unwrap();
        let mut ledger = BudgetLedger::default();
        ledger.charge_tool_call(6, &budget).unwrap();
        // Repairing arguments from 6 bytes to 12 bytes must not consume a second tool call slot.
        ledger.adjust_tool_call_bytes(6, 12, &budget).unwrap();
        assert_eq!(ledger.tool_calls, 1);
        assert_eq!(ledger.argument_bytes, 12);
        // Exceeding the per-call/total byte ceiling still fails cleanly.
        assert!(matches!(
            ledger.adjust_tool_call_bytes(12, 20, &budget),
            Err(BudgetError::Exceeded {
                kind: BudgetKind::ArgumentBytesPerCall,
                ..
            })
        ));
    }
}
