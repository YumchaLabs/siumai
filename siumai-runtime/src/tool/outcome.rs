use serde::{Deserialize, Serialize};
use siumai_core::ToolOutcome;

/// Runtime action after a known non-success tool outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolOutcomeAction {
    Continue,
    Stop,
}

/// Explicit continuation policy for known tool outcomes.
///
/// Success and recoverable failure continue by default. Denial and cancellation stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutcomePolicy {
    denied: ToolOutcomeAction,
    execution_failed: ToolOutcomeAction,
    cancelled: ToolOutcomeAction,
}

impl ToolOutcomePolicy {
    pub fn with_denied(mut self, action: ToolOutcomeAction) -> Self {
        self.denied = action;
        self
    }

    pub fn with_execution_failed(mut self, action: ToolOutcomeAction) -> Self {
        self.execution_failed = action;
        self
    }

    pub fn with_cancelled(mut self, action: ToolOutcomeAction) -> Self {
        self.cancelled = action;
        self
    }

    pub fn action(&self, outcome: &ToolOutcome) -> ToolOutcomeAction {
        match outcome {
            ToolOutcome::Success { .. } => ToolOutcomeAction::Continue,
            ToolOutcome::Denied { .. } => self.denied,
            ToolOutcome::ExecutionFailed { .. } => self.execution_failed,
            ToolOutcome::Cancelled { .. } => self.cancelled,
            _ => ToolOutcomeAction::Stop,
        }
    }
}

impl Default for ToolOutcomePolicy {
    fn default() -> Self {
        Self {
            denied: ToolOutcomeAction::Stop,
            execution_failed: ToolOutcomeAction::Continue,
            cancelled: ToolOutcomeAction::Stop,
        }
    }
}

pub(crate) fn tool_result_bytes(
    result: &siumai_core::ToolResult,
) -> Result<usize, serde_json::Error> {
    // Count bytes without allocating a second copy of the result.
    struct ByteCount(usize);
    impl std::io::Write for ByteCount {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len())
                .ok_or_else(|| std::io::Error::other("tool result byte count overflow"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = ByteCount(0);
    serde_json::to_writer(&mut count, result)?;
    Ok(count.0)
}
