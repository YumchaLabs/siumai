use serde::{Deserialize, Serialize};
use siumai_core::{MediaData, ToolOutcome, ToolResultPart};

/// Runtime action after a known non-success tool outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolOutcomeAction {
    Continue,
    Stop,
}

/// How the runtime handles invalid arguments on a known local tool call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum InvalidArgumentsPolicy {
    /// Convert argument validation errors into a sanitized recoverable
    /// [`ToolOutcome::ExecutionFailed`] so the model can self-correct on the next step.
    #[default]
    Recoverable,
    /// Terminate the run with a fatal tool error before executing any tools.
    Fatal,
}

/// Explicit continuation policy for known tool outcomes.
///
/// Success, multimodal parts, and recoverable failure continue by default.
/// Invalid arguments on a known local tool default to [`InvalidArgumentsPolicy::Recoverable`].
/// Denial and cancellation stop by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutcomePolicy {
    denied: ToolOutcomeAction,
    execution_failed: ToolOutcomeAction,
    cancelled: ToolOutcomeAction,
    #[serde(default)]
    invalid_arguments: InvalidArgumentsPolicy,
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

    pub fn with_invalid_arguments(mut self, policy: InvalidArgumentsPolicy) -> Self {
        self.invalid_arguments = policy;
        self
    }

    pub const fn invalid_arguments(&self) -> InvalidArgumentsPolicy {
        self.invalid_arguments
    }

    pub fn action(&self, outcome: &ToolOutcome) -> ToolOutcomeAction {
        match outcome {
            ToolOutcome::Success { .. } | ToolOutcome::Parts { .. } => ToolOutcomeAction::Continue,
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
            invalid_arguments: InvalidArgumentsPolicy::Recoverable,
        }
    }
}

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

pub(crate) fn tool_result_bytes(
    result: &siumai_core::ToolResult,
) -> Result<usize, serde_json::Error> {
    if let ToolOutcome::Parts { parts } = &result.outcome {
        let mut total = result
            .call_id
            .len()
            .checked_add(result.name.len())
            .ok_or_else(|| serde::ser::Error::custom("tool result byte count overflow"))?;
        for part in parts {
            let part_bytes = match part {
                ToolResultPart::Text { text } => text.len(),
                ToolResultPart::Media(media) => {
                    let data_bytes = match &media.data {
                        MediaData::Bytes(bytes) => bytes.len(),
                        MediaData::Url(url) => url.len(),
                        _ => 0,
                    };
                    let name_bytes = media.name.as_deref().map_or(0, str::len);
                    media
                        .media_type
                        .len()
                        .checked_add(data_bytes)
                        .and_then(|bytes| bytes.checked_add(name_bytes))
                        .ok_or_else(|| {
                            serde::ser::Error::custom("tool result byte count overflow")
                        })?
                }
                ToolResultPart::Json { value } => {
                    let mut count = ByteCount(0);
                    serde_json::to_writer(&mut count, value)?;
                    count.0
                }
                _ => {
                    let mut count = ByteCount(0);
                    serde_json::to_writer(&mut count, part)?;
                    count.0
                }
            };
            total = total
                .checked_add(part_bytes)
                .ok_or_else(|| serde::ser::Error::custom("tool result byte count overflow"))?;
        }
        return Ok(total);
    }

    // Count bytes without allocating a second copy of the result.
    let mut count = ByteCount(0);
    serde_json::to_writer(&mut count, result)?;
    Ok(count.0)
}
