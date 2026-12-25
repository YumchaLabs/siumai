use std::fmt;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use siumai_core::ContentPart;
use siumai_runtime::ResumedStepProgress;

use super::run::ObservedPart;

/// Serializable display progress for resuming a UI Message Stream across an approval boundary.
///
/// Captures the parts and tool events handed to the response stream during the active step so a
/// resumed projection for the same `messageId` emits only missing suffixes, tool outputs, and
/// subsequent steps. Because HTTP SSE has no built-in browser acknowledgment, this records chunks
/// handed to the response stream rather than client-confirmed rendering.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiStreamResumeState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) message_id: Option<String>,
    #[serde(default)]
    pub(super) step_index: u32,
    #[serde(default)]
    pub(super) step_open: bool,
    #[serde(default)]
    pub(super) emitted_text_bytes: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) published_tool_calls: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) published_tool_results: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) emitted_parts: Vec<ResumedUiPart>,
    #[serde(default)]
    pub(super) truncated: bool,
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub(super) enum ResumedUiPart {
    Reasoning {
        text: String,
    },
    Refusal {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    Citation {
        source_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
}

impl ResumedUiPart {
    pub(super) fn from_observed(part: &ObservedPart) -> Option<Self> {
        match part {
            ObservedPart::Text {
                reasoning: true,
                text,
                ..
            } => Some(Self::Reasoning { text: text.clone() }),
            ObservedPart::Text {
                reasoning: false, ..
            } => None,
            ObservedPart::Refusal(reason) => Some(Self::Refusal {
                reason: reason.clone(),
            }),
            ObservedPart::Citation {
                source_id,
                url,
                title,
            } => Some(Self::Citation {
                source_id: source_id.clone(),
                url: url.clone(),
                title: title.clone(),
            }),
        }
    }

    pub(super) fn from_content_part(part: &ContentPart) -> Option<Self> {
        match part {
            ContentPart::Reasoning { text } => Some(Self::Reasoning { text: text.clone() }),
            ContentPart::Refusal { reason } => Some(Self::Refusal {
                reason: reason.clone(),
            }),
            ContentPart::Citation(citation) => Some(Self::Citation {
                source_id: citation.source_id.clone(),
                url: citation.url.clone(),
                title: citation.title.clone(),
            }),
            _ => None,
        }
    }

    pub(super) fn into_observed(self, index: usize) -> ObservedPart {
        match self {
            Self::Reasoning { text } => ObservedPart::Text {
                id: format!("resumed-reasoning-{index}"),
                reasoning: true,
                text,
                ended: true,
                citations: Vec::new(),
            },
            Self::Refusal { reason } => ObservedPart::Refusal(reason),
            Self::Citation {
                source_id,
                url,
                title,
            } => ObservedPart::Citation {
                source_id,
                url,
                title,
            },
        }
    }
}

impl fmt::Debug for UiStreamResumeState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UiStreamResumeState")
            .field("has_message_id", &self.message_id.is_some())
            .field("step_index", &self.step_index)
            .field("step_open", &self.step_open)
            .field("emitted_text_bytes", &self.emitted_text_bytes)
            .field("published_tool_calls", &self.published_tool_calls.len())
            .field("published_tool_results", &self.published_tool_results.len())
            .field("emitted_parts", &self.emitted_parts.len())
            .field("truncated", &self.truncated)
            .finish()
    }
}

impl UiStreamResumeState {
    pub(super) fn from_runtime_progress(
        message_id: Option<String>,
        progress: &ResumedStepProgress,
    ) -> Self {
        Self {
            message_id,
            step_index: progress.step_index(),
            step_open: false,
            emitted_text_bytes: progress.emitted_text_bytes(),
            published_tool_calls: progress.emitted_tool_calls().to_vec(),
            published_tool_results: progress.emitted_tool_results().to_vec(),
            emitted_parts: progress
                .emitted_non_text_parts()
                .iter()
                .filter_map(ResumedUiPart::from_content_part)
                .collect(),
            truncated: progress.is_truncated(),
        }
    }

    /// The UI `messageId` associated with this projected stream, if set.
    pub fn message_id(&self) -> Option<&str> {
        self.message_id.as_deref()
    }

    /// Zero-based index of the step whose progress is tracked.
    pub fn step_index(&self) -> u32 {
        self.step_index
    }

    /// Whether a `start-step` chunk is open without a matching `finish-step`.
    pub fn step_open(&self) -> bool {
        self.step_open
    }

    /// UTF-8 bytes of ordinary assistant text already handed to the response stream in this step.
    pub fn emitted_text_bytes(&self) -> usize {
        self.emitted_text_bytes
    }

    /// Tool call IDs whose inputs were already handed to the response stream in this step.
    pub fn published_tool_calls(&self) -> &[String] {
        &self.published_tool_calls
    }

    /// Tool call IDs whose outcomes were already handed to the response stream in this step.
    pub fn published_tool_results(&self) -> &[String] {
        &self.published_tool_results
    }

    /// Return `true` when bounded progress tracking hit its configured part or byte limit.
    pub fn is_truncated(&self) -> bool {
        self.truncated
    }
}

/// Shared handle that records the latest [`UiStreamResumeState`] as chunks are emitted.
///
/// Snapshot this handle once the projected stream ends (for example on approval suspension) and
/// pass the snapshot to [`super::project_run_stream_to_ui_chunks_with_state`] on resume.
#[derive(Clone, Default)]
pub struct UiStreamStateHandle {
    state: Arc<Mutex<UiStreamResumeState>>,
}

impl fmt::Debug for UiStreamStateHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snapshot = self.snapshot();
        formatter
            .debug_tuple("UiStreamStateHandle")
            .field(&snapshot)
            .finish()
    }
}

impl UiStreamStateHandle {
    pub(super) fn new(initial: UiStreamResumeState) -> Self {
        Self {
            state: Arc::new(Mutex::new(initial)),
        }
    }

    /// Return a clone of the most recently recorded projection state.
    pub fn snapshot(&self) -> UiStreamResumeState {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub(super) fn update(&self, next: UiStreamResumeState) {
        *self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = next;
    }
}
