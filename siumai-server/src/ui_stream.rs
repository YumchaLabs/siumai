//! Vercel AI SDK 7.1.4 UI Message Stream Protocol v1 for `useChat`.
//!
//! Wire schema: <https://github.com/vercel/ai/blob/6df3f0b/packages/ai/src/ui-message-stream/ui-message-chunks.ts>.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use siumai_core::{
    Citation, Error, ExecutionOwner, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageTermination, MediaData, MediaPart, ToolCall, ToolOutcome, ToolResult, ToolResultPart,
};

use crate::json::{bounded_sse_frame, json_size};
use crate::{DEFAULT_SSE_EVENT_LIMIT_BYTES, GatewayLimits, JsonEncodingError};

mod messages;
mod run;
#[cfg(test)]
mod tests;

pub use messages::{
    UiApprovalDecision, UiMessage, UiMessageError, UiMessagePart, UiMessageRole, UiToolApproval,
    UiToolState, convert_ui_messages_to_model_messages, extract_ui_approval_decisions,
};
mod resume;
pub use resume::{UiStreamResumeState, UiStreamStateHandle};
pub use run::{project_run_stream_to_ui_chunks, project_run_stream_to_ui_chunks_with_state};

pub const UI_MESSAGE_STREAM_HEADER: &str = "x-vercel-ai-ui-message-stream";
pub const UI_MESSAGE_STREAM_VERSION: &str = "v1";
pub const UI_MESSAGE_STREAM_DONE: &str = "data: [DONE]\n\n";

const TOOL_EXECUTION_FAILED_TEXT: &str = "The tool execution failed.";
const DEFAULT_DOCUMENT_MEDIA_TYPE: &str = "text/plain";
const MAX_DATA_TYPE_BYTES: usize = 64;

/// How a resumed UI stream handles display progress emitted before an approval boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum UiResumeReplayMode {
    /// Skip text prefixes, parts, and tool calls already recorded in the resume state (default).
    #[default]
    Delta,
    /// Ignore prior display deduplication and replay the resumed step's display content in full.
    Full,
}

/// Lifecycle point passed to [`UiStreamProjectionOptions::message_metadata`].
#[derive(Debug)]
#[non_exhaustive]
pub enum UiMessageMetadataEvent<'a> {
    /// Opening `start` chunk before any model step executes.
    Start,
    /// Completed model step just before its `finish-step` boundary.
    StepFinished {
        record: &'a siumai_runtime::StepRecord,
    },
    /// Closing `finish` chunk at stream termination.
    Finish {
        finish_reason: Option<&'a str>,
        last_step: Option<&'a siumai_runtime::StepRecord>,
    },
}

/// Sanitized stream error formatter hook for UI Message Stream projection.
pub type UiStreamErrorHook = Arc<dyn Fn(&Error) -> String + Send + Sync>;

/// Dynamic message metadata hook for UI Message Stream projection.
pub type UiMessageMetadataHook =
    Arc<dyn Fn(UiMessageMetadataEvent<'_>) -> Option<Value> + Send + Sync>;

/// Behavioral controls for projecting canonical runtime events into UI Message Stream v1 chunks.
#[derive(Clone)]
pub struct UiStreamProjectionOptions {
    pub send_reasoning: bool,
    pub send_sources: bool,
    pub send_tool_errors: bool,
    pub on_error: Option<UiStreamErrorHook>,
    pub message_metadata: Option<UiMessageMetadataHook>,
    pub resume_replay_mode: UiResumeReplayMode,
}

impl Default for UiStreamProjectionOptions {
    fn default() -> Self {
        Self {
            send_reasoning: true,
            send_sources: true,
            send_tool_errors: false,
            on_error: None,
            message_metadata: None,
            resume_replay_mode: UiResumeReplayMode::Delta,
        }
    }
}

impl UiStreamProjectionOptions {
    /// Create default projection options (reasoning and sources enabled, delta resume).
    pub fn new() -> Self {
        Self::default()
    }

    /// Control whether reasoning chunks (`reasoning-start`/`delta`/`end`) are emitted.
    pub fn with_send_reasoning(mut self, send_reasoning: bool) -> Self {
        self.send_reasoning = send_reasoning;
        self
    }

    /// Control whether source chunks (`source-url`/`source-document`) and `text-end.citations` are emitted.
    pub fn with_send_sources(mut self, send_sources: bool) -> Self {
        self.send_sources = send_sources;
        self
    }

    /// Control whether sanitized local tool execution error messages are exposed in `tool-output-error`.
    ///
    /// Defaults to `false` so internal tool errors stay masked behind a fixed generic message.
    /// Provider-executed remote tool failures remain masked regardless of this flag.
    pub fn with_send_tool_errors(mut self, send_tool_errors: bool) -> Self {
        self.send_tool_errors = send_tool_errors;
        self
    }

    /// Supply a sanitized stream error formatter hook for non-cancelled stream failures.
    pub fn with_on_error<F>(mut self, hook: F) -> Self
    where
        F: Fn(&Error) -> String + Send + Sync + 'static,
    {
        self.on_error = Some(Arc::new(hook));
        self
    }

    /// Supply a hook producing message metadata on `start`, `step-finished`, and `finish`.
    pub fn with_message_metadata<F>(mut self, hook: F) -> Self
    where
        F: Fn(UiMessageMetadataEvent<'_>) -> Option<Value> + Send + Sync + 'static,
    {
        self.message_metadata = Some(Arc::new(hook));
        self
    }

    /// Select whether resumed streams emit only missing suffixes (`Delta`) or replay step display content (`Full`).
    pub fn with_resume_replay_mode(mut self, mode: UiResumeReplayMode) -> Self {
        self.resume_replay_mode = mode;
        self
    }
}

impl fmt::Debug for UiStreamProjectionOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UiStreamProjectionOptions")
            .field("send_reasoning", &self.send_reasoning)
            .field("send_sources", &self.send_sources)
            .field("send_tool_errors", &self.send_tool_errors)
            .field("has_on_error", &self.on_error.is_some())
            .field("has_message_metadata", &self.message_metadata.is_some())
            .field("resume_replay_mode", &self.resume_replay_mode)
            .finish()
    }
}

/// Encoding of streamed tool input deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UiToolInputEncoding {
    Json,
    Text,
}

/// Text or attachment in an experimental steering message.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "kebab-case",
    rename_all_fields = "camelCase"
)]
#[non_exhaustive]
pub enum UiSteeringPart {
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    File {
        media_type: String,
        url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_reference: Option<std::collections::BTreeMap<String, String>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
}

/// A downstream UI chunk. Its diagnostic representation shows the variant name.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "kebab-case",
    rename_all_fields = "camelCase"
)]
#[non_exhaustive]
pub enum UiMessageChunk {
    Start {
        #[serde(skip_serializing_if = "Option::is_none")]
        message_id: Option<String>,
        #[serde(
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        message_metadata: Option<Value>,
    },
    StartStep,
    TextStart {
        id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    TextDelta {
        id: String,
        delta: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    TextEnd {
        id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        citations: Option<Vec<Value>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    ReasoningStart {
        id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    ReasoningDelta {
        id: String,
        delta: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    ReasoningEnd {
        id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    ToolInputStart {
        tool_call_id: String,
        tool_name: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        input_encoding: Option<UiToolInputEncoding>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        dynamic: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    ToolInputDelta {
        tool_call_id: String,
        input_text_delta: String,
    },
    ToolInputAvailable {
        tool_call_id: String,
        tool_name: String,
        #[serde(default)]
        input: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        dynamic: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    ToolInputError {
        tool_call_id: String,
        tool_name: String,
        #[serde(default)]
        input: Value,
        error_text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        dynamic: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    ToolApprovalRequest {
        approval_id: String,
        tool_call_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        approval_descriptor: Option<Value>,
        #[serde(
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        input_schema_input: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_automatic: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    ToolApprovalResponse {
        approval_id: String,
        approved: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    ToolOutputAvailable {
        tool_call_id: String,
        #[serde(default)]
        output: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        preliminary: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        dynamic: Option<bool>,
    },
    ToolOutputError {
        tool_call_id: String,
        error_text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_metadata: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        dynamic: Option<bool>,
    },
    ToolOutputDenied {
        tool_call_id: String,
    },
    SourceUrl {
        source_id: String,
        url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    SourceDocument {
        source_id: String,
        media_type: String,
        title: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    File {
        url: String,
        media_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    ReasoningFile {
        url: String,
        media_type: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    Custom {
        kind: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    SteeringMessage {
        id: String,
        parts: Vec<UiSteeringPart>,
    },
    MessageMetadata {
        #[serde(default)]
        message_metadata: Value,
    },
    FinishStep {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        running_tool_results: Option<Vec<Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        late_tool_call_ids: Option<Vec<String>>,
    },
    ResetStep,
    Finish {
        #[serde(skip_serializing_if = "Option::is_none")]
        finish_reason: Option<String>,
        #[serde(
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        message_metadata: Option<Value>,
    },
    Abort {
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    Error {
        error_text: String,
    },
    #[serde(untagged)]
    Data {
        /// The identifier suffix in `data-<name>`.
        #[serde(
            rename = "type",
            serialize_with = "serialize_data_type",
            deserialize_with = "deserialize_data_type"
        )]
        data_type: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default)]
        data: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        transient: Option<bool>,
    },
}

impl fmt::Debug for UiMessageChunk {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Start { .. } => "Start",
            Self::StartStep => "StartStep",
            Self::TextStart { .. } => "TextStart",
            Self::TextDelta { .. } => "TextDelta",
            Self::TextEnd { .. } => "TextEnd",
            Self::ReasoningStart { .. } => "ReasoningStart",
            Self::ReasoningDelta { .. } => "ReasoningDelta",
            Self::ReasoningEnd { .. } => "ReasoningEnd",
            Self::ToolInputStart { .. } => "ToolInputStart",
            Self::ToolInputDelta { .. } => "ToolInputDelta",
            Self::ToolInputAvailable { .. } => "ToolInputAvailable",
            Self::ToolInputError { .. } => "ToolInputError",
            Self::ToolApprovalRequest { .. } => "ToolApprovalRequest",
            Self::ToolApprovalResponse { .. } => "ToolApprovalResponse",
            Self::ToolOutputAvailable { .. } => "ToolOutputAvailable",
            Self::ToolOutputError { .. } => "ToolOutputError",
            Self::ToolOutputDenied { .. } => "ToolOutputDenied",
            Self::SourceUrl { .. } => "SourceUrl",
            Self::SourceDocument { .. } => "SourceDocument",
            Self::File { .. } => "File",
            Self::ReasoningFile { .. } => "ReasoningFile",
            Self::Custom { .. } => "Custom",
            Self::SteeringMessage { .. } => "SteeringMessage",
            Self::MessageMetadata { .. } => "MessageMetadata",
            Self::FinishStep { .. } => "FinishStep",
            Self::ResetStep => "ResetStep",
            Self::Finish { .. } => "Finish",
            Self::Abort { .. } => "Abort",
            Self::Error { .. } => "Error",
            Self::Data { .. } => "Data",
        })
    }
}

/// Values published in the opening UI chunk, projection controls, and limits for its SSE response.
#[derive(Clone, Default)]
pub struct UiStreamOptions {
    pub message_id: Option<String>,
    pub message_metadata: Option<Value>,
    pub limits: GatewayLimits,
    pub projection: UiStreamProjectionOptions,
    pub keep_alive_interval: Option<Duration>,
}

impl UiStreamOptions {
    /// Create default UI stream options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the UI message identifier published in the opening `start` chunk.
    pub fn with_message_id(mut self, message_id: impl Into<String>) -> Self {
        self.message_id = Some(message_id.into());
        self
    }

    /// Set static metadata published in the opening `start` chunk.
    pub fn with_message_metadata(mut self, message_metadata: Value) -> Self {
        self.message_metadata = Some(message_metadata);
        self
    }

    /// Override the finite byte limits applied during UI stream projection.
    pub fn with_limits(mut self, limits: GatewayLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Set behavioral projection controls (`send_reasoning`, `send_sources`, hooks, resume mode).
    pub fn with_projection(mut self, projection: UiStreamProjectionOptions) -> Self {
        self.projection = projection;
        self
    }

    /// Configure periodic `: keep-alive\n\n` SSE comment frames when no chunks are emitted.
    pub fn with_keep_alive_interval(mut self, interval: Option<Duration>) -> Self {
        self.keep_alive_interval = interval.filter(|duration| !duration.is_zero());
        self
    }
}

impl fmt::Debug for UiStreamOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UiStreamOptions")
            .field("has_message_id", &self.message_id.is_some())
            .field("has_message_metadata", &self.message_metadata.is_some())
            .field("limits", &self.limits)
            .field("projection", &self.projection)
            .field("keep_alive_interval", &self.keep_alive_interval)
            .finish()
    }
}

/// Encode one JSON `data:` frame under the server's default SSE event limit.
pub fn encode_ui_message_chunk_sse(chunk: &UiMessageChunk) -> Result<String, JsonEncodingError> {
    let frame = bounded_sse_frame(None, chunk, DEFAULT_SSE_EVENT_LIMIT_BYTES)?;
    String::from_utf8(frame).map_err(|_| {
        JsonEncodingError::Serialization(serde_json::Error::io(std::io::Error::other(
            "UI message frame was not UTF-8",
        )))
    })
}

/// Stream a runtime response to `useChat` using the default message options.
#[cfg(feature = "axum")]
pub fn into_ui_message_sse_response<T: Send + 'static>(
    stream: siumai_runtime::RunStream<T>,
) -> axum::response::Response {
    into_ui_message_sse_response_with_options(stream, UiStreamOptions::default())
}

/// Stream a runtime response to `useChat` with explicit message options and limits.
#[cfg(feature = "axum")]
pub fn into_ui_message_sse_response_with_options<T: Send + 'static>(
    stream: siumai_runtime::RunStream<T>,
    options: UiStreamOptions,
) -> axum::response::Response {
    let policy = crate::GatewayPolicy::default()
        .with_limits(options.limits)
        .with_stream_policy(crate::GatewayStreamPolicy::disabled());
    into_ui_message_sse_response_with_policy(stream, options, policy)
}

/// Stream a runtime response to `useChat` with explicit message options and gateway policy.
#[cfg(feature = "axum")]
pub fn into_ui_message_sse_response_with_policy<T: Send + 'static>(
    stream: siumai_runtime::RunStream<T>,
    mut options: UiStreamOptions,
    policy: crate::GatewayPolicy,
) -> axum::response::Response {
    use std::convert::Infallible;

    use axum::http::HeaderValue;
    use futures::StreamExt;

    options.limits = policy.limits();
    let limit = options.limits.sse_event_bytes();
    let idle_timeout = policy.stream().idle_timeout();
    let keep_alive = options
        .keep_alive_interval
        .or_else(|| policy.stream().keep_alive_interval());
    let mut chunks = project_run_stream_to_ui_chunks(stream, options);
    let frames = async_stream::stream! {
        loop {
            let next = match idle_timeout {
                Some(timeout) => match tokio::time::timeout(timeout, chunks.next()).await {
                    Ok(next) => next,
                    Err(_) => {
                        yield Ok::<_, Infallible>(axum::body::Bytes::from_static(concat!(
                            "data: ",
                            r#"{"type":"error","errorText":"The response stream timed out."}"#,
                            "\n\n"
                        ).as_bytes()));
                        break;
                    }
                },
                None => chunks.next().await,
            };
            let Some(chunk) = next else {
                break;
            };
            match bounded_sse_frame(None, &chunk, limit) {
                Ok(frame) => yield Ok::<_, Infallible>(axum::body::Bytes::from(frame)),
                Err(_) => {
                    // This fixed error and the DONE marker fit every valid GatewayLimits value.
                    yield Ok(axum::body::Bytes::from_static(concat!(
                        "data: ",
                        r#"{"type":"error","errorText":"The response could not be encoded."}"#,
                        "\n\n"
                    ).as_bytes()));
                    break;
                }
            }
        }
        yield Ok(axum::body::Bytes::from_static(UI_MESSAGE_STREAM_DONE.as_bytes()));
    };
    let body = crate::axum::wrap_sse_keep_alive(frames, keep_alive);
    let mut response = crate::axum::data_sse_response(body);
    crate::axum::apply_gateway_headers(&mut response, None, &policy);
    response.headers_mut().insert(
        UI_MESSAGE_STREAM_HEADER,
        HeaderValue::from_static(UI_MESSAGE_STREAM_VERSION),
    );
    response
}

fn finish_step_chunk() -> UiMessageChunk {
    UiMessageChunk::FinishStep {
        running_tool_results: None,
        late_tool_call_ids: None,
    }
}

fn tool_input_start_chunk(id: String, name: String, owner: &ExecutionOwner) -> UiMessageChunk {
    UiMessageChunk::ToolInputStart {
        tool_call_id: id,
        tool_name: name,
        provider_executed: provider_executed(owner),
        input_encoding: None,
        provider_metadata: None,
        tool_metadata: None,
        dynamic: None,
        title: None,
    }
}

fn tool_input_chunk(call: ToolCall) -> UiMessageChunk {
    let call = call.into_parts();
    UiMessageChunk::ToolInputAvailable {
        tool_call_id: call.id,
        tool_name: call.name,
        input: call.input.into_value(),
        provider_executed: provider_executed(&call.owner),
        provider_metadata: None,
        tool_metadata: None,
        dynamic: None,
        title: None,
    }
}

fn citation_chunk(citation: &Citation, limit: usize) -> Result<UiMessageChunk, JsonEncodingError> {
    if let Some(url) = citation.url.as_deref() {
        const SOURCE_URL_JSON_OVERHEAD: usize =
            br#"{"type":"source-url","sourceId":,"url":}"#.len();
        let source_id_bytes = json_size(&citation.source_id, limit)?;
        let url_bytes = json_size(url, limit)?;
        let title_bytes = match citation.title.as_deref() {
            Some(title) => br#","title":"#
                .len()
                .checked_add(json_size(title, limit)?)
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?,
            None => 0,
        };
        SOURCE_URL_JSON_OVERHEAD
            .checked_add(source_id_bytes)
            .and_then(|bytes| bytes.checked_add(url_bytes))
            .and_then(|bytes| bytes.checked_add(title_bytes))
            .and_then(|bytes| bytes.checked_add(b"data: \n\n".len()))
            .filter(|bytes| *bytes <= limit)
            .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
        Ok(UiMessageChunk::SourceUrl {
            source_id: citation.source_id.clone(),
            url: url.to_owned(),
            title: citation.title.clone(),
            provider_metadata: None,
        })
    } else {
        const SOURCE_DOC_JSON_OVERHEAD: usize =
            br#"{"type":"source-document","sourceId":,"mediaType":,"title":}"#.len();
        let title = citation
            .title
            .as_deref()
            .filter(|title| !title.is_empty())
            .unwrap_or(citation.source_id.as_str());
        let source_id_bytes = json_size(&citation.source_id, limit)?;
        let media_type_bytes = json_size(DEFAULT_DOCUMENT_MEDIA_TYPE, limit)?;
        let title_bytes = json_size(title, limit)?;
        SOURCE_DOC_JSON_OVERHEAD
            .checked_add(source_id_bytes)
            .and_then(|bytes| bytes.checked_add(media_type_bytes))
            .and_then(|bytes| bytes.checked_add(title_bytes))
            .and_then(|bytes| bytes.checked_add(b"data: \n\n".len()))
            .filter(|bytes| *bytes <= limit)
            .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
        Ok(UiMessageChunk::SourceDocument {
            source_id: citation.source_id.clone(),
            media_type: DEFAULT_DOCUMENT_MEDIA_TYPE.to_owned(),
            title: title.to_owned(),
            filename: None,
            provider_metadata: None,
        })
    }
}

fn citation_annotation_value(citation: &Citation) -> Value {
    let mut source = Map::new();
    source.insert("type".to_owned(), Value::String("source".to_owned()));
    source.insert("id".to_owned(), Value::String(citation.source_id.clone()));
    if let Some(url) = citation.url.as_deref() {
        source.insert("sourceType".to_owned(), Value::String("url".to_owned()));
        source.insert("url".to_owned(), Value::String(url.to_owned()));
        if let Some(title) = citation.title.as_deref() {
            source.insert("title".to_owned(), Value::String(title.to_owned()));
        }
    } else {
        let title = citation
            .title
            .as_deref()
            .filter(|title| !title.is_empty())
            .unwrap_or(citation.source_id.as_str());
        source.insert(
            "sourceType".to_owned(),
            Value::String("document".to_owned()),
        );
        source.insert(
            "mediaType".to_owned(),
            Value::String(DEFAULT_DOCUMENT_MEDIA_TYPE.to_owned()),
        );
        source.insert("title".to_owned(), Value::String(title.to_owned()));
    }

    let mut entry = Map::new();
    entry.insert("source".to_owned(), Value::Object(source));
    if let Some(start) = citation.start {
        entry.insert("startIndex".to_owned(), Value::from(start));
    }
    if let Some(end) = citation.end {
        entry.insert("endIndex".to_owned(), Value::from(end));
    }
    Value::Object(entry)
}

fn refusal_chunks(id: String, reason: Option<String>) -> [UiMessageChunk; 3] {
    let text = reason
        .filter(|reason| !reason.trim().is_empty())
        .unwrap_or_else(|| "The model refused to respond.".to_owned());
    text_chunks(id, text, false)
}

fn text_chunks(id: String, text: String, reasoning: bool) -> [UiMessageChunk; 3] {
    text_chunks_with_citations(id, text, reasoning, None)
}

fn text_chunks_with_citations(
    id: String,
    text: String,
    reasoning: bool,
    citations: Option<Vec<Value>>,
) -> [UiMessageChunk; 3] {
    if reasoning {
        [
            UiMessageChunk::ReasoningStart {
                id: id.clone(),
                provider_metadata: None,
            },
            UiMessageChunk::ReasoningDelta {
                id: id.clone(),
                delta: text,
                provider_metadata: None,
            },
            UiMessageChunk::ReasoningEnd {
                id,
                provider_metadata: None,
            },
        ]
    } else {
        [
            UiMessageChunk::TextStart {
                id: id.clone(),
                provider_metadata: None,
            },
            UiMessageChunk::TextDelta {
                id: id.clone(),
                delta: text,
                provider_metadata: None,
            },
            UiMessageChunk::TextEnd {
                id,
                provider_metadata: None,
                citations,
            },
        ]
    }
}

fn provider_executed(owner: &ExecutionOwner) -> Option<bool> {
    match owner {
        ExecutionOwner::Local => Some(false),
        ExecutionOwner::Provider { .. } => Some(true),
        _ => None,
    }
}

fn tool_result_chunk(
    result: &ToolResult,
    provider_executed: Option<bool>,
    send_tool_errors: bool,
    limit: usize,
) -> Result<UiMessageChunk, JsonEncodingError> {
    let tool_call_id = result.call_id.clone();
    let provider_overhead = if provider_executed.is_some() {
        br#","providerExecuted":false"#.len()
    } else {
        0
    };
    match &result.outcome {
        ToolOutcome::Success { value } => {
            const OUTPUT_FRAME_JSON_OVERHEAD: usize =
                br#"{"type":"tool-output-available","toolCallId":,"output":}"#.len();
            let id_bytes = json_size(&result.call_id, limit)?;
            let value_bytes = json_size(value, limit)?;
            OUTPUT_FRAME_JSON_OVERHEAD
                .checked_add(id_bytes)
                .and_then(|bytes| bytes.checked_add(value_bytes))
                .and_then(|bytes| bytes.checked_add(provider_overhead))
                .and_then(|bytes| bytes.checked_add(b"data: \n\n".len()))
                .filter(|bytes| *bytes <= limit)
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
            Ok(UiMessageChunk::ToolOutputAvailable {
                tool_call_id,
                output: value.clone(),
                preliminary: None,
                provider_executed,
                provider_metadata: None,
                tool_metadata: None,
                dynamic: None,
            })
        }
        ToolOutcome::Parts { parts } => {
            const OUTPUT_FRAME_JSON_OVERHEAD: usize =
                br#"{"type":"tool-output-available","toolCallId":,"output":[]}"#.len();
            let id_bytes = json_size(&result.call_id, limit)?;
            let base = OUTPUT_FRAME_JSON_OVERHEAD
                .checked_add(id_bytes)
                .and_then(|bytes| bytes.checked_add(provider_overhead))
                .and_then(|bytes| bytes.checked_add(b"data: \n\n".len()))
                .filter(|bytes| *bytes <= limit)
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
            let output = project_tool_result_parts(parts, limit - base, limit)?;
            Ok(UiMessageChunk::ToolOutputAvailable {
                tool_call_id,
                output,
                preliminary: None,
                provider_executed,
                provider_metadata: None,
                tool_metadata: None,
                dynamic: None,
            })
        }
        ToolOutcome::Denied { .. } => Ok(UiMessageChunk::ToolOutputDenied { tool_call_id }),
        ToolOutcome::ExecutionFailed { message, .. } => {
            // Preserve the default zero-leak server trust boundary: local tool failure text
            // is exposed only when explicitly opted in via `send_tool_errors`, and remote
            // provider-executed failures always fall back to the fixed generic message.
            let sanitized_message = if send_tool_errors && provider_executed != Some(true) {
                sanitize_client_tool_error_text(message)
            } else {
                None
            };
            let error_text =
                sanitized_message.unwrap_or_else(|| TOOL_EXECUTION_FAILED_TEXT.to_owned());
            const ERROR_FRAME_JSON_OVERHEAD: usize =
                br#"{"type":"tool-output-error","toolCallId":,"errorText":}"#.len();
            let id_bytes = json_size(&result.call_id, limit)?;
            let text_bytes = json_size(&error_text, limit)?;
            ERROR_FRAME_JSON_OVERHEAD
                .checked_add(id_bytes)
                .and_then(|bytes| bytes.checked_add(text_bytes))
                .and_then(|bytes| bytes.checked_add(provider_overhead))
                .and_then(|bytes| bytes.checked_add(b"data: \n\n".len()))
                .filter(|bytes| *bytes <= limit)
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
            Ok(UiMessageChunk::ToolOutputError {
                tool_call_id,
                error_text,
                provider_executed,
                provider_metadata: None,
                tool_metadata: None,
                dynamic: None,
            })
        }
        _ => Ok(UiMessageChunk::ToolOutputError {
            tool_call_id,
            error_text: TOOL_EXECUTION_FAILED_TEXT.to_owned(),
            provider_executed,
            provider_metadata: None,
            tool_metadata: None,
            dynamic: None,
        }),
    }
}

fn project_tool_result_parts(
    parts: &[ToolResultPart],
    mut remaining: usize,
    limit: usize,
) -> Result<Value, JsonEncodingError> {
    let mut projected = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        if index > 0 {
            remaining = remaining
                .checked_sub(1)
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
        }
        let encoded = match part {
            ToolResultPart::Text { text } => {
                const TEXT_PART_OVERHEAD: usize = br#"{"type":"text","text":}"#.len();
                let bytes = TEXT_PART_OVERHEAD
                    .checked_add(json_size(text, remaining)?)
                    .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
                remaining = remaining
                    .checked_sub(bytes)
                    .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
                serde_json::json!({"type": "text", "text": text})
            }
            ToolResultPart::Json { value } => {
                const JSON_PART_OVERHEAD: usize = br#"{"type":"json","value":}"#.len();
                let bytes = JSON_PART_OVERHEAD
                    .checked_add(json_size(value, remaining)?)
                    .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
                remaining = remaining
                    .checked_sub(bytes)
                    .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
                serde_json::json!({"type": "json", "value": value})
            }
            ToolResultPart::Media(media) => {
                let (value, bytes) = project_media_part_json(media, remaining, limit)?;
                remaining = remaining
                    .checked_sub(bytes)
                    .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
                value
            }
            _ => {
                return Err(JsonEncodingError::Serialization(serde_json::Error::io(
                    std::io::Error::other("unsupported multimodal tool result part"),
                )));
            }
        };
        projected.push(encoded);
    }
    Ok(Value::Array(projected))
}

fn project_media_part_json(
    media: &MediaPart,
    budget: usize,
    limit: usize,
) -> Result<(Value, usize), JsonEncodingError> {
    const MEDIA_JSON_OVERHEAD: usize = br#"{"type":"file","mediaType":,"url":}"#.len();
    let (url, total_bytes) = encode_bounded_media_url(media, MEDIA_JSON_OVERHEAD, budget, limit)?;
    let mut object = Map::new();
    object.insert("type".to_owned(), Value::String("file".to_owned()));
    object.insert(
        "mediaType".to_owned(),
        Value::String(media.media_type.clone()),
    );
    object.insert("url".to_owned(), Value::String(url));
    if let Some(filename) = &media.name {
        object.insert("filename".to_owned(), Value::String(filename.clone()));
    }
    Ok((Value::Object(object), total_bytes))
}

pub(super) fn encode_bounded_media_url(
    media: &MediaPart,
    json_overhead: usize,
    budget: usize,
    limit: usize,
) -> Result<(String, usize), JsonEncodingError> {
    use std::fmt::Write as _;

    if !messages::is_valid_media_type(&media.media_type) {
        return Err(JsonEncodingError::Serialization(serde_json::Error::io(
            std::io::Error::other("invalid media type"),
        )));
    }
    let media_type_bytes = json_size(&media.media_type, budget)?;
    let filename_bytes = match media.name.as_deref() {
        Some(filename) => br#","filename":"#
            .len()
            .checked_add(json_size(filename, budget)?)
            .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?,
        None => 0,
    };
    let (url, url_json_bytes) = match &media.data {
        MediaData::Url(url) if is_public_file_url(url) => {
            let url_bytes = json_size(url, budget)?;
            (url.clone(), url_bytes)
        }
        MediaData::Url(_) => {
            return Err(JsonEncodingError::Serialization(serde_json::Error::io(
                std::io::Error::other("media URL is not a public credential-free URL"),
            )));
        }
        MediaData::Bytes(bytes) => {
            const DATA_URL_PREFIX: &str = "data:";
            const DATA_URL_SUFFIX: &str = ";base64,";
            let base64_len = base64::encoded_len(bytes.len(), true)
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
            let escaping_bytes = media
                .media_type
                .bytes()
                .filter(|byte| matches!(byte, b'"' | b'\\'))
                .count();
            let url_len = DATA_URL_PREFIX
                .len()
                .checked_add(media.media_type.len())
                .and_then(|len| len.checked_add(DATA_URL_SUFFIX.len()))
                .and_then(|len| len.checked_add(base64_len))
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
            let url_json_bytes = url_len
                .checked_add(2)
                .and_then(|len| len.checked_add(escaping_bytes))
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
            let total = json_overhead
                .checked_add(url_json_bytes)
                .and_then(|sum| sum.checked_add(media_type_bytes))
                .and_then(|sum| sum.checked_add(filename_bytes))
                .filter(|sum| *sum <= budget)
                .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
            let mut url = String::with_capacity(url_len);
            write!(
                url,
                "data:{};base64,{}",
                media.media_type,
                base64::display::Base64Display::new(
                    bytes,
                    &base64::engine::general_purpose::STANDARD
                )
            )
            .map_err(|_| {
                JsonEncodingError::Serialization(serde_json::Error::io(std::io::Error::other(
                    "failed to format inline data URL",
                )))
            })?;
            return Ok((url, total));
        }
        _ => {
            return Err(JsonEncodingError::Serialization(serde_json::Error::io(
                std::io::Error::other("unsupported media data variant"),
            )));
        }
    };
    let total = json_overhead
        .checked_add(url_json_bytes)
        .and_then(|sum| sum.checked_add(media_type_bytes))
        .and_then(|sum| sum.checked_add(filename_bytes))
        .filter(|sum| *sum <= budget)
        .ok_or(JsonEncodingError::LimitExceeded { limit_bytes: limit })?;
    Ok((url, total))
}

fn sanitize_client_tool_error_text(message: &str) -> Option<String> {
    const MAX_CLIENT_TOOL_ERROR_BYTES: usize = 512;
    let cleaned: String = message
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= MAX_CLIENT_TOOL_ERROR_BYTES {
        return Some(trimmed.to_owned());
    }
    let mut end = MAX_CLIENT_TOOL_ERROR_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    Some(trimmed[..end].to_owned())
}

fn is_public_file_url(url: &str) -> bool {
    let Some((scheme, rest)) = url.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("https") && !scheme.eq_ignore_ascii_case("http") {
        return false;
    }
    if rest.is_empty()
        || url.contains('\\')
        || url
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
    {
        return false;
    }
    if rest.contains('?') || rest.contains('#') {
        return false;
    }
    let authority = rest.split('/').next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        let Some((ip, trailing)) = bracketed.split_once(']') else {
            return false;
        };
        if !trailing.is_empty() {
            let Some(port) = trailing.strip_prefix(':') else {
                return false;
            };
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
        }
        ip
    } else if let Some((host, port)) = authority.rsplit_once(':') {
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        host
    } else {
        authority
    };
    let host_lower = host.trim_end_matches('.').to_ascii_lowercase();
    if host_lower.is_empty()
        || host_lower == "localhost"
        || host_lower.ends_with(".localhost")
        || host_lower.ends_with(".local")
        || host_lower.ends_with(".internal")
    {
        return false;
    }
    if let Ok(ip) = host_lower.parse::<std::net::IpAddr>() {
        return is_globally_routable_ip(ip);
    }
    true
}

fn is_globally_routable_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            let is_cgnat = a == 100 && (64..=127).contains(&b);
            let is_benchmark = a == 198 && (18..=19).contains(&b);
            !v4.is_private()
                && !v4.is_loopback()
                && !v4.is_link_local()
                && !v4.is_broadcast()
                && !v4.is_documentation()
                && !v4.is_unspecified()
                && !v4.is_multicast()
                && !is_cgnat
                && !is_benchmark
                && a != 0
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_globally_routable_ip(std::net::IpAddr::V4(mapped));
            }
            let seg0 = v6.segments()[0];
            let is_ula = (seg0 & 0xfe00) == 0xfc00;
            let is_link_local = (seg0 & 0xffc0) == 0xfe80;
            !v6.is_loopback()
                && !v6.is_unspecified()
                && !v6.is_multicast()
                && !is_ula
                && !is_link_local
        }
    }
}

fn stream_error_chunk() -> UiMessageChunk {
    UiMessageChunk::Error {
        error_text: "The response stream failed.".to_owned(),
    }
}

fn format_stream_error(
    error: &Error,
    on_error: Option<&UiStreamErrorHook>,
    sse_limit: usize,
) -> UiMessageChunk {
    let Some(hook) = on_error else {
        return stream_error_chunk();
    };
    let text = hook(error);
    if text.trim().is_empty() {
        return stream_error_chunk();
    }
    let chunk = UiMessageChunk::Error { error_text: text };
    if json_size(&chunk, sse_limit.saturating_sub(b"data: \n\n".len())).is_ok() {
        chunk
    } else {
        stream_error_chunk()
    }
}

fn ui_finish_reason(reason: &LanguageTermination) -> &'static str {
    match reason {
        LanguageTermination::Completed(LanguageCompletionReason::Stop) => "stop",
        LanguageTermination::Completed(LanguageCompletionReason::ToolCalls) => "tool-calls",
        LanguageTermination::Completed(LanguageCompletionReason::Refusal) => "content-filter",
        LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens) => "length",
        LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter) => {
            "content-filter"
        }
        _ => "other",
    }
}

fn deserialize_present_json<'de, D>(deserializer: D) -> Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(deserializer).map(Some)
}

fn serialize_data_type<S: Serializer>(name: &str, serializer: S) -> Result<S::Ok, S::Error> {
    if !valid_data_type(name) {
        return Err(serde::ser::Error::custom("invalid UI data type"));
    }
    serializer.serialize_str(&format!("data-{name}"))
}

fn deserialize_data_type<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let kind = String::deserialize(deserializer)?;
    let name = kind
        .strip_prefix("data-")
        .filter(|name| valid_data_type(name));
    name.map(str::to_owned)
        .ok_or_else(|| serde::de::Error::custom("invalid UI data type"))
}

fn valid_data_type(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_DATA_TYPE_BYTES
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
}
