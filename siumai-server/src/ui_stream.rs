//! Vercel AI SDK 7.1.4 UI Message Stream Protocol v1 for `useChat`.
//!
//! Wire schema: <https://github.com/vercel/ai/blob/6df3f0b/packages/ai/src/ui-message-stream/ui-message-chunks.ts>.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use siumai_core::{
    Citation, ExecutionOwner, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageTermination, ToolCall, ToolOutcome, ToolResult,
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
const MAX_DATA_TYPE_BYTES: usize = 64;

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
        message_metadata: Value,
    },
    FinishStep,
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
            Self::FinishStep => "FinishStep",
            Self::ResetStep => "ResetStep",
            Self::Finish { .. } => "Finish",
            Self::Abort { .. } => "Abort",
            Self::Error { .. } => "Error",
            Self::Data { .. } => "Data",
        })
    }
}

/// Values published in the opening UI chunk and limits for its SSE response.
#[derive(Clone, Default)]
pub struct UiStreamOptions {
    pub message_id: Option<String>,
    pub message_metadata: Option<Value>,
    pub limits: GatewayLimits,
}

impl fmt::Debug for UiStreamOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UiStreamOptions")
            .field("has_message_id", &self.message_id.is_some())
            .field("has_message_metadata", &self.message_metadata.is_some())
            .field("limits", &self.limits)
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
    use std::convert::Infallible;

    use axum::{body::Body, http::HeaderValue};
    use futures::StreamExt;

    let limit = options.limits.sse_event_bytes();
    let mut chunks = project_run_stream_to_ui_chunks(stream, options);
    let frames = async_stream::stream! {
        while let Some(chunk) = chunks.next().await {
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
    let mut response = crate::axum::data_sse_response(Body::from_stream(frames));
    response.headers_mut().insert(
        UI_MESSAGE_STREAM_HEADER,
        HeaderValue::from_static(UI_MESSAGE_STREAM_VERSION),
    );
    response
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

fn citation_chunk(
    citation: &Citation,
    limit: usize,
) -> Result<Option<UiMessageChunk>, JsonEncodingError> {
    let Some(url) = citation.url.as_deref() else {
        return Ok(None);
    };
    const SOURCE_URL_JSON_OVERHEAD: usize = br#"{"type":"source-url","sourceId":,"url":}"#.len();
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
    Ok(Some(UiMessageChunk::SourceUrl {
        source_id: citation.source_id.clone(),
        url: url.to_owned(),
        title: citation.title.clone(),
        provider_metadata: None,
    }))
}

fn refusal_chunks(id: String, reason: Option<String>) -> [UiMessageChunk; 3] {
    let text = reason
        .filter(|reason| !reason.trim().is_empty())
        .unwrap_or_else(|| "The model refused to respond.".to_owned());
    text_chunks(id, text, false)
}

fn text_chunks(id: String, text: String, reasoning: bool) -> [UiMessageChunk; 3] {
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
                citations: None,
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

fn tool_result_chunk(result: &ToolResult) -> UiMessageChunk {
    let tool_call_id = result.call_id.clone();
    match &result.outcome {
        ToolOutcome::Success { value } => UiMessageChunk::ToolOutputAvailable {
            tool_call_id,
            output: value.clone(),
            preliminary: None,
            provider_executed: None,
            provider_metadata: None,
            tool_metadata: None,
            dynamic: None,
        },
        ToolOutcome::Denied { .. } => UiMessageChunk::ToolOutputDenied { tool_call_id },
        _ => UiMessageChunk::ToolOutputError {
            tool_call_id,
            error_text: TOOL_EXECUTION_FAILED_TEXT.to_owned(),
            provider_executed: None,
            provider_metadata: None,
            tool_metadata: None,
            dynamic: None,
        },
    }
}

fn stream_error_chunk() -> UiMessageChunk {
    UiMessageChunk::Error {
        error_text: "The response stream failed.".to_owned(),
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
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}
