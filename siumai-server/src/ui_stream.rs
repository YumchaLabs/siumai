//! Vercel AI SDK UI Message Stream Protocol v1 for `useChat`.

use std::fmt;
use std::io;
use std::pin::Pin;

use futures::{Stream, StreamExt};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use siumai_core::{
    Citation, ExecutionOwner, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageTermination, ToolCall, ToolOutcome, ToolResult,
};
use siumai_runtime::{StreamPart, StreamText};

use crate::DEFAULT_SSE_EVENT_LIMIT_BYTES;
use crate::json::write_bounded_json;

mod messages;
mod run;
#[cfg(test)]
mod tests;

pub use messages::{
    UiApprovalDecision, UiMessage, UiMessageError, UiMessagePart, UiMessageRole, UiToolApproval,
    UiToolState, convert_ui_messages_to_model_messages, extract_ui_approval_decisions,
};
pub use run::project_run_stream_to_ui_chunks;

pub const UI_MESSAGE_STREAM_HEADER: &str = "x-vercel-ai-ui-message-stream";
pub const UI_MESSAGE_STREAM_VERSION: &str = "v1";
pub const UI_MESSAGE_STREAM_DONE: &str = "data: [DONE]\n\n";

const MAX_JSON_DEPTH: usize = 128;
const TOOL_EXECUTION_FAILED_TEXT: &str = "The tool execution failed.";

/// A downstream UI chunk. Its diagnostic representation shows the variant name.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum UiMessageChunk {
    Start {
        #[serde(rename = "messageId", skip_serializing_if = "Option::is_none")]
        message_id: Option<String>,
        #[serde(
            rename = "messageMetadata",
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        message_metadata: Option<Value>,
    },
    StartStep,
    TextStart {
        id: String,
    },
    TextDelta {
        id: String,
        delta: String,
    },
    TextEnd {
        id: String,
    },
    ReasoningStart {
        id: String,
    },
    ReasoningDelta {
        id: String,
        delta: String,
    },
    ReasoningEnd {
        id: String,
    },
    ToolInputStart {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(rename = "toolName")]
        tool_name: String,
        #[serde(rename = "providerExecuted", skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
    },
    ToolInputDelta {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(rename = "inputTextDelta")]
        input_text_delta: String,
    },
    ToolInputAvailable {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(rename = "toolName")]
        tool_name: String,
        input: Value,
        #[serde(rename = "providerExecuted", skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
    },
    ToolApprovalRequest {
        #[serde(rename = "approvalId")]
        approval_id: String,
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    ToolApprovalResponse {
        #[serde(rename = "approvalId")]
        approval_id: String,
        approved: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    ToolOutputAvailable {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        output: Value,
        #[serde(rename = "providerExecuted", skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
    },
    ToolOutputError {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(rename = "errorText")]
        error_text: String,
        #[serde(rename = "providerExecuted", skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
    },
    ToolOutputDenied {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
    },
    SourceUrl {
        #[serde(rename = "sourceId")]
        source_id: String,
        url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    FinishStep,
    Finish {
        #[serde(rename = "finishReason", skip_serializing_if = "Option::is_none")]
        finish_reason: Option<String>,
        #[serde(
            rename = "messageMetadata",
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        message_metadata: Option<Value>,
    },
    Abort,
    Error {
        #[serde(rename = "errorText")]
        error_text: String,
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
            Self::ToolApprovalRequest { .. } => "ToolApprovalRequest",
            Self::ToolApprovalResponse { .. } => "ToolApprovalResponse",
            Self::ToolOutputAvailable { .. } => "ToolOutputAvailable",
            Self::ToolOutputError { .. } => "ToolOutputError",
            Self::ToolOutputDenied { .. } => "ToolOutputDenied",
            Self::SourceUrl { .. } => "SourceUrl",
            Self::FinishStep => "FinishStep",
            Self::Finish { .. } => "Finish",
            Self::Abort => "Abort",
            Self::Error { .. } => "Error",
        })
    }
}

/// Values published in the opening UI message chunk.
#[derive(Clone, Default)]
pub struct UiStreamOptions {
    pub message_id: Option<String>,
    pub message_metadata: Option<Value>,
}

impl fmt::Debug for UiStreamOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UiStreamOptions")
            .field("has_message_id", &self.message_id.is_some())
            .field("has_message_metadata", &self.message_metadata.is_some())
            .finish()
    }
}

/// Encode one JSON `data:` frame under the server's default SSE event limit.
pub fn encode_ui_message_chunk_sse(chunk: &UiMessageChunk) -> Result<String, serde_json::Error> {
    let mut frame = b"data: ".to_vec();
    write_ui_message_chunk_json(chunk, &mut frame)?;
    frame.extend_from_slice(b"\n\n");
    String::from_utf8(frame)
        .map_err(|_| serde_json::Error::io(io::Error::other("UI message chunk was not UTF-8")))
}

fn write_ui_message_chunk_json(
    chunk: &UiMessageChunk,
    output: impl io::Write,
) -> Result<(), serde_json::Error> {
    let limit = DEFAULT_SSE_EVENT_LIMIT_BYTES - b"data: \n\n".len();
    let json_payload = match chunk {
        UiMessageChunk::Start {
            message_metadata, ..
        }
        | UiMessageChunk::Finish {
            message_metadata, ..
        } => message_metadata.as_ref(),
        UiMessageChunk::ToolInputAvailable { input, .. } => Some(input),
        UiMessageChunk::ToolOutputAvailable { output, .. } => Some(output),
        _ => None,
    };
    let mut value_limit = limit;
    if let Some(value) = json_payload
        && !json_value_within_limits(value, &mut value_limit, 0)
    {
        return Err(serde_json::Error::io(io::Error::other(
            "UI message chunk exceeded the JSON limits",
        )));
    }
    write_bounded_json(chunk, output, limit)
}

/// Project the runtime's full stream into UI chunks on the same cursor.
///
/// The last completed step supplies the finish reason. Usage and citations
/// without a URL have no chunk in this projection.
pub fn project_stream_text_to_ui_chunks<O: Send + 'static>(
    mut stream: StreamText<O>,
    options: UiStreamOptions,
) -> Pin<Box<dyn Stream<Item = UiMessageChunk> + Send>> {
    Box::pin(async_stream::stream! {
        yield UiMessageChunk::Start {
            message_id: options.message_id,
            message_metadata: options.message_metadata,
        };
        let mut saw_error = false;
        let mut refusal_seq: usize = 0;
        let mut step = run::UiStep::default();
        {
            let mut parts = std::pin::pin!(stream.full_stream());

            while let Some(part) = parts.next().await {
                let chunks: Result<Vec<UiMessageChunk>, run::InvalidStep> = match part {
                    StreamPart::StepStart { step_index, .. } => {
                        step = run::UiStep::with_index(step_index);
                        Ok(vec![UiMessageChunk::StartStep])
                    }
                    StreamPart::Refusal { reason } => {
                        let id = format!("refusal-{refusal_seq}");
                        refusal_seq += 1;
                        step.observe_refusal(id, reason)
                    }
                    StreamPart::Error(_) => {
                        saw_error = true;
                        yield stream_error_chunk();
                        break;
                    }
                    StreamPart::TextStart { id } => {
                        step.model_chunks(siumai_core::LanguageStreamEvent::TextStart { id })
                    }
                    StreamPart::TextDelta { id, delta } => {
                        step.model_chunks(siumai_core::LanguageStreamEvent::TextDelta { id, delta })
                    }
                    StreamPart::TextEnd { id } => {
                        step.model_chunks(siumai_core::LanguageStreamEvent::TextEnd { id })
                    }
                    StreamPart::ReasoningStart { id } => {
                        step.model_chunks(siumai_core::LanguageStreamEvent::ReasoningStart { id })
                    }
                    StreamPart::ReasoningDelta { id, delta } => step
                        .model_chunks(siumai_core::LanguageStreamEvent::ReasoningDelta { id, delta }),
                    StreamPart::ReasoningEnd { id } => {
                        step.model_chunks(siumai_core::LanguageStreamEvent::ReasoningEnd { id })
                    }
                    StreamPart::ToolInputStart { id, name, owner } => step.model_chunks(
                        siumai_core::LanguageStreamEvent::ToolInputStart { id, name, owner },
                    ),
                    StreamPart::ToolInputDelta { id, delta } => step
                        .model_chunks(siumai_core::LanguageStreamEvent::ToolInputDelta { id, delta }),
                    StreamPart::ToolCall(call) => {
                        let mut chunks = Vec::new();
                        step.publish_call(call, &mut chunks).map(|()| chunks)
                    }
                    StreamPart::ToolResult(result) => {
                        step.record_or_publish_result(result, run::ResultSource::Local)
                    }
                    StreamPart::Citation(citation) => {
                        step.model_chunks(siumai_core::LanguageStreamEvent::Citation(citation))
                    }
                    StreamPart::StepFinish { record, .. } => step.finish(&record).map(|mut chunks| {
                        chunks.push(UiMessageChunk::FinishStep);
                        chunks
                    }),
                    _ => continue,
                };
                match chunks {
                    Ok(chunks) => {
                        for chunk in chunks {
                            yield chunk;
                        }
                    }
                    Err(_) => {
                        saw_error = true;
                        yield stream_error_chunk();
                        break;
                    }
                }
            }
        }

        if saw_error {
            return;
        }

        // Run final validation (and optional structured-output repair) before
        // signaling success to the browser client. When `repair_once()` repaired
        // invalid initial output, project the validated repaired text in a final
        // step before `Finish` so the browser receives consistent validated content.
        match stream.finish().await {
            Ok(result) => {
                if result.was_repaired && !result.text.is_empty() {
                    let id = "repair-0".to_owned();
                    yield UiMessageChunk::StartStep;
                    yield UiMessageChunk::TextStart { id: id.clone() };
                    yield UiMessageChunk::TextDelta {
                        id: id.clone(),
                        delta: result.text,
                    };
                    yield UiMessageChunk::TextEnd { id };
                    yield UiMessageChunk::FinishStep;
                }
                yield UiMessageChunk::Finish {
                    finish_reason: Some(ui_finish_reason(&result.finish_reason).to_owned()),
                    message_metadata: None,
                };
            }
            Err(_) => yield stream_error_chunk(),
        };
    })
}

/// Stream a runtime response to `useChat` using the default message options.
#[cfg(feature = "axum")]
pub fn into_ui_message_sse_response<O: Send + 'static>(
    stream: StreamText<O>,
) -> axum::response::Response {
    into_ui_message_sse_response_with_options(stream, UiStreamOptions::default())
}

/// Stream a runtime response to `useChat` with an optional message ID and metadata.
#[cfg(feature = "axum")]
pub fn into_ui_message_sse_response_with_options<O: Send + 'static>(
    stream: StreamText<O>,
    options: UiStreamOptions,
) -> axum::response::Response {
    chunks_response(project_stream_text_to_ui_chunks(stream, options))
}

/// Stream a runtime run to `useChat`, including pending local tool approvals.
#[cfg(feature = "axum")]
pub fn into_run_ui_message_sse_response(
    stream: siumai_runtime::RunStream,
    options: UiStreamOptions,
) -> axum::response::Response {
    chunks_response(project_run_stream_to_ui_chunks(stream, options))
}

#[cfg(feature = "axum")]
fn chunks_response(
    mut chunks: Pin<Box<dyn Stream<Item = UiMessageChunk> + Send>>,
) -> axum::response::Response {
    use std::convert::Infallible;

    use axum::{body::Body, http::HeaderValue};

    let frames = async_stream::stream! {
        while let Some(chunk) = chunks.next().await {
            match encode_ui_message_chunk_sse(&chunk) {
                Ok(frame) => yield Ok::<_, Infallible>(frame),
                Err(_) => {
                    yield Ok(concat!(
                        "data: ",
                        r#"{"type":"error","errorText":"The response could not be encoded."}"#,
                        "\n\n"
                    ).to_owned());
                    break;
                }
            }
        }
        yield Ok(UI_MESSAGE_STREAM_DONE.to_owned());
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
    }
}

fn tool_input_chunk(call: ToolCall) -> UiMessageChunk {
    let call = call.into_parts();
    UiMessageChunk::ToolInputAvailable {
        tool_call_id: call.id,
        tool_name: call.name,
        input: call.input.into_value(),
        provider_executed: provider_executed(&call.owner),
    }
}

fn citation_chunk(citation: Citation) -> Option<UiMessageChunk> {
    Some(UiMessageChunk::SourceUrl {
        source_id: citation.source_id,
        url: citation.url?,
        title: citation.title,
    })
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
            UiMessageChunk::ReasoningStart { id: id.clone() },
            UiMessageChunk::ReasoningDelta {
                id: id.clone(),
                delta: text,
            },
            UiMessageChunk::ReasoningEnd { id },
        ]
    } else {
        [
            UiMessageChunk::TextStart { id: id.clone() },
            UiMessageChunk::TextDelta {
                id: id.clone(),
                delta: text,
            },
            UiMessageChunk::TextEnd { id },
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

fn tool_result_chunk(result: ToolResult) -> UiMessageChunk {
    let tool_call_id = result.call_id;
    match result.outcome {
        ToolOutcome::Success { value } => UiMessageChunk::ToolOutputAvailable {
            tool_call_id,
            output: value,
            provider_executed: None,
        },
        ToolOutcome::Denied { .. } => UiMessageChunk::ToolOutputDenied { tool_call_id },
        _ => UiMessageChunk::ToolOutputError {
            tool_call_id,
            error_text: TOOL_EXECUTION_FAILED_TEXT.to_owned(),
            provider_executed: None,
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

// Count a lower bound on the bytes while checking the depth before using serde_json's serializer.
fn json_value_within_limits(value: &Value, remaining: &mut usize, depth: usize) -> bool {
    if depth >= MAX_JSON_DEPTH || *remaining == 0 {
        return false;
    }
    *remaining -= 1;
    match value {
        Value::String(text) => {
            let Some(remaining_bytes) = remaining.checked_sub(text.len()) else {
                return false;
            };
            *remaining = remaining_bytes;
            true
        }
        Value::Array(values) => values
            .iter()
            .all(|value| json_value_within_limits(value, remaining, depth + 1)),
        Value::Object(values) => values
            .values()
            .all(|value| json_value_within_limits(value, remaining, depth + 1)),
        _ => true,
    }
}
