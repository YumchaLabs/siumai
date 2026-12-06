use std::collections::BTreeSet;
use std::{fmt, io};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    ContentPart, InvalidToolCall, MediaData, MediaPart, Message, MessageRole,
    MessageValidationError, ToolCall, ToolOutcome, ToolResult,
};

use crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES;

use super::{TOOL_EXECUTION_FAILED_TEXT, json_value_within_limits, write_bounded_json};

const MAX_MESSAGES: usize = 1024;
const MAX_PARTS_PER_MESSAGE: usize = 256;
const MAX_MESSAGE_ID_BYTES: usize = 512;

/// A message submitted by `useChat`. Additional UI metadata is ignored.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct UiMessage {
    pub id: String,
    pub role: UiMessageRole,
    #[serde(default)]
    pub parts: Vec<UiMessagePart>,
    /// Legacy text used when `parts` is empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

impl fmt::Debug for UiMessage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UiMessage")
            .field("role", &self.role)
            .field("part_count", &self.parts.len())
            .finish_non_exhaustive()
    }
}

/// Roles carried by the `useChat` request payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UiMessageRole {
    System,
    User,
    Assistant,
}

/// Browser message parts supported by the history converter.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum UiMessagePart {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
    },
    File {
        #[serde(rename = "mediaType")]
        media_type: String,
        url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
    },
    StepStart,
    SourceUrl {
        #[serde(rename = "sourceId")]
        source_id: String,
        url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    /// A `tool-<name>` or `dynamic-tool` part with a local tool invocation.
    #[serde(untagged)]
    Tool {
        #[serde(rename = "type")]
        kind: String,
        #[serde(rename = "toolName", skip_serializing_if = "Option::is_none")]
        tool_name: Option<String>,
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(rename = "providerExecuted", skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(flatten)]
        state: UiToolState,
    },
}

impl fmt::Debug for UiMessagePart {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Text { .. } => "Text",
            Self::Reasoning { .. } => "Reasoning",
            Self::File { .. } => "File",
            Self::StepStart => "StepStart",
            Self::SourceUrl { .. } => "SourceUrl",
            Self::Tool { .. } => "Tool",
        })
    }
}

/// States of a local tool invocation carried in UI history.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "kebab-case")]
pub enum UiToolState {
    InputStreaming,
    InputAvailable {
        input: Value,
    },
    OutputAvailable {
        input: Value,
        output: Value,
    },
    OutputError {
        input: Value,
        #[serde(rename = "errorText")]
        error_text: String,
    },
    OutputDenied {
        input: Value,
    },
}

impl fmt::Debug for UiToolState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InputStreaming => "InputStreaming",
            Self::InputAvailable { .. } => "InputAvailable",
            Self::OutputAvailable { .. } => "OutputAvailable",
            Self::OutputError { .. } => "OutputError",
            Self::OutputDenied { .. } => "OutputDenied",
        })
    }
}

impl UiToolState {
    fn input(&self) -> Option<&Value> {
        match self {
            Self::InputStreaming => None,
            Self::InputAvailable { input }
            | Self::OutputAvailable { input, .. }
            | Self::OutputError { input, .. }
            | Self::OutputDenied { input } => Some(input),
        }
    }

    fn outcome(&self) -> Option<ToolOutcome> {
        match self {
            Self::InputStreaming | Self::InputAvailable { .. } => None,
            Self::OutputAvailable { output, .. } => Some(ToolOutcome::Success {
                value: output.clone(),
            }),
            Self::OutputError { .. } => Some(ToolOutcome::ExecutionFailed {
                message: TOOL_EXECUTION_FAILED_TEXT.to_owned(),
                retryable: false,
                details: None,
            }),
            Self::OutputDenied { .. } => Some(ToolOutcome::Denied {
                reason: "The tool execution was denied.".to_owned(),
            }),
        }
    }
}

/// A UI history payload that cannot be converted into model messages.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum UiMessageError {
    #[error("UI history exceeds the limit of {MAX_MESSAGES} messages")]
    TooManyMessages,
    #[error("UI message {message_index} exceeds the limit of {MAX_PARTS_PER_MESSAGE} parts")]
    TooManyParts { message_index: usize },
    #[error("UI history exceeds the JSON size or nesting limit")]
    JsonLimit,
    #[error("invalid or duplicate ID for UI message {message_index}")]
    InvalidMessageId { message_index: usize },
    #[error("UI message {message_index} requires parts or legacy content")]
    MissingContent { message_index: usize },
    #[error("UI message {message_index} has an invalid part at index {part_index}")]
    InvalidPart {
        message_index: usize,
        part_index: usize,
    },
    #[error("UI message {message_index} has an invalid tool call at part index {part_index}")]
    InvalidToolCall {
        message_index: usize,
        part_index: usize,
        #[source]
        source: InvalidToolCall,
    },
    #[error("UI message {message_index} violates the model message contract")]
    InvalidModelMessage {
        message_index: usize,
        #[source]
        source: MessageValidationError,
    },
}

/// Convert `useChat` history into canonical messages under the default request byte limit.
///
/// Assistant steps preserve tool calls and put their results in separate tool messages.
/// Citations and in-progress tool inputs are display-only. Provider-executed tools
/// require provider-native history and cannot be converted here. This conversion
/// prepares model history. The caller decides which client history it trusts.
pub fn convert_ui_messages_to_model_messages(
    messages: &[UiMessage],
) -> Result<Vec<Message>, UiMessageError> {
    validate_history_limits(messages)?;
    let mut output = Vec::with_capacity(messages.len());
    for (message_index, message) in messages.iter().enumerate() {
        let role = match message.role {
            UiMessageRole::User => MessageRole::User,
            UiMessageRole::Assistant => MessageRole::Assistant,
            UiMessageRole::System => MessageRole::System,
        };

        if message.parts.is_empty() {
            let content = message
                .content
                .as_deref()
                .ok_or(UiMessageError::MissingContent { message_index })?;
            output.push(Message::text(role, content));
            continue;
        }

        if role == MessageRole::System {
            let mut text = String::new();
            for (part_index, part) in message.parts.iter().enumerate() {
                let UiMessagePart::Text { text: part_text } = part else {
                    return Err(UiMessageError::InvalidPart {
                        message_index,
                        part_index,
                    });
                };
                text.push_str(part_text);
            }
            output.push(Message::system(text));
            continue;
        }

        let mut content = Vec::new();
        let mut results = Vec::new();
        for (part_index, part) in message.parts.iter().enumerate() {
            let invalid_part = UiMessageError::InvalidPart {
                message_index,
                part_index,
            };
            match part {
                UiMessagePart::Text { text } => {
                    content.push(ContentPart::Text { text: text.clone() });
                }
                UiMessagePart::Reasoning { text } => {
                    content.push(ContentPart::Reasoning { text: text.clone() });
                }
                UiMessagePart::File {
                    media_type,
                    url,
                    filename,
                } => {
                    if media_type.trim().is_empty()
                        || media_type.chars().any(char::is_control)
                        || !is_file_url(url)
                    {
                        return Err(invalid_part);
                    }
                    content.push(ContentPart::Media(MediaPart {
                        media_type: media_type.clone(),
                        data: MediaData::Url(url.clone()),
                        name: filename.clone(),
                    }));
                }
                UiMessagePart::StepStart if role == MessageRole::Assistant => {
                    append_block(role, &mut content, &mut results, &mut output, message_index)?;
                }
                UiMessagePart::SourceUrl { .. } if role == MessageRole::Assistant => {}
                UiMessagePart::Tool {
                    kind,
                    tool_name,
                    tool_call_id,
                    provider_executed,
                    state,
                } if role == MessageRole::Assistant => {
                    let name = match kind.as_str() {
                        "dynamic-tool" => tool_name.as_deref(),
                        tag => tag.strip_prefix("tool-"),
                    }
                    .ok_or(invalid_part)?;
                    let Some(input) = state.input() else { continue };
                    if *provider_executed == Some(true) {
                        return Err(UiMessageError::InvalidPart {
                            message_index,
                            part_index,
                        });
                    }
                    let call =
                        ToolCall::local(tool_call_id, name, input.clone()).map_err(|source| {
                            UiMessageError::InvalidToolCall {
                                message_index,
                                part_index,
                                source,
                            }
                        })?;
                    if let Some(outcome) = state.outcome() {
                        results.push(ToolResult {
                            call_id: tool_call_id.clone(),
                            name: name.to_owned(),
                            outcome,
                        });
                    }
                    content.push(ContentPart::ToolCall(call));
                }
                _ => return Err(invalid_part),
            }
        }
        append_block(role, &mut content, &mut results, &mut output, message_index)?;
    }
    Ok(output)
}

fn append_block(
    role: MessageRole,
    content: &mut Vec<ContentPart>,
    results: &mut Vec<ToolResult>,
    output: &mut Vec<Message>,
    message_index: usize,
) -> Result<(), UiMessageError> {
    let invalid_model_message = |source| UiMessageError::InvalidModelMessage {
        message_index,
        source,
    };
    if !content.is_empty() {
        let message = Message::new(role, content.drain(..));
        message.validate().map_err(invalid_model_message)?;
        output.push(message);
    }
    if !results.is_empty() {
        output.push(Message::tool_results(results.drain(..)).map_err(invalid_model_message)?);
    }
    Ok(())
}

fn validate_history_limits(messages: &[UiMessage]) -> Result<(), UiMessageError> {
    if messages.len() > MAX_MESSAGES {
        return Err(UiMessageError::TooManyMessages);
    }

    let mut ids = BTreeSet::new();
    let mut value_limit = DEFAULT_REQUEST_BODY_LIMIT_BYTES;
    for (message_index, message) in messages.iter().enumerate() {
        let id = &message.id;
        if id.len() > MAX_MESSAGE_ID_BYTES
            || id.trim().is_empty()
            || id.chars().any(char::is_control)
            || !ids.insert(id)
        {
            return Err(UiMessageError::InvalidMessageId { message_index });
        }
        if message.parts.len() > MAX_PARTS_PER_MESSAGE {
            return Err(UiMessageError::TooManyParts { message_index });
        }
        for part in &message.parts {
            if let UiMessagePart::Tool { state, .. } = part {
                let output = match state {
                    UiToolState::OutputAvailable { output, .. } => Some(output),
                    _ => None,
                };
                for value in state.input().into_iter().chain(output) {
                    if !json_value_within_limits(value, &mut value_limit, 0) {
                        return Err(UiMessageError::JsonLimit);
                    }
                }
            }
        }
    }
    write_bounded_json(messages, io::sink(), DEFAULT_REQUEST_BODY_LIMIT_BYTES)
        .map_err(|_| UiMessageError::JsonLimit)
}

fn is_file_url(url: &str) -> bool {
    if url.chars().any(char::is_control) {
        return false;
    }
    let Some((scheme, rest)) = url.split_once(':') else {
        return false;
    };
    if scheme.eq_ignore_ascii_case("data") {
        return rest.contains(',');
    }
    if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
        return rest
            .strip_prefix("//")
            .and_then(|authority_and_path| authority_and_path.split(['/', '?', '#']).next())
            .is_some_and(|authority| {
                !authority.is_empty() && !authority.contains(char::is_whitespace)
            });
    }
    false
}
