use std::collections::BTreeSet;
use std::fmt;

use base64::Engine as _;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    ContentPart, InvalidToolCall, MediaData, MediaPart, Message, MessageRole,
    MessageValidationError, ToolCall, ToolOutcome, ToolResult,
};

use crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES;

use crate::json::json_size;

use super::{
    TOOL_EXECUTION_FAILED_TEXT, UiSteeringPart, UiToolInputEncoding, deserialize_data_type,
    deserialize_present_json, serialize_data_type,
};

const MAX_MESSAGES: usize = 1024;
const MAX_PARTS_PER_MESSAGE: usize = 256;
const MAX_MESSAGE_ID_BYTES: usize = 512;
const MAX_INLINE_DATA_BYTES: usize = DEFAULT_REQUEST_BODY_LIMIT_BYTES;
const TOOL_EXECUTION_DENIED_TEXT: &str = "Tool execution was denied.";

/// A message submitted by `useChat`. UI metadata is retained for round trips.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct UiMessage {
    pub id: String,
    pub role: UiMessageRole,
    #[serde(
        default,
        deserialize_with = "deserialize_present_json",
        skip_serializing_if = "Option::is_none"
    )]
    pub metadata: Option<Value>,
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
#[non_exhaustive]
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
        #[serde(rename = "providerMetadata", skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    StepStart,
    SourceUrl {
        #[serde(rename = "sourceId")]
        source_id: String,
        url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(rename = "providerMetadata", skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    SourceDocument {
        #[serde(rename = "sourceId")]
        source_id: String,
        #[serde(rename = "mediaType")]
        media_type: String,
        title: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
        #[serde(rename = "providerMetadata", skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    ReasoningFile {
        #[serde(rename = "mediaType")]
        media_type: String,
        url: String,
        #[serde(rename = "providerMetadata", skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    Custom {
        kind: String,
        #[serde(rename = "providerMetadata", skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<Value>,
    },
    SteeringMessage {
        id: String,
        parts: Vec<UiSteeringPart>,
    },
    #[serde(untagged)]
    Data {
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
    },
    /// A `tool-<name>` or `dynamic-tool` part with a tool invocation.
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
        /// Optional approval metadata, boxed to keep ordinary message parts small.
        #[serde(skip_serializing_if = "Option::is_none")]
        approval: Option<Box<UiToolApproval>>,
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
            Self::SourceDocument { .. } => "SourceDocument",
            Self::ReasoningFile { .. } => "ReasoningFile",
            Self::Custom { .. } => "Custom",
            Self::SteeringMessage { .. } => "SteeringMessage",
            Self::Data { .. } => "Data",
            Self::Tool { .. } => "Tool",
        })
    }
}

/// The approval data carried by a `useChat` tool part.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiToolApproval {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approved: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl fmt::Debug for UiToolApproval {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UiToolApproval")
            .finish_non_exhaustive()
    }
}

/// An untrusted approval decision submitted by the browser.
#[derive(Clone, PartialEq, Eq)]
pub struct UiApprovalDecision {
    pub approval_id: String,
    pub tool_call_id: String,
    pub tool_name: String,
    pub approved: bool,
    pub reason: Option<String>,
}

impl fmt::Debug for UiApprovalDecision {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UiApprovalDecision")
            .finish_non_exhaustive()
    }
}

/// States of a tool invocation carried in UI history.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "kebab-case")]
#[non_exhaustive]
pub enum UiToolState {
    InputStreaming {
        #[serde(
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        input: Option<Value>,
        #[serde(default, rename = "rawInput", skip_serializing_if = "Option::is_none")]
        raw_input: Option<String>,
        #[serde(
            default,
            rename = "inputEncoding",
            skip_serializing_if = "Option::is_none"
        )]
        input_encoding: Option<UiToolInputEncoding>,
    },
    InputAvailable {
        #[serde(default)]
        input: Value,
    },
    ApprovalRequested {
        #[serde(default)]
        input: Value,
    },
    ApprovalResponded {
        #[serde(default)]
        input: Value,
    },
    OutputAvailable {
        #[serde(default)]
        input: Value,
        #[serde(default)]
        output: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        preliminary: Option<bool>,
    },
    OutputError {
        #[serde(
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        input: Option<Value>,
        #[serde(
            rename = "rawInput",
            default,
            deserialize_with = "deserialize_present_json",
            skip_serializing_if = "Option::is_none"
        )]
        raw_input: Option<Value>,
        #[serde(rename = "errorText")]
        error_text: String,
    },
    OutputDenied {
        #[serde(default)]
        input: Value,
    },
}

impl fmt::Debug for UiToolState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InputStreaming { .. } => "InputStreaming",
            Self::InputAvailable { .. } => "InputAvailable",
            Self::ApprovalRequested { .. } => "ApprovalRequested",
            Self::ApprovalResponded { .. } => "ApprovalResponded",
            Self::OutputAvailable { .. } => "OutputAvailable",
            Self::OutputError { .. } => "OutputError",
            Self::OutputDenied { .. } => "OutputDenied",
        })
    }
}

impl UiToolState {
    fn input(&self) -> Option<&Value> {
        match self {
            Self::InputStreaming { .. } => None,
            Self::InputAvailable { input }
            | Self::ApprovalRequested { input }
            | Self::ApprovalResponded { input }
            | Self::OutputAvailable { input, .. }
            | Self::OutputDenied { input } => Some(input),
            Self::OutputError {
                input, raw_input, ..
            } => input.as_ref().or(raw_input.as_ref()),
        }
    }

    fn outcome(&self, approved: Option<bool>) -> Option<ToolOutcome> {
        match self {
            Self::ApprovalResponded { .. } if approved == Some(false) => Some(denied_outcome()),
            Self::InputStreaming { .. }
            | Self::InputAvailable { .. }
            | Self::ApprovalRequested { .. }
            | Self::ApprovalResponded { .. }
            | Self::OutputAvailable {
                preliminary: Some(true),
                ..
            } => None,
            Self::OutputAvailable { output, .. } => Some(ToolOutcome::Success {
                value: output.clone(),
            }),
            Self::OutputError { .. } => Some(ToolOutcome::ExecutionFailed {
                message: TOOL_EXECUTION_FAILED_TEXT.to_owned(),
                retryable: false,
                details: None,
            }),
            Self::OutputDenied { .. } => Some(denied_outcome()),
        }
    }
}

fn denied_outcome() -> ToolOutcome {
    ToolOutcome::Denied {
        reason: TOOL_EXECUTION_DENIED_TEXT.to_owned(),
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
    #[error("UI message {message_index} has invalid approval data at part index {part_index}")]
    InvalidApproval {
        message_index: usize,
        part_index: usize,
    },
    #[error("UI message {message_index} violates the model message contract")]
    InvalidModelMessage {
        message_index: usize,
        #[source]
        source: MessageValidationError,
    },
}

/// Extract local `approval-responded` decisions in message and part order.
///
/// History receives the same size and nesting checks as model conversion. The
/// host must associate each emitted approval ID with its pending run, step,
/// and frozen call. Verify the association and authenticate the actor with a
/// [`crate::ServerTrustContext`] and [`crate::TrustedApprovalDecider`] before
/// honoring a decision. Use the host's frozen tool input for execution.
///
/// ```
/// use siumai_server::{UiMessage, extract_ui_approval_decisions};
///
/// let history: Vec<UiMessage> = serde_json::from_str(r#"[{
///     "id": "msg-1", "role": "assistant", "parts": [{
///         "type": "tool-lookup", "state": "approval-responded",
///         "toolCallId": "call-1", "input": {},
///         "approval": {"id": "approval-1", "approved": true}
///     }]
/// }]"#)?;
/// let decisions = extract_ui_approval_decisions(&history)?;
/// assert!(decisions[0].approved);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn extract_ui_approval_decisions(
    messages: &[UiMessage],
) -> Result<Vec<UiApprovalDecision>, UiMessageError> {
    validate_history_limits(messages)?;
    let mut decisions = Vec::new();
    let mut approval_ids = BTreeSet::new();
    for (message_index, message) in messages.iter().enumerate() {
        let mut call_ids = BTreeSet::new();
        for (part_index, part) in message.parts.iter().enumerate() {
            if matches!(part, UiMessagePart::StepStart) {
                call_ids.clear();
                continue;
            }
            let UiMessagePart::Tool {
                kind,
                tool_name,
                tool_call_id,
                provider_executed,
                approval,
                state: UiToolState::ApprovalRequested { .. } | UiToolState::ApprovalResponded { .. },
            } = part
            else {
                continue;
            };
            let invalid = || UiMessageError::InvalidApproval {
                message_index,
                part_index,
            };
            let approval = approval.as_ref().ok_or_else(invalid)?;
            let name = tool_part_name(kind, tool_name.as_deref()).ok_or_else(invalid)?;
            if message.role != UiMessageRole::Assistant
                || *provider_executed == Some(true)
                || !approval_ids.insert(&approval.id)
                || !call_ids.insert(tool_call_id)
            {
                return Err(invalid());
            }
            ToolCall::local(tool_call_id, name, Value::Null).map_err(|_| invalid())?;
            if let Some(approved) = approval.approved {
                decisions.push(UiApprovalDecision {
                    approval_id: approval.id.clone(),
                    tool_call_id: tool_call_id.clone(),
                    tool_name: name.to_owned(),
                    approved,
                    reason: approval.reason.clone(),
                });
            }
        }
    }
    Ok(decisions)
}

/// Convert `useChat` history into canonical messages under the default request byte limit.
///
/// Assistant steps preserve local tool calls and put their results in separate tool messages.
/// Pending approvals are omitted. Denied approvals produce a tool result
/// with a fixed public reason.
/// Citations, custom data, reasoning files, in-progress tool calls, and provider-executed
/// hosted tool parts (`providerExecuted: true`) are omitted from portable client history so
/// multi-turn conversations after hosted tool invocations continue cleanly without leaking
/// orphaned local function calls. The caller decides which client history it trusts.
pub fn convert_ui_messages_to_model_messages(
    messages: &[UiMessage],
) -> Result<Vec<Message>, UiMessageError> {
    validate_history_limits(messages)?;
    let mut output = Vec::with_capacity(messages.len());
    let mut inline_data_remaining = MAX_INLINE_DATA_BYTES;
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
                if matches!(part, UiMessagePart::Data { .. }) {
                    continue;
                }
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
                    ..
                } => {
                    let data = parse_ui_file_data(
                        media_type,
                        url,
                        &mut inline_data_remaining,
                        message_index,
                        part_index,
                    )?;
                    content.push(ContentPart::Media(MediaPart {
                        media_type: media_type.clone(),
                        data,
                        name: filename.clone(),
                    }));
                }
                UiMessagePart::StepStart if role == MessageRole::Assistant => {
                    append_block(role, &mut content, &mut results, &mut output, message_index)?;
                }
                UiMessagePart::Data { .. } => {}
                UiMessagePart::SourceUrl { .. }
                | UiMessagePart::SourceDocument { .. }
                | UiMessagePart::ReasoningFile { .. }
                | UiMessagePart::Custom { .. }
                    if role == MessageRole::Assistant => {}
                UiMessagePart::SteeringMessage { parts, .. } if role == MessageRole::Assistant => {
                    append_block(role, &mut content, &mut results, &mut output, message_index)?;
                    let mut steering = Vec::new();
                    for part in parts {
                        steering.push(match part {
                            UiSteeringPart::Text { text, .. } => ContentPart::text(text),
                            UiSteeringPart::File {
                                media_type,
                                url,
                                filename,
                                ..
                            } => {
                                let data = parse_ui_file_data(
                                    media_type,
                                    url,
                                    &mut inline_data_remaining,
                                    message_index,
                                    part_index,
                                )?;
                                ContentPart::Media(MediaPart {
                                    media_type: media_type.clone(),
                                    data,
                                    name: filename.clone(),
                                })
                            }
                        });
                    }
                    append_block(
                        MessageRole::User,
                        &mut steering,
                        &mut results,
                        &mut output,
                        message_index,
                    )?;
                }
                UiMessagePart::Tool {
                    kind,
                    tool_name,
                    tool_call_id,
                    provider_executed,
                    approval,
                    state,
                } if role == MessageRole::Assistant => {
                    let name = tool_part_name(kind, tool_name.as_deref()).ok_or(invalid_part)?;
                    if *provider_executed == Some(true) {
                        // Hosted / provider-executed tool invocations carry no portable local
                        // tool-result contract in browser UI history; omit them so follow-up
                        // turns preserve surrounding assistant text and local tools cleanly.
                        continue;
                    }
                    let Some(input) = state.input() else { continue };
                    let approved = approval.as_ref().and_then(|approval| approval.approved);
                    if matches!(
                        state,
                        UiToolState::ApprovalRequested { .. }
                            | UiToolState::OutputAvailable {
                                preliminary: Some(true),
                                ..
                            }
                    ) {
                        continue;
                    }
                    let call =
                        ToolCall::local(tool_call_id, name, input.clone()).map_err(|source| {
                            UiMessageError::InvalidToolCall {
                                message_index,
                                part_index,
                                source,
                            }
                        })?;
                    if let Some(outcome) = state.outcome(approved) {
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

fn tool_part_name<'a>(kind: &'a str, name: Option<&'a str>) -> Option<&'a str> {
    match kind {
        "dynamic-tool" => name,
        tag => tag.strip_prefix("tool-"),
    }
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
        for (part_index, part) in message.parts.iter().enumerate() {
            if let UiMessagePart::Tool {
                state, approval, ..
            } = part
            {
                let valid_state = match state {
                    UiToolState::InputStreaming { .. } | UiToolState::InputAvailable { .. } => {
                        approval.is_none()
                    }
                    UiToolState::ApprovalRequested { .. } => {
                        approval.as_ref().is_some_and(|a| a.approved.is_none())
                    }
                    UiToolState::ApprovalResponded { .. } => {
                        approval.as_ref().is_some_and(|a| a.approved.is_some())
                    }
                    UiToolState::OutputAvailable { .. } | UiToolState::OutputError { .. } => {
                        approval.as_ref().is_none_or(|a| a.approved == Some(true))
                    }
                    UiToolState::OutputDenied { .. } => {
                        approval.as_ref().is_none_or(|a| a.approved == Some(false))
                    }
                };
                if !valid_state
                    || approval.as_ref().is_some_and(|a| {
                        a.id.len() > MAX_MESSAGE_ID_BYTES
                            || a.id.trim().is_empty()
                            || a.id.chars().any(char::is_control)
                    })
                {
                    return Err(UiMessageError::InvalidApproval {
                        message_index,
                        part_index,
                    });
                }
            }
        }
    }
    json_size(messages, DEFAULT_REQUEST_BODY_LIMIT_BYTES)
        .map(|_| ())
        .map_err(|_| UiMessageError::JsonLimit)
}

fn parse_ui_file_data(
    declared_media_type: &str,
    url: &str,
    inline_data_remaining: &mut usize,
    message_index: usize,
    part_index: usize,
) -> Result<MediaData, UiMessageError> {
    let invalid_part = || UiMessageError::InvalidPart {
        message_index,
        part_index,
    };
    if !is_valid_media_type(declared_media_type) || url.chars().any(char::is_control) {
        return Err(invalid_part());
    }
    let Some((scheme, rest)) = url.split_once(':') else {
        return Err(invalid_part());
    };
    if scheme.eq_ignore_ascii_case("data") {
        let bytes = decode_data_url(
            declared_media_type,
            rest,
            inline_data_remaining,
            message_index,
            part_index,
        )?;
        return Ok(MediaData::Bytes(bytes));
    }
    if (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
        && rest
            .strip_prefix("//")
            .and_then(|authority_and_path| authority_and_path.split(['/', '?', '#']).next())
            .is_some_and(|authority| {
                !authority.is_empty() && !authority.contains(char::is_whitespace)
            })
    {
        return Ok(MediaData::Url(url.to_owned()));
    }
    Err(invalid_part())
}

pub(super) fn is_valid_media_type(media_type: &str) -> bool {
    let base = media_type.split(';').next().unwrap_or("").trim();
    if media_type.chars().any(char::is_control) {
        return false;
    }
    let Some((kind, subtype)) = base.split_once('/') else {
        return false;
    };
    !kind.is_empty()
        && !subtype.is_empty()
        && !kind.contains(char::is_whitespace)
        && !subtype.contains(char::is_whitespace)
        && !subtype.contains('/')
}

fn normalize_media_essence(media_type: &str) -> &str {
    media_type.split(';').next().unwrap_or("").trim()
}

fn decode_data_url(
    declared_media_type: &str,
    rest: &str,
    inline_data_remaining: &mut usize,
    message_index: usize,
    part_index: usize,
) -> Result<Bytes, UiMessageError> {
    let invalid_part = || UiMessageError::InvalidPart {
        message_index,
        part_index,
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(invalid_part());
    };
    let mut is_base64 = false;
    let mut url_media_type: Option<&str> = None;
    for (idx, segment) in meta.split(';').enumerate() {
        let trimmed = segment.trim();
        if idx == 0 {
            if !trimmed.is_empty() {
                if !is_valid_media_type(trimmed) {
                    return Err(invalid_part());
                }
                url_media_type = Some(trimmed);
            }
        } else if trimmed.eq_ignore_ascii_case("base64") {
            if is_base64 {
                return Err(invalid_part());
            }
            is_base64 = true;
        } else if trimmed.contains('=') {
            // Optional RFC 2397 parameter such as `charset=utf-8`.
            let (k, v) = trimmed.split_once('=').ok_or_else(invalid_part)?;
            if k.trim().is_empty() || v.trim().is_empty() {
                return Err(invalid_part());
            }
        } else {
            return Err(invalid_part());
        }
    }

    if let Some(url_mt) = url_media_type
        && !normalize_media_essence(url_mt)
            .eq_ignore_ascii_case(normalize_media_essence(declared_media_type))
    {
        return Err(invalid_part());
    }

    let decoded = if is_base64 {
        let base64_bytes: Vec<u8> = if payload.contains('%') {
            decode_percent_encoded(payload, DEFAULT_REQUEST_BODY_LIMIT_BYTES, invalid_part)?
        } else {
            payload.as_bytes().to_vec()
        };
        let estimated_max = base64_bytes.len() / 4 * 3 + 3;
        if estimated_max > *inline_data_remaining + 3 {
            return Err(UiMessageError::JsonLimit);
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&base64_bytes)
            .map_err(|_| invalid_part())?;
        if bytes.len() > *inline_data_remaining {
            return Err(UiMessageError::JsonLimit);
        }
        bytes
    } else {
        decode_percent_encoded(payload, *inline_data_remaining, invalid_part)?
    };

    *inline_data_remaining -= decoded.len();
    Ok(Bytes::from(decoded))
}

fn decode_percent_encoded(
    input: &str,
    limit: usize,
    invalid_part: impl Fn() -> UiMessageError,
) -> Result<Vec<u8>, UiMessageError> {
    let raw = input.as_bytes();
    let mut out = Vec::with_capacity(raw.len().min(limit));
    let mut i = 0;
    while i < raw.len() {
        if out.len() >= limit {
            return Err(UiMessageError::JsonLimit);
        }
        if raw[i] == b'%' {
            if i + 2 >= raw.len() {
                return Err(invalid_part());
            }
            let hi = hex_nibble(raw[i + 1]).ok_or_else(&invalid_part)?;
            let lo = hex_nibble(raw[i + 2]).ok_or_else(&invalid_part)?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
