use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::Error;

pub use siumai_protocol_openai::responses::ResponsesVideoExecution as OpenAiVideoReadExecution;

/// The Responses tool for reading metadata, frames, and audio from a video reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiVideoReadTool {
    pub execution: OpenAiVideoReadExecution,
}

impl OpenAiVideoReadTool {
    pub const fn new(execution: OpenAiVideoReadExecution) -> Self {
        Self { execution }
    }

    pub const fn server() -> Self {
        Self::new(OpenAiVideoReadExecution::Server)
    }

    pub const fn client() -> Self {
        Self::new(OpenAiVideoReadExecution::Client)
    }
}

pub(crate) fn tool_type(tool: &Value) -> Option<&str> {
    tool.get("type").and_then(Value::as_str)
}

pub(crate) fn enabled_multi_agent(body: &Value) -> bool {
    body["multi_agent"]["enabled"].as_bool() == Some(true)
}

fn requires_client(tool: &Value) -> bool {
    match tool_type(tool) {
        Some(
            "function"
            | "custom"
            | "computer"
            | "computer_use_preview"
            | "local_shell"
            | "apply_patch",
        ) => true,
        Some("shell") => tool["environment"]["type"].as_str() == Some("local"),
        Some("mcp") => tool["require_approval"].as_str() != Some("never"),
        Some("namespace") => tool["tools"]
            .as_array()
            .is_some_and(|tools| tools.iter().any(requires_client)),
        _ => tool["execution"].as_str() == Some("client"),
    }
}

fn input_array(input: &Value) -> impl Iterator<Item = &Value> {
    input.as_array().into_iter().flatten()
}

fn video_references(input: &Value) -> impl Iterator<Item = &Value> {
    input_array(input)
        .flat_map(|message| std::iter::once(message).chain(input_array(&message["content"])))
        .filter(|part| tool_type(part) == Some("input_video_reference"))
}

fn is_video_item(item: &Value) -> bool {
    matches!(
        tool_type(item),
        Some(
            "video_metadata_call"
                | "video_metadata_call_output"
                | "video_read_call"
                | "video_read_call_output"
        )
    )
}

pub(crate) fn has_video_input(input: &Value) -> bool {
    video_references(input).next().is_some() || input_array(input).any(is_video_item)
}

/// Check the provider's video rules on the final wire request, including raw tools and history.
pub(crate) fn validate_video_request(
    body: &Value,
    native_http: bool,
    previous_execution: Option<OpenAiVideoReadExecution>,
) -> Result<(), Error> {
    let tools = &body["tools"];
    let mut video_tools = input_array(tools).filter(|tool| tool_type(tool) == Some("video_read"));
    let Some(tool) = video_tools.next() else {
        if previous_execution.is_some() || has_video_input(&body["input"]) {
            return Err(Error::invalid_input(
                "OpenAI video references and video history require the video_read tool",
            ));
        }
        return Ok(());
    };
    if video_tools.next().is_some() {
        return Err(Error::invalid_input(
            "OpenAI Responses accepts at most one video_read tool",
        ));
    }
    let execution = match tool["execution"].as_str() {
        Some("server") => OpenAiVideoReadExecution::Server,
        Some("client") => OpenAiVideoReadExecution::Client,
        _ => {
            return Err(Error::invalid_input(
                "OpenAI video_read requires server or client execution",
            ));
        }
    };
    match execution {
        OpenAiVideoReadExecution::Client if !native_http => {
            return Err(Error::unsupported(
                "OpenAI client video_read requires native HTTP continuation through OpenAiResponsesInput",
            ));
        }
        OpenAiVideoReadExecution::Server
            if enabled_multi_agent(body) || input_array(tools).any(requires_client) =>
        {
            return Err(Error::unsupported(
                "OpenAI server video_read cannot be used with client-handled tools or enabled multi_agent",
            ));
        }
        _ => {}
    }
    if !body["conversation"].is_null() {
        return Err(Error::unsupported(
            "OpenAI video_read does not support Conversations",
        ));
    }
    let input = &body["input"];
    if body["background"].as_bool() == Some(true)
        && (body["store"].as_bool() != Some(false)
            || body.get("previous_response_id").is_some()
            || input_array(input).next().is_none())
    {
        return Err(Error::invalid_input(
            "OpenAI background video_read requires store: false, inline input history, and omission of previous_response_id",
        ));
    }
    if previous_execution.is_some_and(|previous| previous != execution)
        || video_references(input)
            .chain(input_array(input).filter(|item| is_video_item(item)))
            .any(|item| item["execution"].as_str() != Some(execution.as_str()))
    {
        return Err(Error::invalid_input(
            "OpenAI video input and history must match the video_read execution mode",
        ));
    }
    if input_array(input).any(|message| {
        tool_type(message) == Some("input_video_reference")
            || (message["role"].as_str() != Some("user")
                && input_array(&message["content"])
                    .any(|part| tool_type(part) == Some("input_video_reference")))
    }) {
        return Err(Error::invalid_input(
            "OpenAI video references must be content parts in a user message",
        ));
    }
    Ok(())
}
