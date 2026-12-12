use std::collections::BTreeSet;

use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value, json};
use siumai_core::{
    Error, ModelFamily, ProviderOptionBindingRequirement, ProviderOptionError, TypedProviderOptions,
};
use siumai_protocol_openai::responses::{API_MODE_ID, OutputItem, ResponsesVideoExecution};

use super::tools::{CLOCK_TYPE, enabled_multi_agent, tool_type};

/// Deadline window accepted by the persistent reasoning beta.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpenAiPersistentReasoningDeadline {
    #[serde(rename = "24h")]
    TwentyFourHours,
}

impl OpenAiPersistentReasoningDeadline {
    pub const HOURS_24: Self = Self::TwentyFourHours;
}

/// Opt in to the Responses persistent reasoning beta through [`siumai_core::CallOptions`].
/// Add the hosted `clock` tool and leave reasoning effort unset in the final request.
/// Checked raw `reasoning: null` disables this option. A raw `reasoning` object keeps
/// this option unless it explicitly supplies `experimental`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenAiPersistentReasoning {
    deadline: OpenAiPersistentReasoningDeadline,
}

impl OpenAiPersistentReasoning {
    pub const fn new(deadline: OpenAiPersistentReasoningDeadline) -> Self {
        Self { deadline }
    }

    pub const fn deadline(self) -> OpenAiPersistentReasoningDeadline {
        self.deadline
    }
}

impl Serialize for OpenAiPersistentReasoning {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        json!({"reasoning": {"experimental": {"persistent": {"deadline": self.deadline}}}})
            .serialize(serializer)
    }
}

impl TypedProviderOptions for OpenAiPersistentReasoning {
    const NAMESPACE: &'static str = "openai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        ProviderOptionBindingRequirement::Reusable
    }
}

pub(super) fn take_typed_experimental(
    typed: &mut Map<String, Value>,
) -> Result<Option<Value>, ProviderOptionError> {
    let Some(experimental) = typed
        .get_mut("reasoning")
        .and_then(Value::as_object_mut)
        .and_then(|reasoning| reasoning.remove("experimental"))
    else {
        return Ok(None);
    };
    if !experimental
        .as_object()
        .is_some_and(|object| object.len() == 1)
        || !experimental["persistent"]
            .as_object()
            .is_some_and(|object| object.len() == 1)
        || serde_json::from_value::<OpenAiPersistentReasoningDeadline>(
            experimental["persistent"]["deadline"].clone(),
        )
        .is_err()
    {
        return Err(ProviderOptionError::Rejected {
            path: "reasoning.experimental".into(),
            reason: "typed persistent reasoning requires the 24h deadline".into(),
        });
    }
    Ok(Some(experimental))
}

pub(super) fn validate_persistent_reasoning(
    body: &Value,
    previous_output: Option<&[OutputItem]>,
) -> Result<(), Error> {
    let reasoning = &body["reasoning"];
    let persistent = &reasoning["experimental"]["persistent"];
    let input = body["input"].as_array().map_or(&[][..], Vec::as_slice);
    let mut renewals = input.iter().enumerate().filter(|(_, item)| {
        tool_type(item) == Some("configuration_update")
            && !item["reasoning"]["experimental"]["persistent"].is_null()
    });
    if let Some((index, _)) = renewals.next() {
        if persistent.is_null() {
            return Err(Error::invalid_input(
                "OpenAI reasoning deadline renewal requires Persistent Reasoning configuration",
            ));
        }
        if renewals.next().is_some() {
            return Err(Error::invalid_input(
                "OpenAI native input accepts at most one reasoning deadline renewal",
            ));
        }
        validate_renewal_history(&input[..index], previous_output)?;
    }
    if persistent.is_null() {
        return Ok(());
    }
    if persistent["deadline"].as_str() != Some("24h") {
        return Err(Error::invalid_input(
            "OpenAI persistent reasoning requires the 24h deadline",
        ));
    }
    if !reasoning["effort"].is_null() {
        return Err(Error::invalid_input(
            "OpenAI persistent reasoning cannot be combined with reasoning.effort",
        ));
    }
    let choice = &body["tool_choice"];
    if !body["tools"]
        .as_array()
        .is_some_and(|tools| tools.iter().any(|tool| tool_type(tool) == Some(CLOCK_TYPE)))
        || !(choice.is_null()
            || matches!(choice.as_str(), Some("auto" | "required"))
            || tool_type(choice) == Some(CLOCK_TYPE))
    {
        return Err(Error::invalid_input(
            "OpenAI persistent reasoning requires the hosted clock tool to be enabled",
        ));
    }
    if !body["conversation"].is_null() {
        return Err(Error::unsupported(
            "OpenAI persistent reasoning does not support Conversations",
        ));
    }
    if !body["truncation"].is_null() {
        return Err(Error::unsupported(
            "OpenAI persistent reasoning does not support truncation",
        ));
    }
    if enabled_multi_agent(body) {
        return Err(Error::unsupported(
            "OpenAI persistent reasoning does not support enabled multi_agent",
        ));
    }
    Ok(())
}

fn validate_renewal_history(
    input: &[Value],
    previous_output: Option<&[OutputItem]>,
) -> Result<(), Error> {
    if previous_output.is_none()
        && !input.iter().any(|item| {
            item["role"].as_str() == Some("assistant")
                || matches!(tool_type(item), Some("reasoning" | "reasoning_deadline"))
                || pending_result_kind(
                    tool_type(item),
                    item["execution"].as_str() == Some("client"),
                )
                .is_some()
        })
    {
        return Err(Error::invalid_input(
            "OpenAI reasoning deadline renewal requires a stored or inline prior turn",
        ));
    }

    let mut pending = BTreeSet::new();
    let mut observe = |kind, call_id, client_video| {
        if let Some(call_id) = call_id {
            if let Some(result_kind) = pending_result_kind(kind, client_video) {
                pending.insert((result_kind, call_id));
            } else if let Some(kind) = kind {
                pending.remove(&(kind, call_id));
            }
        }
    };
    for item in previous_output.into_iter().flatten() {
        observe(
            Some(item.kind()),
            item.call_id(),
            item.video_item()
                .is_some_and(|video| video.execution() == ResponsesVideoExecution::Client),
        );
    }
    for item in input {
        observe(
            tool_type(item),
            item["call_id"].as_str(),
            item["execution"].as_str() == Some("client"),
        );
    }
    if !pending.is_empty() {
        return Err(Error::invalid_input(
            "OpenAI pending tool results must precede a reasoning deadline renewal",
        ));
    }
    Ok(())
}

fn pending_result_kind(kind: Option<&str>, client_video: bool) -> Option<&'static str> {
    match kind {
        Some("function_call") => Some("function_call_output"),
        Some("custom_tool_call") => Some("custom_tool_call_output"),
        Some("video_metadata_call") if client_video => Some("video_metadata_call_output"),
        Some("video_read_call") if client_video => Some("video_read_call_output"),
        _ => None,
    }
}
