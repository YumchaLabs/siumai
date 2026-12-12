use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value, json};
use siumai_core::{
    Error, ModelFamily, ProviderOptionBindingRequirement, ProviderOptionError, TypedProviderOptions,
};
use siumai_protocol_openai::responses::API_MODE_ID;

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

/// Persistent reasoning is an independent typed option. Raw experimental fields still take
/// precedence when explicitly supplied.
pub(super) fn restore_typed_experimental(reasoning: &mut Value, experimental: Value) {
    if reasoning.is_null() {
        *reasoning = Value::Object(Map::new());
    }
    if let Some(reasoning) = reasoning.as_object_mut() {
        reasoning.entry("experimental").or_insert(experimental);
    }
}

pub(super) fn validate_persistent_reasoning(body: &Value) -> Result<(), Error> {
    let reasoning = &body["reasoning"];
    let persistent = &reasoning["experimental"]["persistent"];
    let renews = body["input"].as_array().is_some_and(|input| {
        input.iter().any(|item| {
            tool_type(item) == Some("configuration_update")
                && !item["reasoning"]["experimental"]["persistent"].is_null()
        })
    });
    if persistent.is_null() && !renews {
        return Ok(());
    }
    if !persistent.is_null() && persistent["deadline"].as_str() != Some("24h") {
        return Err(Error::invalid_input(
            "OpenAI persistent reasoning requires the 24h deadline",
        ));
    }
    if !reasoning["effort"].is_null() {
        return Err(Error::invalid_input(
            "OpenAI persistent reasoning cannot be combined with reasoning.effort",
        ));
    }
    if !body["tools"]
        .as_array()
        .is_some_and(|tools| tools.iter().any(|tool| tool_type(tool) == Some(CLOCK_TYPE)))
        || body["tool_choice"].as_str() == Some("none")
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
