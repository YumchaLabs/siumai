use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum WireMessageContent {
    Text(String),
    Parts(Vec<Value>),
}

fn deserialize_optional_refusal<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct RefusalVisitor;

    impl<'de> Visitor<'de> for RefusalVisitor {
        type Value = Option<String>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a string, null, or false")
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
            if !value {
                Ok(None)
            } else {
                Err(de::Error::custom(
                    "boolean true is not a valid refusal message",
                ))
            }
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
            Ok(Some(value.to_owned()))
        }

        fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
            Ok(Some(value))
        }
    }

    deserializer.deserialize_any(RefusalVisitor)
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatResponseWire {
    pub id: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub choices: Vec<ChoiceWire>,
    pub usage: Option<UsageWire>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChoiceWire {
    #[serde(default, deserialize_with = "crate::null_as_default")]
    pub index: u32,
    pub message: AssistantMessageWire,
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub logprobs: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AssistantMessageWire {
    #[serde(default)]
    pub content: Option<WireMessageContent>,
    #[serde(default, deserialize_with = "deserialize_optional_refusal")]
    pub refusal: Option<String>,
    #[serde(default, deserialize_with = "crate::null_as_default")]
    pub tool_calls: Vec<ToolCallWire>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ToolCallWire {
    #[serde(default, deserialize_with = "crate::null_as_default")]
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionWire,
    #[serde(default)]
    pub extra_content: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct FunctionWire {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct UsageWire {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub prompt_tokens_details: Option<PromptTokenDetailsWire>,
    pub completion_tokens_details: Option<CompletionTokenDetailsWire>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct PromptTokenDetailsWire {
    pub cached_tokens: Option<u64>,
    pub cache_write_tokens: Option<u64>,
    pub cache_creation_input_tokens: Option<u64>,
    pub audio_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct CompletionTokenDetailsWire {
    pub reasoning_tokens: Option<u64>,
    pub audio_tokens: Option<u64>,
    pub accepted_prediction_tokens: Option<u64>,
    pub rejected_prediction_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatStreamChunkWire {
    pub id: Option<String>,
    pub model: Option<String>,
    #[serde(default, deserialize_with = "crate::null_as_default")]
    pub choices: Vec<StreamChoiceWire>,
    pub usage: Option<UsageWire>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct StreamChoiceWire {
    #[serde(default, deserialize_with = "crate::null_as_default")]
    pub index: u32,
    #[serde(default, deserialize_with = "crate::null_as_default")]
    pub delta: DeltaWire,
    pub finish_reason: Option<String>,
    pub usage: Option<UsageWire>,
    #[serde(default)]
    pub logprobs: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct DeltaWire {
    #[serde(default)]
    pub content: Option<WireMessageContent>,
    #[serde(default, deserialize_with = "deserialize_optional_refusal")]
    pub refusal: Option<String>,
    #[serde(default, deserialize_with = "crate::null_as_default")]
    pub tool_calls: Vec<ToolCallDeltaWire>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ToolCallDeltaWire {
    #[serde(default)]
    pub index: Option<u32>,
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub function: Option<FunctionDeltaWire>,
    #[serde(default)]
    pub extra_content: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct FunctionDeltaWire {
    pub name: Option<String>,
    pub arguments: Option<String>,
}
