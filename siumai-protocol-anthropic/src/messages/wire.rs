use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use super::MessagesAssignedServiceTier;

#[derive(Debug, Deserialize)]
pub(crate) struct MessageResponseWire {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub role: String,
    #[serde(default)]
    pub content: Vec<Value>,
    pub model: String,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub stop_details: Option<Value>,
    #[serde(default)]
    pub usage: UsageWire,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct UsageWire {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub output_tokens_details: Option<OutputTokensDetailsWire>,
    pub cache_creation_input_tokens: Option<u64>,
    pub cache_read_input_tokens: Option<u64>,
    pub service_tier: Option<AssignedServiceTierWire>,
    pub speed: Option<String>,
    pub inference_geo: Option<String>,
    pub server_tool_use: Option<Value>,
    pub iterations: Option<Vec<MessagesUsageIteration>>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl UsageWire {
    pub fn merge(&mut self, update: Self) {
        if self.served_fallback().is_none() && update.served_fallback().is_some() {
            self.cache_creation_input_tokens = None;
            self.cache_read_input_tokens = None;
            self.extra.remove("cache_creation");
        }
        merge_optional(&mut self.input_tokens, update.input_tokens);
        merge_optional(&mut self.output_tokens, update.output_tokens);
        merge_optional(
            &mut self.output_tokens_details,
            update.output_tokens_details,
        );
        merge_optional(
            &mut self.cache_creation_input_tokens,
            update.cache_creation_input_tokens,
        );
        merge_optional(
            &mut self.cache_read_input_tokens,
            update.cache_read_input_tokens,
        );
        merge_optional(&mut self.service_tier, update.service_tier);
        merge_optional(&mut self.speed, update.speed);
        merge_optional(&mut self.inference_geo, update.inference_geo);
        merge_optional(&mut self.server_tool_use, update.server_tool_use);
        merge_optional(&mut self.iterations, update.iterations);
        self.extra.extend(update.extra);
    }

    pub fn served_fallback(&self) -> Option<&MessagesUsageIteration> {
        self.iterations
            .as_ref()?
            .iter()
            .rfind(|iteration| iteration.kind == MessagesUsageIterationKind::FallbackMessage)
    }

    pub fn provider_details(&self) -> Map<String, Value> {
        let mut details = self.extra.clone().into_iter().collect::<Map<_, _>>();
        insert_optional_number(&mut details, "input_tokens", self.input_tokens);
        insert_optional_number(&mut details, "output_tokens", self.output_tokens);
        if let Some(output_tokens_details) = &self.output_tokens_details {
            details.insert(
                "output_tokens_details".to_string(),
                output_tokens_details.to_value(),
            );
        }
        insert_optional_number(
            &mut details,
            "cache_creation_input_tokens",
            self.cache_creation_input_tokens,
        );
        insert_optional_number(
            &mut details,
            "cache_read_input_tokens",
            self.cache_read_input_tokens,
        );
        if let Some(service_tier) = &self.service_tier {
            details.insert(
                "service_tier".to_string(),
                Value::String(service_tier.wire_value().to_string()),
            );
        }
        if let Some(speed) = &self.speed {
            details.insert("speed".to_string(), Value::String(speed.clone()));
        }
        if let Some(inference_geo) = &self.inference_geo {
            details.insert(
                "inference_geo".to_string(),
                Value::String(inference_geo.clone()),
            );
        }
        if let Some(server_tool_use) = &self.server_tool_use {
            details.insert("server_tool_use".to_string(), server_tool_use.clone());
        }
        if let Some(iterations) = &self.iterations {
            details.insert("iterations".to_string(), serde_json::json!(iterations));
        }
        details
    }
}

/// The model work attributed to one entry in Anthropic Messages usage.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MessagesUsageIterationKind {
    Compaction,
    Message,
    AdvisorMessage,
    FallbackMessage,
    Other(String),
}

impl Serialize for MessagesUsageIterationKind {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(match self {
            Self::Compaction => "compaction",
            Self::Message => "message",
            Self::AdvisorMessage => "advisor_message",
            Self::FallbackMessage => "fallback_message",
            Self::Other(value) => value,
        })
    }
}

impl<'de> Deserialize<'de> for MessagesUsageIterationKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct IterationKindVisitor;

        impl Visitor<'_> for IterationKindVisitor {
            type Value = MessagesUsageIterationKind;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an Anthropic usage iteration type string")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(match value {
                    "compaction" => MessagesUsageIterationKind::Compaction,
                    "message" => MessagesUsageIterationKind::Message,
                    "advisor_message" => MessagesUsageIterationKind::AdvisorMessage,
                    "fallback_message" => MessagesUsageIterationKind::FallbackMessage,
                    other => MessagesUsageIterationKind::Other(other.to_owned()),
                })
            }
        }

        deserializer.deserialize_str(IterationKindVisitor)
    }
}

/// Cache creation tokens attributed to each TTL in a usage iteration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct MessagesIterationCacheCreation {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ephemeral_5m_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ephemeral_1h_input_tokens: Option<u64>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

impl MessagesIterationCacheCreation {
    pub(crate) fn is_empty(&self) -> bool {
        self.ephemeral_5m_input_tokens.is_none()
            && self.ephemeral_1h_input_tokens.is_none()
            && self.extra.is_empty()
    }

    pub(crate) fn total(&self) -> Option<u64> {
        if !self.extra.is_empty() {
            return None;
        }
        self.ephemeral_5m_input_tokens?
            .checked_add(self.ephemeral_1h_input_tokens?)
    }
}

impl<'de> Deserialize<'de> for MessagesIterationCacheCreation {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut extra = BTreeMap::<String, Value>::deserialize(deserializer)?;
        let mut take_count = |field| {
            let count = extra.get(field).and_then(Value::as_u64)?;
            extra.remove(field);
            Some(count)
        };
        Ok(Self {
            ephemeral_5m_input_tokens: take_count("ephemeral_5m_input_tokens"),
            ephemeral_1h_input_tokens: take_count("ephemeral_1h_input_tokens"),
            extra,
        })
    }
}

/// Per-model billing details from the Anthropic Messages `usage.iterations` array.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[non_exhaustive]
pub struct MessagesUsageIteration {
    #[serde(rename = "type")]
    pub kind: MessagesUsageIterationKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation: Option<MessagesIterationCacheCreation>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone)]
pub(crate) struct AssignedServiceTierWire {
    raw: String,
    assigned: Option<MessagesAssignedServiceTier>,
}

impl AssignedServiceTierWire {
    fn wire_value(&self) -> &str {
        match self.assigned {
            Some(assigned) => assigned.as_wire_str(),
            None => &self.raw,
        }
    }
}

impl<'de> Deserialize<'de> for AssignedServiceTierWire {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        let assigned = MessagesAssignedServiceTier::from_wire_str(&raw);
        Ok(Self { raw, assigned })
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct OutputTokensDetailsWire {
    pub thinking_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl OutputTokensDetailsWire {
    fn to_value(&self) -> Value {
        let mut details = self.extra.clone().into_iter().collect::<Map<_, _>>();
        insert_optional_number(&mut details, "thinking_tokens", self.thinking_tokens);
        Value::Object(details)
    }
}

fn merge_optional<T>(target: &mut Option<T>, update: Option<T>) {
    if update.is_some() {
        *target = update;
    }
}

fn insert_optional_number(target: &mut Map<String, Value>, field: &str, value: Option<u64>) {
    if let Some(value) = value {
        target.insert(field.to_string(), Value::from(value));
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct StreamEventWire {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(flatten)]
    pub fields: Map<String, Value>,
}

impl StreamEventWire {
    pub fn field(&self, name: &str) -> Option<&Value> {
        self.fields.get(name)
    }
}

fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Deserialize)]
pub(crate) struct StreamMessageStartWire {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub role: String,
    pub model: Option<String>,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub stop_details: Option<Value>,
    #[serde(default, deserialize_with = "null_as_default")]
    pub usage: UsageWire,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StreamMessageDeltaWire {
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub stop_details: Option<Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}
