//! Model-visible tool contracts, ownership, and typed outcomes.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::annotations::{
    ProviderAnnotationError, ToolAnnotationTarget, ToolAnnotations, TypedProviderAnnotation,
};
use crate::language::MediaPart;
use crate::provider::ProviderId;

/// Default maximum encoded size of one semantic tool input.
pub const DEFAULT_TOOL_INPUT_BYTE_LIMIT: usize = 1024 * 1024;
/// Maximum number of model-visible input examples attached to one [`ToolSpec`].
pub const MAX_TOOL_INPUT_EXAMPLES: usize = 64;
/// Maximum aggregate JSON bytes across all input examples on one [`ToolSpec`].
pub const MAX_TOOL_INPUT_EXAMPLES_BYTES: usize = 256 * 1024;
/// Maximum number of allowed callers attached to one [`ToolSpec`].
pub const MAX_TOOL_ALLOWED_CALLERS: usize = 32;

const MAX_TOOL_CALL_ID_BYTES: usize = 512;

/// Invalid model-visible tool definition.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invalid tool definition: {0}")]
pub struct InvalidToolSpec(String);

/// A tool definition sent to a model. It contains no executable callback.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolSpec {
    name: String,
    description: Option<String>,
    input_schema: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    input_examples: Vec<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    allowed_callers: Vec<String>,
    #[serde(
        default,
        rename = "providerAnnotations",
        skip_serializing_if = "ToolAnnotations::is_empty"
    )]
    provider_annotations: ToolAnnotations,
}

/// Owned components returned when decomposing a [`ToolSpec`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ToolSpecParts {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Value,
    pub strict: Option<bool>,
    pub input_examples: Vec<Value>,
    pub allowed_callers: Vec<String>,
    pub provider_annotations: ToolAnnotations,
}

impl ToolSpecParts {
    pub fn new(name: impl Into<String>, description: Option<String>, input_schema: Value) -> Self {
        Self {
            name: name.into(),
            description,
            input_schema,
            strict: None,
            input_examples: Vec::new(),
            allowed_callers: Vec::new(),
            provider_annotations: ToolAnnotations::default(),
        }
    }
}

impl ToolSpec {
    pub fn new(
        name: impl Into<String>,
        description: Option<String>,
        input_schema: Value,
    ) -> Result<Self, InvalidToolSpec> {
        Self::from_parts(ToolSpecParts::new(name, description, input_schema))
    }

    /// Rebuild a tool definition while preserving previously validated annotations.
    pub fn from_parts(parts: ToolSpecParts) -> Result<Self, InvalidToolSpec> {
        let ToolSpecParts {
            name,
            description,
            input_schema,
            strict,
            input_examples,
            allowed_callers,
            provider_annotations,
        } = parts;
        if !is_valid_tool_name(&name) {
            return Err(InvalidToolSpec(
                "name must be 1..=128 ASCII letters, digits, '-' or '_'".to_string(),
            ));
        }
        if !input_schema.is_object() && !input_schema.is_boolean() {
            return Err(InvalidToolSpec(
                "input_schema must be a JSON Schema object or boolean".to_string(),
            ));
        }
        validate_input_examples(&input_examples)?;
        validate_allowed_callers(&allowed_callers)?;
        Ok(Self {
            name,
            description,
            input_schema,
            strict,
            input_examples,
            allowed_callers,
            provider_annotations,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    pub fn input_schema(&self) -> &Value {
        &self.input_schema
    }

    pub const fn strict(&self) -> Option<bool> {
        self.strict
    }

    pub fn input_examples(&self) -> &[Value] {
        &self.input_examples
    }

    pub fn allowed_callers(&self) -> &[String] {
        &self.allowed_callers
    }

    pub fn annotations(&self) -> &ToolAnnotations {
        &self.provider_annotations
    }

    pub const fn with_strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }

    pub fn with_input_examples(mut self, examples: Vec<Value>) -> Result<Self, InvalidToolSpec> {
        validate_input_examples(&examples)?;
        self.input_examples = examples;
        Ok(self)
    }

    pub fn with_allowed_callers<I, S>(mut self, callers: I) -> Result<Self, InvalidToolSpec>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let callers = callers.into_iter().map(Into::into).collect::<Vec<_>>();
        validate_allowed_callers(&callers)?;
        self.allowed_callers = callers;
        Ok(self)
    }

    pub fn with_provider_annotation<T>(
        mut self,
        annotation: &T,
    ) -> Result<Self, ProviderAnnotationError>
    where
        T: TypedProviderAnnotation<Target = ToolAnnotationTarget>,
    {
        self.provider_annotations.insert(annotation)?;
        Ok(self)
    }

    pub fn into_parts(self) -> ToolSpecParts {
        ToolSpecParts {
            name: self.name,
            description: self.description,
            input_schema: self.input_schema,
            strict: self.strict,
            input_examples: self.input_examples,
            allowed_callers: self.allowed_callers,
            provider_annotations: self.provider_annotations,
        }
    }
}

fn validate_input_examples(examples: &[Value]) -> Result<(), InvalidToolSpec> {
    if examples.len() > MAX_TOOL_INPUT_EXAMPLES {
        return Err(InvalidToolSpec(format!(
            "input_examples must contain at most {MAX_TOOL_INPUT_EXAMPLES} entries"
        )));
    }
    let mut total_bytes = 0usize;
    for example in examples {
        if !example.is_object() {
            return Err(InvalidToolSpec(
                "each tool input example must be a JSON object".to_string(),
            ));
        }
        let encoded = serde_json::to_vec(example)
            .map_err(|_| InvalidToolSpec("tool input example could not be encoded".to_string()))?;
        total_bytes = total_bytes.saturating_add(encoded.len());
        if total_bytes > MAX_TOOL_INPUT_EXAMPLES_BYTES {
            return Err(InvalidToolSpec(format!(
                "input_examples must not exceed {MAX_TOOL_INPUT_EXAMPLES_BYTES} encoded bytes"
            )));
        }
    }
    Ok(())
}

fn validate_allowed_callers(callers: &[String]) -> Result<(), InvalidToolSpec> {
    if callers.len() > MAX_TOOL_ALLOWED_CALLERS {
        return Err(InvalidToolSpec(format!(
            "allowed_callers must contain at most {MAX_TOOL_ALLOWED_CALLERS} entries"
        )));
    }
    for caller in callers {
        if caller.is_empty()
            || caller.len() > 128
            || !caller
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(InvalidToolSpec(
                "each allowed caller must be 1..=128 ASCII letters, digits, '-', '_', or '.'"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct ToolSpecWire {
    name: String,
    description: Option<String>,
    input_schema: Value,
    #[serde(default)]
    strict: Option<bool>,
    #[serde(default)]
    input_examples: Vec<Value>,
    #[serde(default)]
    allowed_callers: Vec<String>,
    #[serde(default, rename = "providerAnnotations")]
    provider_annotations: ToolAnnotations,
}

impl<'de> Deserialize<'de> for ToolSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = ToolSpecWire::deserialize(deserializer)?;
        Self::from_parts(ToolSpecParts {
            name: wire.name,
            description: wire.description,
            input_schema: wire.input_schema,
            strict: wire.strict,
            input_examples: wire.input_examples,
            allowed_callers: wire.allowed_callers,
            provider_annotations: wire.provider_annotations,
        })
        .map_err(serde::de::Error::custom)
    }
}

/// The runtime that is allowed to execute a tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ExecutionOwner {
    Local,
    Provider { provider: ProviderId },
}

/// Invalid canonical tool input.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum InvalidToolInput {
    #[error("tool input could not be encoded as JSON")]
    Encoding,
    #[error("tool input is {actual} encoded bytes; maximum is {maximum}")]
    TooLarge { actual: usize, maximum: usize },
}

/// One parsed JSON value used as the semantic input of an executable tool call.
///
/// Provider protocols may carry this value as encoded JSON text. Protocol decoders parse that text
/// exactly once before constructing this type. A JSON string stored here is therefore a semantic
/// string value, not an unparsed object or array.
#[derive(Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub struct ToolInput {
    value: Value,
    #[serde(skip)]
    encoded_json_bytes: usize,
}

impl ToolInput {
    pub fn new(value: Value) -> Result<Self, InvalidToolInput> {
        Self::with_byte_limit(value, DEFAULT_TOOL_INPUT_BYTE_LIMIT)
    }

    pub fn with_byte_limit(value: Value, maximum: usize) -> Result<Self, InvalidToolInput> {
        let maximum = maximum.min(DEFAULT_TOOL_INPUT_BYTE_LIMIT);
        let encoded_json_bytes = serde_json::to_vec(&value)
            .map_err(|_| InvalidToolInput::Encoding)?
            .len();
        if encoded_json_bytes > maximum {
            return Err(InvalidToolInput::TooLarge {
                actual: encoded_json_bytes,
                maximum,
            });
        }
        Ok(Self {
            value,
            encoded_json_bytes,
        })
    }

    pub fn value(&self) -> &Value {
        &self.value
    }

    pub fn encoded_json_bytes(&self) -> usize {
        self.encoded_json_bytes
    }

    pub fn into_value(self) -> Value {
        self.value
    }
}

impl fmt::Debug for ToolInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolInput")
            .field("encoded_json_bytes", &self.encoded_json_bytes)
            .finish_non_exhaustive()
    }
}

impl<'de> Deserialize<'de> for ToolInput {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// Why a model-emitted tool call is invalid.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum InvalidToolCall {
    #[error(
        "tool call ID must be non-empty, at most {MAX_TOOL_CALL_ID_BYTES} bytes, and contain no control characters"
    )]
    InvalidId,
    #[error("tool call name must be 1..=128 ASCII letters, digits, '-' or '_'")]
    InvalidName,
    #[error("provider-owned tool activity is not a portable executable tool call")]
    ProviderOwned,
    #[error(transparent)]
    Input(#[from] InvalidToolInput),
}

/// Owned components returned when decomposing a [`ToolCall`].
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallParts {
    pub id: String,
    pub name: String,
    pub input: ToolInput,
    pub owner: ExecutionOwner,
}

/// Immutable identity of a local executable binding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolBindingIdentity {
    pub name: String,
    pub fingerprint: String,
}

/// A validated model-emitted call with explicit execution ownership.
#[derive(Clone, PartialEq, Serialize)]
pub struct ToolCall {
    id: String,
    name: String,
    #[serde(rename = "arguments")]
    input: ToolInput,
    owner: ExecutionOwner,
}

impl ToolCall {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: Value,
        owner: ExecutionOwner,
    ) -> Result<Self, InvalidToolCall> {
        Self::from_parts(ToolCallParts {
            id: id.into(),
            name: name.into(),
            input: ToolInput::new(arguments)?,
            owner,
        })
    }

    pub fn local(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: Value,
    ) -> Result<Self, InvalidToolCall> {
        Self::new(id, name, arguments, ExecutionOwner::Local)
    }

    pub fn from_parts(parts: ToolCallParts) -> Result<Self, InvalidToolCall> {
        let ToolCallParts {
            id,
            name,
            input,
            owner,
        } = parts;
        if !is_valid_tool_call_id(&id) {
            return Err(InvalidToolCall::InvalidId);
        }
        if !is_valid_tool_name(&name) {
            return Err(InvalidToolCall::InvalidName);
        }
        if !matches!(owner, ExecutionOwner::Local) {
            return Err(InvalidToolCall::ProviderOwned);
        }
        Ok(Self {
            id,
            name,
            input,
            owner,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn input(&self) -> &ToolInput {
        &self.input
    }

    pub fn arguments(&self) -> &Value {
        self.input.value()
    }

    pub fn owner(&self) -> &ExecutionOwner {
        &self.owner
    }

    pub fn into_parts(self) -> ToolCallParts {
        ToolCallParts {
            id: self.id,
            name: self.name,
            input: self.input,
            owner: self.owner,
        }
    }
}

impl fmt::Debug for ToolCall {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolCall")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("input", &self.input)
            .field("owner", &self.owner)
            .finish()
    }
}

#[derive(Deserialize)]
struct ToolCallWire {
    id: String,
    name: String,
    arguments: Value,
    owner: ExecutionOwner,
}

impl<'de> Deserialize<'de> for ToolCall {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = ToolCallWire::deserialize(deserializer)?;
        Self::new(wire.id, wire.name, wire.arguments, wire.owner).map_err(serde::de::Error::custom)
    }
}

fn is_valid_tool_call_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_TOOL_CALL_ID_BYTES
        && !value.chars().any(char::is_control)
}

fn is_valid_tool_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

/// One content item carried inside a multimodal [`ToolOutcome::Parts`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolResultPart {
    Text { text: String },
    Media(MediaPart),
    Json { value: Value },
}

impl ToolResultPart {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn media(media: MediaPart) -> Self {
        Self::Media(media)
    }

    pub fn json(value: Value) -> Self {
        Self::Json { value }
    }
}

/// A successful or unsuccessful outcome returned to a model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolOutcome {
    Success {
        value: Value,
    },
    /// Multimodal successful tool outcome containing text, media, or structured JSON parts.
    Parts {
        parts: Vec<ToolResultPart>,
    },
    Denied {
        reason: String,
    },
    ExecutionFailed {
        message: String,
        retryable: bool,
        /// Optional provider-native or integration-specific diagnostic data.
        ///
        /// The runtime never interprets this value as a successful result. It
        /// is bounded by the owning integration before it reaches a model or
        /// a durable snapshot.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<Value>,
    },
    Cancelled {
        reason: String,
    },
}

impl ToolOutcome {
    pub fn success(value: Value) -> Self {
        Self::Success { value }
    }

    pub fn parts(parts: Vec<ToolResultPart>) -> Self {
        Self::Parts { parts }
    }
}

/// A tool result retains its call identity and typed outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub call_id: String,
    pub name: String,
    pub outcome: ToolOutcome,
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};
    use serde_json::json;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct HostedToolAnnotation {
        hosted_tool: String,
    }

    impl TypedProviderAnnotation for HostedToolAnnotation {
        type Target = ToolAnnotationTarget;

        const NAMESPACE: &'static str = "openai";
        const API_MODE: Option<&'static str> = Some("responses");
    }

    #[test]
    fn denied_and_failed_outcomes_are_not_success_json() {
        let denied = ToolOutcome::Denied {
            reason: "approval denied".to_string(),
        };
        let failed = ToolOutcome::ExecutionFailed {
            message: "database unavailable".to_string(),
            retryable: true,
            details: None,
        };

        assert!(!matches!(denied, ToolOutcome::Success { .. }));
        assert!(!matches!(failed, ToolOutcome::Success { .. }));
        assert_ne!(
            serde_json::to_value(denied).unwrap(),
            json!("approval denied")
        );
    }

    #[test]
    fn deserialization_cannot_bypass_tool_name_validation() {
        assert!(
            serde_json::from_value::<ToolSpec>(json!({
                "name": "invalid name",
                "description": null,
                "input_schema": {"type": "object"}
            }))
            .is_err()
        );
    }

    #[test]
    fn tool_spec_parts_retain_provider_annotations() {
        let expected = HostedToolAnnotation {
            hosted_tool: "web_search".to_string(),
        };
        let tool = ToolSpec::new(
            "search",
            Some("Search the web".to_string()),
            json!({"type": "object"}),
        )
        .unwrap()
        .with_provider_annotation(&expected)
        .unwrap();

        let decoded: ToolSpec =
            serde_json::from_value(serde_json::to_value(&tool).unwrap()).unwrap();
        let parts = decoded.into_parts();

        assert_eq!(parts.name, "search");
        let rebuilt = ToolSpec::from_parts(parts).unwrap();
        assert_eq!(
            rebuilt
                .annotations()
                .decode::<HostedToolAnnotation>()
                .unwrap(),
            Some(expected)
        );
    }

    #[test]
    fn local_tool_calls_keep_one_validated_json_value() {
        for arguments in [json!({"query": "siumai"}), json!([1, 2]), json!(7)] {
            let call = ToolCall::local("call_1", "lookup", arguments.clone()).unwrap();

            assert_eq!(call.id(), "call_1");
            assert_eq!(call.name(), "lookup");
            assert_eq!(call.arguments(), &arguments);
            assert_eq!(call.owner(), &ExecutionOwner::Local);

            let wire = serde_json::to_value(&call).unwrap();
            assert_eq!(wire["arguments"], arguments);
            assert_eq!(serde_json::from_value::<ToolCall>(wire).unwrap(), call);
        }
    }

    #[test]
    fn tool_call_ids_remain_opaque_across_serialization() {
        let call = ToolCall::local("call/+@?-\u{8c03}\u{7528}", "lookup", json!({})).unwrap();
        let wire = serde_json::to_value(&call).unwrap();
        let decoded = serde_json::from_value::<ToolCall>(wire).unwrap();

        assert_eq!(decoded.id(), "call/+@?-\u{8c03}\u{7528}");
        assert_eq!(decoded, call);
    }

    #[test]
    fn tool_call_deserialization_cannot_bypass_identity_or_input_limits() {
        assert!(
            serde_json::from_value::<ToolCall>(json!({
                "id": "",
                "name": "lookup",
                "arguments": {},
                "owner": "Local"
            }))
            .is_err()
        );
        assert!(ToolCall::local("call\n1", "lookup", json!({})).is_err());
        assert!(
            serde_json::from_value::<ToolCall>(json!({
                "id": "call_1",
                "name": "invalid name",
                "arguments": {},
                "owner": "Local"
            }))
            .is_err()
        );

        let oversized = Value::String("x".repeat(DEFAULT_TOOL_INPUT_BYTE_LIMIT));
        assert!(matches!(
            ToolCall::local("call_1", "lookup", oversized.clone()),
            Err(InvalidToolCall::Input(InvalidToolInput::TooLarge { .. }))
        ));
        assert!(matches!(
            ToolInput::with_byte_limit(oversized, usize::MAX),
            Err(InvalidToolInput::TooLarge {
                maximum: DEFAULT_TOOL_INPUT_BYTE_LIMIT,
                ..
            })
        ));
        assert!(matches!(
            ToolCall::new(
                "call_1",
                "lookup",
                json!({}),
                ExecutionOwner::Provider {
                    provider: ProviderId::new("openai").unwrap()
                }
            ),
            Err(InvalidToolCall::ProviderOwned)
        ));
        assert!(
            serde_json::from_value::<ToolCall>(json!({
                "id": "call_1",
                "name": "lookup",
                "arguments": {},
                "owner": {"Provider": {"provider": "openai"}}
            }))
            .is_err()
        );
    }

    #[test]
    fn tool_call_debug_redacts_semantic_input() {
        let call =
            ToolCall::local("call_1", "lookup", json!({"secret": "tool-input-sentinel"})).unwrap();

        let debug = format!("{call:?}");
        assert!(debug.contains("call_1"));
        assert!(debug.contains("lookup"));
        assert!(!debug.contains("tool-input-sentinel"));
    }
}
