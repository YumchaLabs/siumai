use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};
use siumai_core::{
    CallOptions, Error, Model, ModelFamily, ProviderOptionBindingRequirement, ProviderOptionError,
    TypedProviderOptions,
};

use crate::{BEDROCK_CONVERSE_API_MODE_ID, BEDROCK_PROVIDER_ID};

/// Bedrock Runtime options for Converse and ConverseStream.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct BedrockConverseOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guardrail_config: Option<BedrockGuardrailConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub performance_config: Option<BedrockPerformanceLatency>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<BedrockServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<BedrockReasoningConfig>,
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub additional_model_request_fields: Map<String, Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub additional_model_response_field_paths: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub request_metadata: BTreeMap<String, String>,
}

impl fmt::Debug for BedrockConverseOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockConverseOptions")
            .finish_non_exhaustive()
    }
}

impl TypedProviderOptions for BedrockConverseOptions {
    const NAMESPACE: &'static str = BEDROCK_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(BEDROCK_CONVERSE_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Some(guardrail) = &self.guardrail_config {
            guardrail.validate()?;
        }
        if self.additional_model_response_field_paths.len() > 10
            || self
                .additional_model_response_field_paths
                .iter()
                .any(|path| !valid_json_pointer(path))
        {
            return Err(rejected(
                "additional_model_response_field_paths",
                "expected at most ten nonempty JSON Pointers of up to 256 bytes",
            ));
        }
        if self.request_metadata.len() > 16
            || self.request_metadata.iter().any(|(key, value)| {
                key.is_empty() || !valid_metadata(key) || !valid_metadata(value)
            })
        {
            return Err(rejected(
                "request_metadata",
                "expected at most 16 Bedrock metadata pairs with bounded keys and values",
            ));
        }
        if self.reasoning.is_some_and(|reasoning| matches!(reasoning, BedrockReasoningConfig::BudgetTokens(tokens) if !(1024..=i32::MAX as u64).contains(&tokens))) {
            return Err(rejected("reasoning", "Claude thinking budget must be at least 1024 tokens and fit a signed 32-bit integer"));
        }
        validate_additional_fields(&self.additional_model_request_fields)
    }

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        if self.additional_model_request_fields.is_empty()
            && self.request_metadata.is_empty()
            && self.guardrail_config.is_none()
        {
            ProviderOptionBindingRequirement::Reusable
        } else {
            ProviderOptionBindingRequirement::ConfiguredInstance
        }
    }
}

/// One Bedrock guardrail selected by ID or ARN and version.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BedrockGuardrailConfig {
    pub guardrail_identifier: String,
    pub guardrail_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<BedrockGuardrailTrace>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_processing_mode: Option<BedrockGuardrailStreamProcessingMode>,
}

impl BedrockGuardrailConfig {
    pub fn new(identifier: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            guardrail_identifier: identifier.into(),
            guardrail_version: version.into(),
            trace: None,
            stream_processing_mode: None,
        }
    }

    fn validate(&self) -> Result<(), ProviderOptionError> {
        let id = &self.guardrail_identifier;
        let version = &self.guardrail_version;
        let valid_version = version == "DRAFT"
            || (version.len() <= 8
                && version
                    .as_bytes()
                    .first()
                    .is_some_and(|byte| matches!(byte, b'1'..=b'9'))
                && version.bytes().all(|b| b.is_ascii_digit()));
        if id.is_empty()
            || id.len() > 2048
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'/' | b'-' | b'_'))
            || !valid_version
        {
            return Err(rejected(
                "guardrail_config",
                "expected a Bedrock guardrail identifier and a positive version or DRAFT",
            ));
        }
        Ok(())
    }
}

impl fmt::Debug for BedrockGuardrailConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockGuardrailConfig")
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BedrockGuardrailTrace {
    Enabled,
    Disabled,
    #[serde(rename = "enabled_full")]
    EnabledFull,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BedrockGuardrailStreamProcessingMode {
    Sync,
    Async,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BedrockPerformanceLatency {
    Standard,
    Optimized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BedrockServiceTier {
    Priority,
    Default,
    Flex,
    Reserved,
}

/// Explicit model-native reasoning controls inside `additionalModelRequestFields`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BedrockReasoningConfig {
    /// Disable Claude thinking.
    Disabled,
    /// Enable Claude thinking with a manual budget.
    BudgetTokens(u64),
    /// Enable Claude adaptive thinking and set `output_config.effort`.
    Effort(BedrockReasoningEffort),
    /// Disable Amazon Nova extended thinking.
    NovaDisabled,
    /// Set Amazon Nova 2 extended-thinking effort (low, medium, or high).
    NovaEffort(BedrockReasoningEffort),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BedrockReasoningEffort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

pub(crate) fn rejected(path: &'static str, reason: &'static str) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.to_owned(),
        reason: reason.to_owned(),
    }
}

pub(crate) fn typed_options<T>(options: &CallOptions, model: &impl Model) -> Result<T, Error>
where
    T: TypedProviderOptions + DeserializeOwned,
{
    let selection = options.provider_options_for(model).map_err(option_error)?;
    if selection.raw_override().is_some() {
        return Err(Error::unsupported(
            "Bedrock calls use typed provider options",
        ));
    }
    let mut fields = Map::new();
    for patch in selection.typed() {
        fields.extend(patch.value().clone());
    }
    let decoded: T = serde_json::from_value(Value::Object(fields)).map_err(|source| {
        Error::invalid_input("invalid typed Bedrock call options").with_source(source)
    })?;
    decoded.validate().map_err(option_error)?;
    Ok(decoded)
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::invalid_input("invalid Bedrock call options").with_source(source)
}

fn valid_json_pointer(value: &str) -> bool {
    if value.len() > 256 || !value.starts_with('/') || value.chars().any(char::is_control) {
        return false;
    }
    let mut bytes = value.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'~' && !matches!(bytes.next(), Some(b'0' | b'1')) {
            return false;
        }
    }
    true
}

fn valid_metadata(value: &str) -> bool {
    value.len() <= 256
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b' ' | b'_'
                        | b'.'
                        | b':'
                        | b'/'
                        | b'='
                        | b'+'
                        | b'-'
                        | b'@'
                        | b'$'
                        | b'#'
                        | b','
                )
        })
}

fn validate_additional_fields(fields: &Map<String, Value>) -> Result<(), ProviderOptionError> {
    const MAX_BYTES: usize = 32 * 1024;
    let mut budget = JsonBudget {
        nodes: 1024,
        bytes: MAX_BYTES,
    };
    budget.object(fields, 0)?;
    if fields.keys().any(|key| {
        if matches!(
            normalized_key(key).as_str(),
            "tools"
                | "toolchoice"
                | "paralleltoolcalls"
                | "toolconfig"
                | "hostedtools"
                | "mcpservers"
        ) {
            return true;
        }
        [
            "messages",
            "system",
            "modelId",
            "inferenceConfig",
            "toolConfig",
            "guardrailConfig",
            "performanceConfig",
            "serviceTier",
            "outputConfig",
            "requestMetadata",
            "additionalModelRequestFields",
            "additionalModelResponseFieldPaths",
        ]
        .iter()
        .any(|field| key.eq_ignore_ascii_case(field))
    }) {
        return Err(protected_field());
    }
    if serde_json::to_vec(fields).map_or(true, |encoded| encoded.len() > MAX_BYTES) {
        return Err(additional_fields_limit());
    }
    Ok(())
}

struct JsonBudget {
    nodes: usize,
    bytes: usize,
}

impl JsonBudget {
    fn object(
        &mut self,
        object: &Map<String, Value>,
        depth: usize,
    ) -> Result<(), ProviderOptionError> {
        for (key, value) in object {
            self.consume_bytes(key.len())?;
            if matches!(
                normalized_key(key).as_str(),
                "authorization"
                    | "host"
                    | "headers"
                    | "apikey"
                    | "xapikey"
                    | "auth"
                    | "bearertoken"
                    | "awsaccesskeyid"
                    | "awssecretaccesskey"
                    | "awssessiontoken"
                    | "accesskey"
                    | "accesskeyid"
                    | "secretaccesskey"
                    | "sessiontoken"
                    | "credentials"
                    | "endpoint"
                    | "baseurl"
                    | "xamzdate"
                    | "xamzsecuritytoken"
                    | "xamzcontentsha256"
                    | "signature"
                    | "signingregion"
                    | "signingservice"
                    | "transport"
                    | "retrypolicy"
            ) {
                return Err(protected_field());
            }
            self.value(value, depth + 1)?;
        }
        Ok(())
    }

    fn value(&mut self, value: &Value, depth: usize) -> Result<(), ProviderOptionError> {
        if depth > 16 || self.nodes == 0 {
            return Err(additional_fields_limit());
        }
        self.nodes -= 1;
        match value {
            Value::String(value) => self.consume_bytes(value.len()),
            Value::Object(value) => self.object(value, depth),
            Value::Array(values) => values
                .iter()
                .try_for_each(|value| self.value(value, depth + 1)),
            _ => Ok(()),
        }
    }

    fn consume_bytes(&mut self, count: usize) -> Result<(), ProviderOptionError> {
        self.bytes = self
            .bytes
            .checked_sub(count)
            .ok_or_else(additional_fields_limit)?;
        Ok(())
    }
}

fn protected_field() -> ProviderOptionError {
    ProviderOptionError::ProtectedField {
        path: "additional_model_request_fields".to_owned(),
    }
}

fn additional_fields_limit() -> ProviderOptionError {
    rejected(
        "additional_model_request_fields",
        "model-native JSON exceeds the size, depth, or field-count limit",
    )
}

pub(crate) fn normalized_key(key: &str) -> String {
    key.bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|byte| char::from(byte.to_ascii_lowercase()))
        .collect()
}
