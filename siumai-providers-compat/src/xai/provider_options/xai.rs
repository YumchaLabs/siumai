//! xAI (Grok) provider options.
//!
//! These typed option structs are owned by the xAI provider crate and are serialized into the
//! `xai` provider-options namespace. The provider codec normalizes their ergonomic Rust-facing
//! names to the current xAI wire contract.

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use siumai_core::{ModelFamily, ProviderOptionError, TypedProviderOptions};
use siumai_protocol_openai::chat_completions::API_MODE_ID as CHAT_API_MODE_ID;
use siumai_protocol_openai::responses::API_MODE_ID as RESPONSES_API_MODE_ID;

use crate::internal::language_codec::{rejected, validate_top_logprobs};
use crate::xai::tools::XaiResponsesTool;

macro_rules! xai_string_enum {
    ($name:ident { $($variant:ident => $wire:literal),+ $(,)? }) => {
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        pub enum $name {
            $($variant,)+
            /// Forward-compatible escape hatch for newly introduced upstream string values.
            Other(String),
        }

        impl $name {
            pub fn as_str(&self) -> &str {
                match self {
                    $(Self::$variant => $wire,)+
                    Self::Other(value) => value.as_str(),
                }
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                match value {
                    $($wire => Self::$variant,)+
                    other => Self::Other(other.to_string()),
                }
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                match value.as_str() {
                    $($wire => Self::$variant,)+
                    _ => Self::Other(value),
                }
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl Serialize for $name {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
            {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                let value = String::deserialize(deserializer)?;
                Ok(Self::from(value))
            }
        }
    };
}

xai_string_enum!(XaiChatReasoningEffort {
    None => "none",
    Low => "low",
    Medium => "medium",
    High => "high",
    XHigh => "xhigh",
});

xai_string_enum!(XaiResponsesReasoningEffort {
    None => "none",
    Low => "low",
    Medium => "medium",
    High => "high",
    XHigh => "xhigh",
});

/// Processing tier requested from xAI text inference endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum XaiServiceTier {
    Default,
    Priority,
}

xai_string_enum!(XaiReasoningSummary {
    Auto => "auto",
    Concise => "concise",
    Detailed => "detailed",
});

xai_string_enum!(XaiResponseInclude {
    WebSearchCallSources => "web_search_call.action.sources",
    CodeInterpreterCallOutputs => "code_interpreter_call.outputs",
    FileSearchCallResults => "file_search_call.results",
    ReasoningEncryptedContent => "reasoning.encrypted_content",
});

/// xAI chat-completions specific options.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XaiChatOptions {
    /// Reasoning effort for Grok chat models.
    #[serde(
        rename = "reasoningEffort",
        alias = "reasoning_effort",
        skip_serializing_if = "Option::is_none"
    )]
    pub reasoning_effort: Option<XaiChatReasoningEffort>,
    /// Whether to return token logprobs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    /// Number of top logprobs to return.
    #[serde(
        rename = "topLogprobs",
        alias = "top_logprobs",
        skip_serializing_if = "Option::is_none"
    )]
    pub top_logprobs: Option<u32>,
    /// Whether to allow parallel tool calls.
    #[serde(
        rename = "parallelToolCalls",
        alias = "parallel_tool_calls",
        skip_serializing_if = "Option::is_none"
    )]
    pub parallel_tool_calls: Option<bool>,
    /// Stable application-supplied key used to improve prompt-cache affinity.
    #[serde(
        rename = "promptCacheKey",
        alias = "prompt_cache_key",
        skip_serializing_if = "Option::is_none"
    )]
    pub prompt_cache_key: Option<String>,
    /// Request a processing tier for this Chat Completions call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<XaiServiceTier>,
    /// Opaque application-assigned identifier for the end user.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
}

impl std::fmt::Debug for XaiChatOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("XaiChatOptions")
            .field("reasoning_effort", &self.reasoning_effort)
            .field("logprobs", &self.logprobs)
            .field("top_logprobs", &self.top_logprobs)
            .field("parallel_tool_calls", &self.parallel_tool_calls)
            .field("has_prompt_cache_key", &self.prompt_cache_key.is_some())
            .field("service_tier", &self.service_tier)
            .field("has_safety_identifier", &self.safety_identifier.is_some())
            .finish()
    }
}

impl TypedProviderOptions for XaiChatOptions {
    const NAMESPACE: &'static str = "xai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(CHAT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_logprobs(self.logprobs, self.top_logprobs)?;
        validate_non_empty_id("prompt_cache_key", self.prompt_cache_key.as_deref())?;
        validate_non_empty_id("safety_identifier", self.safety_identifier.as_deref())?;
        Ok(())
    }
}

impl XaiChatOptions {
    /// Create new xAI chat options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set reasoning effort.
    pub fn with_reasoning_effort(mut self, effort: impl Into<XaiChatReasoningEffort>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Enable or disable logprobs in the response.
    pub fn with_logprobs(mut self, enabled: bool) -> Self {
        self.logprobs = Some(enabled);
        self
    }

    /// Request the number of top logprobs for each output token.
    pub fn with_top_logprobs(mut self, count: u32) -> Self {
        self.top_logprobs = Some(count);
        self.logprobs = Some(true);
        self
    }

    /// Enable or disable parallel tool calls.
    pub fn with_parallel_tool_calls(mut self, enabled: bool) -> Self {
        self.parallel_tool_calls = Some(enabled);
        self
    }

    /// Attach a stable xAI prompt-cache key to this Chat Completions call.
    pub fn with_prompt_cache_key(mut self, prompt_cache_key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(prompt_cache_key.into());
        self
    }

    pub const fn with_service_tier(mut self, tier: XaiServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    pub fn with_safety_identifier(mut self, identifier: impl Into<String>) -> Self {
        self.safety_identifier = Some(identifier.into());
        self
    }
}

/// xAI Responses-specific provider options.
///
/// Serialized options containing MCP tools also contain their server URLs and credentials.
/// `Debug` redacts MCP configuration.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XaiResponsesOptions {
    /// Reasoning effort for Grok Responses models.
    #[serde(
        rename = "reasoningEffort",
        alias = "reasoning_effort",
        skip_serializing_if = "Option::is_none"
    )]
    pub reasoning_effort: Option<XaiResponsesReasoningEffort>,
    /// Reasoning summary verbosity for Responses-style APIs.
    #[serde(
        rename = "reasoningSummary",
        alias = "reasoning_summary",
        skip_serializing_if = "Option::is_none"
    )]
    pub reasoning_summary: Option<XaiReasoningSummary>,
    /// Whether to return token logprobs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    /// Number of top logprobs to return.
    #[serde(
        rename = "topLogprobs",
        alias = "top_logprobs",
        skip_serializing_if = "Option::is_none"
    )]
    pub top_logprobs: Option<u32>,
    /// Whether to allow parallel tool calls.
    #[serde(
        rename = "parallelToolCalls",
        alias = "parallel_tool_calls",
        skip_serializing_if = "Option::is_none"
    )]
    pub parallel_tool_calls: Option<bool>,
    /// Whether to store the response for later retrieval.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// Previous response id for continuing a response chain.
    #[serde(
        rename = "previousResponseId",
        alias = "previous_response_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub previous_response_id: Option<String>,
    /// Stable application-supplied cache key for Responses prompt-cache affinity.
    #[serde(
        rename = "promptCacheKey",
        alias = "prompt_cache_key",
        skip_serializing_if = "Option::is_none"
    )]
    pub prompt_cache_key: Option<String>,
    /// Additional response payload sections to include.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include: Option<Vec<XaiResponseInclude>>,
    /// Request a processing tier for this Responses call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<XaiServiceTier>,
    /// Opaque application-assigned identifier for the end user.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    /// Provider-hosted tools executed by xAI rather than the local runtime.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_tools: Vec<XaiResponsesTool>,
}

impl std::fmt::Debug for XaiResponsesOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("XaiResponsesOptions")
            .field("reasoning_effort", &self.reasoning_effort)
            .field("reasoning_summary", &self.reasoning_summary)
            .field("logprobs", &self.logprobs)
            .field("top_logprobs", &self.top_logprobs)
            .field("parallel_tool_calls", &self.parallel_tool_calls)
            .field("store", &self.store)
            .field(
                "has_previous_response_id",
                &self.previous_response_id.is_some(),
            )
            .field("has_prompt_cache_key", &self.prompt_cache_key.is_some())
            .field("include", &self.include)
            .field("service_tier", &self.service_tier)
            .field("has_safety_identifier", &self.safety_identifier.is_some())
            .field("native_tool_count", &self.native_tools.len())
            .finish()
    }
}

impl XaiResponsesOptions {
    /// Create new xAI Responses options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set reasoning effort.
    pub fn with_reasoning_effort(mut self, effort: impl Into<XaiResponsesReasoningEffort>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Set reasoning summary verbosity.
    pub fn with_reasoning_summary(mut self, summary: impl Into<XaiReasoningSummary>) -> Self {
        self.reasoning_summary = Some(summary.into());
        self
    }

    /// Enable or disable logprobs in the response.
    pub fn with_logprobs(mut self, enabled: bool) -> Self {
        self.logprobs = Some(enabled);
        self
    }

    /// Request the number of top logprobs for each output token.
    pub fn with_top_logprobs(mut self, count: u32) -> Self {
        self.top_logprobs = Some(count);
        self.logprobs = Some(true);
        self
    }

    /// Enable or disable parallel tool calls.
    pub fn with_parallel_tool_calls(mut self, enabled: bool) -> Self {
        self.parallel_tool_calls = Some(enabled);
        self
    }

    /// Control response storage.
    pub fn with_store(mut self, store: bool) -> Self {
        self.store = Some(store);
        self
    }

    /// Continue from a previous response id.
    pub fn with_previous_response(mut self, response_id: impl Into<String>) -> Self {
        self.previous_response_id = Some(response_id.into());
        self
    }

    /// Attach a stable xAI prompt-cache key to this Responses call.
    pub fn with_prompt_cache_key(mut self, prompt_cache_key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(prompt_cache_key.into());
        self
    }

    /// Request additional response sections.
    pub fn with_include<I, T>(mut self, include: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<XaiResponseInclude>,
    {
        self.include = Some(include.into_iter().map(Into::into).collect());
        self
    }

    pub const fn with_service_tier(mut self, tier: XaiServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    pub fn with_safety_identifier(mut self, identifier: impl Into<String>) -> Self {
        self.safety_identifier = Some(identifier.into());
        self
    }

    pub fn with_native_tool(mut self, tool: XaiResponsesTool) -> Self {
        self.native_tools.push(tool);
        self
    }

    pub fn with_native_tools<I>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = XaiResponsesTool>,
    {
        self.native_tools.extend(tools);
        self
    }
}

impl TypedProviderOptions for XaiResponsesOptions {
    const NAMESPACE: &'static str = "xai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(RESPONSES_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_logprobs(self.logprobs, self.top_logprobs)?;
        validate_non_empty_id("previous_response_id", self.previous_response_id.as_deref())?;
        validate_non_empty_id("prompt_cache_key", self.prompt_cache_key.as_deref())?;
        validate_non_empty_id("safety_identifier", self.safety_identifier.as_deref())?;
        let mut labels = BTreeSet::new();
        for (index, tool) in self.native_tools.iter().enumerate() {
            tool.validate(index)
                .map_err(|reason| rejected(format!("native_tools[{index}]"), reason))?;
            if let XaiResponsesTool::Mcp { options } = tool
                && !labels.insert(options.effective_server_label())
            {
                return Err(rejected(
                    format!("native_tools[{index}].server_label"),
                    "MCP server labels must be unique within one call",
                ));
            }
        }
        Ok(())
    }
}

fn validate_logprobs(
    logprobs: Option<bool>,
    top_logprobs: Option<u32>,
) -> Result<(), ProviderOptionError> {
    validate_top_logprobs(
        top_logprobs,
        8,
        "top_logprobs must be between zero and eight",
    )?;
    if top_logprobs.is_some() && logprobs == Some(false) {
        return Err(rejected(
            "logprobs",
            "logprobs cannot be false when top_logprobs is present",
        ));
    }
    Ok(())
}

fn validate_non_empty_id(path: &str, value: Option<&str>) -> Result<(), ProviderOptionError> {
    if value.is_some_and(|value| value.trim().is_empty() || value.len() > 1024) {
        return Err(rejected(
            path,
            "value must be non-empty and at most 1024 bytes",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xai_chat_options_typed_builders_serialize_chat_fields() {
        let value = serde_json::to_value(
            XaiChatOptions::new()
                .with_reasoning_effort("high")
                .with_top_logprobs(3)
                .with_prompt_cache_key("cache-123")
                .with_parallel_tool_calls(false),
        )
        .expect("serialize xai options");

        assert_eq!(value["reasoningEffort"], serde_json::json!("high"));
        assert_eq!(value["logprobs"], serde_json::json!(true));
        assert_eq!(value["topLogprobs"], serde_json::json!(3));
        assert_eq!(value["parallelToolCalls"], serde_json::json!(false));
        assert_eq!(value["promptCacheKey"], serde_json::json!("cache-123"));
        assert!(value.get("reasoning_effort").is_none());
        assert!(value.get("top_logprobs").is_none());
        assert!(value.get("reasoning_summary").is_none());
        assert!(value.get("store").is_none());
        assert!(value.get("previous_response_id").is_none());
        assert!(value.get("include").is_none());
    }

    #[test]
    fn xai_responses_options_typed_builders_serialize_responses_fields() {
        let value = serde_json::to_value(
            XaiResponsesOptions::new()
                .with_reasoning_effort("medium")
                .with_reasoning_summary("detailed")
                .with_top_logprobs(3)
                .with_parallel_tool_calls(false)
                .with_store(false)
                .with_previous_response("resp_prev_123")
                .with_prompt_cache_key("cache-123")
                .with_include(["file_search_call.results"]),
        )
        .expect("serialize xai responses options");

        assert_eq!(value["reasoningEffort"], serde_json::json!("medium"));
        assert_eq!(value["reasoningSummary"], serde_json::json!("detailed"));
        assert_eq!(value["logprobs"], serde_json::json!(true));
        assert_eq!(value["topLogprobs"], serde_json::json!(3));
        assert_eq!(value["parallelToolCalls"], serde_json::json!(false));
        assert_eq!(value["store"], serde_json::json!(false));
        assert_eq!(
            value["previousResponseId"],
            serde_json::json!("resp_prev_123")
        );
        assert_eq!(value["promptCacheKey"], serde_json::json!("cache-123"));
        assert_eq!(
            value["include"],
            serde_json::json!(["file_search_call.results"])
        );
        assert!(value.get("reasoning_effort").is_none());
        assert!(value.get("reasoning_summary").is_none());
        assert!(value.get("top_logprobs").is_none());
        assert!(value.get("previous_response_id").is_none());
    }

    #[test]
    fn xai_responses_options_preserve_explicit_store_true() {
        let value = serde_json::to_value(
            XaiResponsesOptions::new()
                .with_store(false)
                .with_store(true),
        )
        .expect("serialize xai responses options");

        assert_eq!(value["store"], serde_json::json!(true));
    }

    #[test]
    fn xai_string_enums_keep_known_and_forward_compatible_variants() {
        assert_eq!(
            XaiChatReasoningEffort::from("high"),
            XaiChatReasoningEffort::High
        );
        assert_eq!(
            XaiResponsesReasoningEffort::from("medium"),
            XaiResponsesReasoningEffort::Medium
        );
        assert_eq!(
            XaiReasoningSummary::from("verbose"),
            XaiReasoningSummary::Other("verbose".to_string())
        );
        assert_eq!(
            XaiResponseInclude::from("custom.include.path"),
            XaiResponseInclude::Other("custom.include.path".to_string())
        );
    }

    #[test]
    fn xai_chat_options_deserialize_wire_aliases() {
        let value = serde_json::json!({
            "reasoning_effort": "high",
            "top_logprobs": 3,
            "parallel_tool_calls": false,
            "prompt_cache_key": "cache-123"
        });

        let options: XaiChatOptions =
            serde_json::from_value(value).expect("deserialize xai chat options");

        assert_eq!(options.reasoning_effort, Some(XaiChatReasoningEffort::High));
        assert_eq!(options.top_logprobs, Some(3));
        assert_eq!(options.parallel_tool_calls, Some(false));
        assert_eq!(options.prompt_cache_key.as_deref(), Some("cache-123"));
        assert!(
            serde_json::from_value::<XaiChatOptions>(serde_json::json!({
                "search_parameters": {"mode": "on"}
            }))
            .is_err()
        );
    }

    #[test]
    fn xai_responses_options_deserialize_wire_aliases() {
        let value = serde_json::json!({
            "reasoning_effort": "medium",
            "reasoning_summary": "detailed",
            "logprobs": true,
            "top_logprobs": 3,
            "store": false,
            "previous_response_id": "resp_prev_123",
            "include": ["file_search_call.results"]
        });

        let options: XaiResponsesOptions =
            serde_json::from_value(value).expect("deserialize xai responses options");

        assert_eq!(
            options.reasoning_effort,
            Some(XaiResponsesReasoningEffort::Medium)
        );
        assert_eq!(
            options.reasoning_summary,
            Some(XaiReasoningSummary::Detailed)
        );
        assert_eq!(options.logprobs, Some(true));
        assert_eq!(options.top_logprobs, Some(3));
        assert_eq!(options.store, Some(false));
        assert_eq!(
            options.previous_response_id.as_deref(),
            Some("resp_prev_123")
        );
        assert_eq!(
            options.include,
            Some(vec![XaiResponseInclude::FileSearchCallResults])
        );
    }
}
