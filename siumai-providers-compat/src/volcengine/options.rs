//! Volcengine ARK provider options.
//!
//! ARK's Chat and Responses endpoints are OpenAI-shaped but not fully OpenAI-compatible. These
//! typed options preserve ARK-only thinking, caching, and built-in-tool semantics without putting
//! them into provider-neutral core requests.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;
pub use siumai_core::ReasoningEffort as ArkReasoningEffort;
use siumai_core::{ModelFamily, ProviderOptionError, TypedProviderOptions};
use siumai_protocol_openai::chat_completions::API_MODE_ID as CHAT_API_MODE_ID;
use siumai_protocol_openai::responses::API_MODE_ID as RESPONSES_API_MODE_ID;

use crate::internal::language_codec::{
    option_value, rejected, validate_previous_response_id, validate_top_logprobs,
};

/// ARK thinking mode. `auto` is supported only by selected models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArkThinkingType {
    Enabled,
    Disabled,
    Auto,
}

/// ARK Chat and Responses thinking object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArkThinking {
    #[serde(rename = "type")]
    pub r#type: ArkThinkingType,
}

impl ArkThinking {
    pub const fn enabled() -> Self {
        Self {
            r#type: ArkThinkingType::Enabled,
        }
    }

    pub const fn disabled() -> Self {
        Self {
            r#type: ArkThinkingType::Disabled,
        }
    }

    pub const fn auto() -> Self {
        Self {
            r#type: ArkThinkingType::Auto,
        }
    }
}

/// Provider-owned ARK Chat options.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ArkChatOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ArkThinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ArkReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,
}

impl ArkChatOptions {
    pub const fn new() -> Self {
        Self {
            thinking: None,
            reasoning_effort: None,
            parallel_tool_calls: None,
            service_tier: None,
            logprobs: None,
            top_logprobs: None,
        }
    }

    pub const fn with_thinking(mut self, value: ArkThinking) -> Self {
        self.thinking = Some(value);
        self
    }

    pub const fn with_reasoning_effort(mut self, effort: ArkReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub const fn with_parallel_tool_calls(mut self, enabled: bool) -> Self {
        self.parallel_tool_calls = Some(enabled);
        self
    }

    pub fn with_service_tier(mut self, value: impl Into<String>) -> Self {
        self.service_tier = Some(value.into());
        self
    }

    pub const fn with_logprobs(mut self, enabled: bool) -> Self {
        self.logprobs = Some(enabled);
        self
    }

    pub const fn with_top_logprobs(mut self, value: u8) -> Self {
        self.top_logprobs = Some(value);
        self
    }
}

impl TypedProviderOptions for ArkChatOptions {
    const NAMESPACE: &'static str = "volcengine";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(CHAT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_reasoning(self.thinking, self.reasoning_effort)?;
        validate_top_logprobs(
            self.top_logprobs.map(u32::from),
            20,
            "ARK top_logprobs must not exceed 20",
        )?;
        if self.top_logprobs.is_some() && self.logprobs != Some(true) {
            return Err(rejected("top_logprobs", "requires logprobs=true"));
        }
        Ok(())
    }
}

/// ARK Responses caching declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ArkCaching {
    pub r#type: ArkCachingType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArkCachingType {
    Enabled,
    Disabled,
}

impl ArkCaching {
    pub const fn enabled() -> Self {
        Self {
            r#type: ArkCachingType::Enabled,
            prefix: None,
        }
    }

    pub const fn disabled() -> Self {
        Self {
            r#type: ArkCachingType::Disabled,
            prefix: None,
        }
    }

    pub const fn with_prefix(mut self, enabled: bool) -> Self {
        self.prefix = Some(enabled);
        self
    }
}

/// ARK Responses built-in tools.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ArkResponsesTool {
    WebSearch {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        sources: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        max_keyword: Option<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        limit: Option<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        user_location: Option<Value>,
    },
    ImageProcess,
    KnowledgeSearch {
        knowledge_resource_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        limit: Option<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        dense_weight: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        ranking_options: Option<Value>,
    },
    Mcp(ArkMcpTool),
}

impl fmt::Debug for ArkResponsesTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WebSearch {
                max_keyword, limit, ..
            } => formatter
                .debug_struct("WebSearch")
                .field("max_keyword", max_keyword)
                .field("limit", limit)
                .finish_non_exhaustive(),
            Self::ImageProcess => formatter.write_str("ImageProcess"),
            Self::KnowledgeSearch {
                limit,
                dense_weight,
                ..
            } => formatter
                .debug_struct("KnowledgeSearch")
                .field("limit", limit)
                .field("dense_weight", dense_weight)
                .finish_non_exhaustive(),
            Self::Mcp(tool) => formatter.debug_tuple("Mcp").field(tool).finish(),
        }
    }
}

/// Remote MCP approval policy for ARK Responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ArkMcpApproval {
    Always,
    Never,
}

/// Typed ARK Remote MCP server declaration.
///
/// Provider-controlled authorization headers are intentionally excluded. Callers should use an
/// MCP endpoint whose own authentication policy is appropriate for the remote service.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct ArkMcpTool {
    server_label: String,
    server_url: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    allowed_tools: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    require_approval: Option<ArkMcpApproval>,
}

impl fmt::Debug for ArkMcpTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkMcpTool")
            .field("server_url", &"[REDACTED]")
            .field("allowed_tool_count", &self.allowed_tools.len())
            .field("require_approval", &self.require_approval)
            .finish_non_exhaustive()
    }
}

impl ArkMcpTool {
    pub fn new(label: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            server_label: label.into(),
            server_url: url.into(),
            allowed_tools: Vec::new(),
            require_approval: None,
        }
    }

    pub fn with_allowed_tool(mut self, tool_name: impl Into<String>) -> Self {
        let tool_name = tool_name.into();
        if !self.allowed_tools.contains(&tool_name) {
            self.allowed_tools.push(tool_name);
        }
        self
    }

    pub const fn with_approval(mut self, approval: ArkMcpApproval) -> Self {
        self.require_approval = Some(approval);
        self
    }

    pub fn server_label(&self) -> &str {
        &self.server_label
    }

    pub fn server_url(&self) -> &str {
        &self.server_url
    }

    pub fn allowed_tools(&self) -> &[String] {
        &self.allowed_tools
    }

    pub const fn approval(&self) -> Option<ArkMcpApproval> {
        self.require_approval
    }

    fn validate(&self, index: usize) -> Result<(), ProviderOptionError> {
        let uri = self.server_url.parse::<http::Uri>().ok();
        if self.server_label.trim().is_empty()
            || self.server_label != self.server_label.trim()
            || self.server_label.len() > 128
            || self.server_label.chars().any(char::is_control)
            || uri.as_ref().and_then(http::Uri::scheme_str) != Some("https")
            || uri.as_ref().and_then(http::Uri::host).is_none()
        {
            return Err(rejected(
                format!("native_tools[{index}]"),
                "ARK MCP requires a bounded label and an absolute HTTPS URL",
            ));
        }
        if self.allowed_tools.len() > 128
            || self.allowed_tools.iter().any(|tool| {
                tool.trim().is_empty()
                    || tool != tool.trim()
                    || tool.len() > 128
                    || tool.chars().any(char::is_control)
            })
        {
            return Err(rejected(
                format!("native_tools[{index}].allowed_tools"),
                "ARK MCP allowed tool names are invalid or excessive",
            ));
        }
        Ok(())
    }
}

impl ArkResponsesTool {
    pub fn web_search() -> Self {
        Self::WebSearch {
            sources: Vec::new(),
            max_keyword: None,
            limit: None,
            user_location: None,
        }
    }

    pub fn knowledge_search(resource_id: impl Into<String>) -> Self {
        Self::KnowledgeSearch {
            knowledge_resource_id: resource_id.into(),
            limit: None,
            dense_weight: None,
            ranking_options: None,
        }
    }

    pub fn mcp(label: impl Into<String>, url: impl Into<String>) -> Self {
        Self::Mcp(ArkMcpTool::new(label, url))
    }

    pub fn remote_mcp(tool: ArkMcpTool) -> Self {
        Self::Mcp(tool)
    }

    pub fn as_value(&self) -> Result<Value, ProviderOptionError> {
        option_value(self)
    }

    fn validate(&self, index: usize) -> Result<(), ProviderOptionError> {
        match self {
            Self::WebSearch {
                max_keyword, limit, ..
            } => {
                if max_keyword.is_some_and(|value| !(1..=50).contains(&value))
                    || limit.is_some_and(|value| !(1..=50).contains(&value))
                {
                    return Err(rejected(
                        format!("native_tools[{index}]"),
                        "ARK web_search limits are outside the documented range",
                    ));
                }
            }
            Self::KnowledgeSearch {
                knowledge_resource_id,
                dense_weight,
                ..
            } => {
                if knowledge_resource_id.trim().is_empty()
                    || dense_weight.is_some_and(|value| !(0.0..=1.0).contains(&value))
                {
                    return Err(rejected(
                        format!("native_tools[{index}]"),
                        "ARK knowledge_search resource and dense_weight are invalid",
                    ));
                }
            }
            Self::Mcp(tool) => tool.validate(index)?,
            Self::ImageProcess => {}
        }
        Ok(())
    }
}

/// Provider-owned ARK Responses options.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ArkResponsesOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ArkThinking>,
    /// Encoded as `reasoning.effort` by the Responses codec.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ArkReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caching: Option<ArkCaching>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expire_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tool_calls: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_management: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_tools: Vec<ArkResponsesTool>,
}

impl fmt::Debug for ArkResponsesOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkResponsesOptions")
            .field("thinking", &self.thinking)
            .field("reasoning_effort", &self.reasoning_effort)
            .field(
                "previous_response_id",
                &self.previous_response_id.as_ref().map(|_| "[REDACTED]"),
            )
            .field("store", &self.store)
            .field("caching", &self.caching)
            .field("expire_at", &self.expire_at)
            .field("max_tool_calls", &self.max_tool_calls)
            .field(
                "context_management",
                &self.context_management.as_ref().map(|_| "[REDACTED]"),
            )
            .field("native_tools", &self.native_tools)
            .finish()
    }
}

impl ArkResponsesOptions {
    pub const fn new() -> Self {
        Self {
            thinking: None,
            reasoning_effort: None,
            previous_response_id: None,
            store: None,
            caching: None,
            expire_at: None,
            max_tool_calls: None,
            context_management: None,
            native_tools: Vec::new(),
        }
    }

    pub const fn with_thinking(mut self, thinking: ArkThinking) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub const fn with_reasoning_effort(mut self, effort: ArkReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub fn with_previous_response_id(mut self, value: impl Into<String>) -> Self {
        self.previous_response_id = Some(value.into());
        self
    }

    pub const fn with_store(mut self, enabled: bool) -> Self {
        self.store = Some(enabled);
        self
    }

    pub fn with_caching(mut self, value: ArkCaching) -> Self {
        self.caching = Some(value);
        self
    }

    pub const fn with_expire_at(mut self, unix_timestamp_seconds: i64) -> Self {
        self.expire_at = Some(unix_timestamp_seconds);
        self
    }

    pub const fn with_max_tool_calls(mut self, maximum: i64) -> Self {
        self.max_tool_calls = Some(maximum);
        self
    }

    pub fn with_context_management(mut self, value: Value) -> Self {
        self.context_management = Some(value);
        self
    }

    pub fn with_native_tool(mut self, value: ArkResponsesTool) -> Self {
        self.native_tools.push(value);
        self
    }
}

impl TypedProviderOptions for ArkResponsesOptions {
    const NAMESPACE: &'static str = "volcengine";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(RESPONSES_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_reasoning(self.thinking, self.reasoning_effort)?;
        validate_previous_response_id(self.previous_response_id.as_deref())?;
        if self.expire_at.is_some_and(|value| value <= 0) {
            return Err(rejected(
                "expire_at",
                "ARK expiration timestamp must be greater than zero",
            ));
        }
        if self.max_tool_calls.is_some_and(|value| value <= 0) {
            return Err(rejected(
                "max_tool_calls",
                "ARK max_tool_calls must be greater than zero",
            ));
        }
        if let Some(caching) = &self.caching
            && caching.r#type == ArkCachingType::Disabled
            && caching.prefix.is_some()
        {
            return Err(rejected(
                "caching.prefix",
                "ARK disabled caching cannot declare a prefix",
            ));
        }
        for (index, tool) in self.native_tools.iter().enumerate() {
            tool.validate(index)?;
        }
        Ok(())
    }
}

pub(super) fn validate_reasoning(
    thinking: Option<ArkThinking>,
    effort: Option<ArkReasoningEffort>,
) -> Result<(), ProviderOptionError> {
    if let (Some(thinking), Some(effort)) = (thinking, effort) {
        if thinking.r#type == ArkThinkingType::Disabled
            && !matches!(
                effort,
                ArkReasoningEffort::None | ArkReasoningEffort::Minimal
            )
        {
            return Err(rejected(
                "reasoning_effort",
                "conflicts with disabled thinking",
            ));
        }
        if thinking.r#type == ArkThinkingType::Enabled && effort == ArkReasoningEffort::None {
            return Err(rejected(
                "reasoning_effort",
                "conflicts with enabled thinking",
            ));
        }
    }
    Ok(())
}

pub const ARK_BETA_IMAGE_PROCESS_HEADER: &str = "ark-beta-image-process";
pub const ARK_BETA_KNOWLEDGE_SEARCH_HEADER: &str = "ark-beta-knowledge-search";
pub const ARK_BETA_MCP_HEADER: &str = "ark-beta-mcp";
