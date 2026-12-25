//! Alibaba/Qwen options for the explicit configured provider runtime.
//!
//! These types intentionally separate Chat Completions fields from Responses fields. The two
//! endpoints share an OpenAI-shaped transport, but their provider tools, cache semantics, and
//! source/citation behavior are not interchangeable.

use std::{collections::BTreeSet, fmt};

use crate::anthropic_compatible::MessagesCallOptions;
use crate::internal::language_codec::{option_value, rejected, validate_previous_response_id};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{ModelFamily, ProviderOptionError, ProviderOptions, TypedProviderOptions};
use siumai_protocol_anthropic::messages::{API_MODE_ID as MESSAGES_API_MODE_ID, ThinkingConfig};
use siumai_protocol_openai::chat_completions::API_MODE_ID as CHAT_API_MODE_ID;
use siumai_protocol_openai::responses::API_MODE_ID as RESPONSES_API_MODE_ID;

/// Thinking modes verified for Alibaba's Anthropic-compatible Messages API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
#[non_exhaustive]
pub enum AlibabaMessagesThinking {
    Disabled,
    Enabled { budget_tokens: u64 },
}

impl AlibabaMessagesThinking {
    pub const fn enabled(budget_tokens: u64) -> Self {
        Self::Enabled { budget_tokens }
    }

    const fn protocol(self) -> ThinkingConfig {
        match self {
            Self::Disabled => ThinkingConfig::Disabled,
            Self::Enabled { budget_tokens } => ThinkingConfig::enabled(budget_tokens),
        }
    }
}

/// Typed options for Alibaba's Anthropic-compatible Messages mode.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "snake_case")]
pub struct AlibabaMessagesOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<AlibabaMessagesThinking>,
}

impl AlibabaMessagesOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn with_thinking(mut self, thinking: AlibabaMessagesThinking) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub const fn thinking(&self) -> Option<AlibabaMessagesThinking> {
        self.thinking
    }

    pub fn provider_options(&self) -> Result<ProviderOptions, ProviderOptionError> {
        ProviderOptions::typed(self)
    }

    pub(crate) fn to_engine(&self) -> MessagesCallOptions {
        match self.thinking {
            Some(thinking) => MessagesCallOptions::new().with_thinking(thinking.protocol()),
            None => MessagesCallOptions::new(),
        }
    }
}

impl TypedProviderOptions for AlibabaMessagesOptions {
    const NAMESPACE: &'static str = "alibaba";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(MESSAGES_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if matches!(
            self.thinking,
            Some(AlibabaMessagesThinking::Enabled {
                budget_tokens: 0..=1_023
            })
        ) {
            return Err(rejected(
                "thinking.budget_tokens",
                "thinking budget must be at least 1024 tokens",
            ));
        }
        Ok(())
    }
}

/// One Chat Completions content block that should terminate an explicit prompt-cache prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AlibabaPromptCacheBreakpoint {
    pub message_index: usize,
    pub content_index: usize,
}

pub(super) const MAX_CHAT_CACHE_BREAKPOINTS: usize = 4;

impl AlibabaPromptCacheBreakpoint {
    pub const fn new(message_index: usize, content_index: usize) -> Self {
        Self {
            message_index,
            content_index,
        }
    }
}

/// Qwen reasoning effort accepted by the Chat and Responses adapters.
/// Alibaba uses `reasoning_effort` in Chat and `reasoning.effort` in Responses.
/// The effective level varies by model according to Alibaba's documented mappings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlibabaReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl AlibabaReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// Alibaba Chat Completions web-search strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlibabaSearchStrategy {
    Turbo,
    Max,
    Agent,
}

/// Search controls for Alibaba's compatible Chat endpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct AlibabaSearchOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_strategy: Option<AlibabaSearchStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forced_search: Option<bool>,
}

impl AlibabaSearchOptions {
    pub const fn agent() -> Self {
        Self {
            search_strategy: Some(AlibabaSearchStrategy::Agent),
            forced_search: None,
        }
    }

    pub const fn with_strategy(mut self, strategy: AlibabaSearchStrategy) -> Self {
        self.search_strategy = Some(strategy);
        self
    }

    pub const fn with_forced_search(mut self, enabled: bool) -> Self {
        self.forced_search = Some(enabled);
        self
    }
}

/// Prompt-cache lifetime for Model Studio's documented top-level cache controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlibabaPromptCacheTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

/// Optional cache-prefix selection mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlibabaPromptCacheMode {
    Implicit,
    Explicit,
}

/// Request-wide prompt-cache controls on Qwen4 Chat Completions and Responses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlibabaPromptCacheOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<AlibabaPromptCacheMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl: Option<AlibabaPromptCacheTtl>,
}

impl AlibabaPromptCacheOptions {
    pub const fn new(mode: AlibabaPromptCacheMode) -> Self {
        Self {
            mode: Some(mode),
            ttl: None,
        }
    }

    pub const fn with_ttl(mut self, ttl: AlibabaPromptCacheTtl) -> Self {
        self.ttl = Some(ttl);
        self
    }
}

/// Provider-owned Chat Completions options for Qwen.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct AlibabaChatOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<AlibabaReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<AlibabaPromptCacheOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_search: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_options: Option<AlibabaSearchOptions>,
    /// Indexed breakpoints. At most four distinct content nodes may be marked across
    /// these breakpoints and direct content cache annotations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_cache_breakpoints: Vec<AlibabaPromptCacheBreakpoint>,
}

impl AlibabaChatOptions {
    pub const fn new() -> Self {
        Self {
            enable_thinking: None,
            preserve_thinking: None,
            thinking_budget: None,
            reasoning_effort: None,
            prompt_cache_options: None,
            parallel_tool_calls: None,
            enable_search: None,
            search_options: None,
            prompt_cache_breakpoints: Vec::new(),
        }
    }

    pub const fn with_enable_thinking(mut self, enabled: bool) -> Self {
        self.enable_thinking = Some(enabled);
        self
    }

    /// Control whether multi-turn reasoning history (`reasoning_content`) is preserved across turns.
    pub const fn with_preserve_thinking(mut self, enabled: bool) -> Self {
        self.preserve_thinking = Some(enabled);
        self
    }

    pub const fn with_thinking_budget(mut self, budget: u32) -> Self {
        self.thinking_budget = Some(budget);
        self
    }

    pub const fn with_reasoning_effort(mut self, effort: AlibabaReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub const fn with_prompt_cache_options(mut self, options: AlibabaPromptCacheOptions) -> Self {
        self.prompt_cache_options = Some(options);
        self
    }

    pub const fn with_parallel_tool_calls(mut self, enabled: bool) -> Self {
        self.parallel_tool_calls = Some(enabled);
        self
    }

    pub const fn with_enable_search(mut self, enabled: bool) -> Self {
        self.enable_search = Some(enabled);
        self
    }

    pub const fn with_search_options(mut self, options: AlibabaSearchOptions) -> Self {
        self.search_options = Some(options);
        self
    }

    pub fn with_prompt_cache_breakpoint(
        mut self,
        breakpoint: AlibabaPromptCacheBreakpoint,
    ) -> Self {
        self.prompt_cache_breakpoints.push(breakpoint);
        self
    }
}

impl TypedProviderOptions for AlibabaChatOptions {
    const NAMESPACE: &'static str = "alibaba";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(CHAT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.thinking_budget == Some(0) {
            return Err(rejected(
                "thinking_budget",
                "thinking budget must be greater than zero",
            ));
        }
        if self.thinking_budget.is_some() && self.reasoning_effort.is_some() {
            return Err(rejected(
                "thinking_budget",
                "cannot be combined with reasoning_effort",
            ));
        }
        if self.enable_thinking == Some(false)
            && (self.thinking_budget.is_some()
                || self
                    .reasoning_effort
                    .is_some_and(|effort| effort != AlibabaReasoningEffort::None))
        {
            return Err(rejected(
                "enable_thinking",
                "conflicts with the requested thinking depth",
            ));
        }
        if self.enable_thinking == Some(true)
            && self.reasoning_effort == Some(AlibabaReasoningEffort::None)
        {
            return Err(rejected(
                "reasoning_effort",
                "conflicts with enabled thinking",
            ));
        }
        if self.search_options.is_some() && self.enable_search != Some(true) {
            return Err(rejected(
                "search_options",
                "search_options requires enable_search=true",
            ));
        }
        let mut distinct = BTreeSet::new();
        if self.prompt_cache_breakpoints.iter().any(|breakpoint| {
            distinct.insert(breakpoint) && distinct.len() > MAX_CHAT_CACHE_BREAKPOINTS
        }) {
            return Err(rejected(
                "prompt_cache_breakpoints",
                "Alibaba accepts at most four explicit prompt-cache breakpoints",
            ));
        }
        Ok(())
    }
}

/// Alibaba Responses built-in tools.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AlibabaResponsesTool {
    WebSearch,
    WebExtractor,
    CodeInterpreter,
    WebSearchImage,
    ImageSearch,
    FileSearch {
        vector_store_ids: Vec<String>,
    },
    Mcp {
        server_protocol: String,
        server_label: String,
        server_url: String,
    },
}

impl fmt::Debug for AlibabaResponsesTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::WebSearch => "WebSearch",
            Self::WebExtractor => "WebExtractor",
            Self::CodeInterpreter => "CodeInterpreter",
            Self::WebSearchImage => "WebSearchImage",
            Self::ImageSearch => "ImageSearch",
            Self::FileSearch { .. } => "FileSearch([REDACTED])",
            Self::Mcp { .. } => "Mcp([REDACTED])",
        })
    }
}

impl AlibabaResponsesTool {
    pub fn web_search() -> Self {
        Self::WebSearch
    }

    pub fn file_search(vector_store_id: impl Into<String>) -> Self {
        Self::FileSearch {
            vector_store_ids: vec![vector_store_id.into()],
        }
    }

    pub fn mcp(
        server_protocol: impl Into<String>,
        server_label: impl Into<String>,
        server_url: impl Into<String>,
    ) -> Self {
        // Authenticated MCP headers are deliberately not modeled as request options.
        // This profile currently supports only MCP servers that need no custom credentials.
        Self::Mcp {
            server_protocol: server_protocol.into(),
            server_label: server_label.into(),
            server_url: server_url.into(),
        }
    }

    pub fn as_value(&self) -> Result<Value, ProviderOptionError> {
        option_value(self)
    }

    fn validate(&self, index: usize) -> Result<(), ProviderOptionError> {
        match self {
            Self::FileSearch { vector_store_ids } => {
                if !matches!(vector_store_ids.as_slice(), [id] if !id.trim().is_empty()) {
                    return Err(rejected(
                        format!("native_tools[{index}].vector_store_ids"),
                        "Alibaba file_search requires exactly one non-empty vector store id",
                    ));
                }
            }
            Self::Mcp {
                server_protocol,
                server_label,
                server_url,
            } => {
                if server_protocol.trim().is_empty()
                    || server_label.trim().is_empty()
                    || server_url.trim().is_empty()
                {
                    return Err(rejected(
                        format!("native_tools[{index}]"),
                        "Alibaba MCP requires protocol, label, and URL",
                    ));
                }
            }
            Self::WebSearch
            | Self::WebExtractor
            | Self::CodeInterpreter
            | Self::WebSearchImage
            | Self::ImageSearch => {}
        }
        Ok(())
    }
}

/// Provider-owned Responses options for Qwen.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct AlibabaResponsesOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<AlibabaReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<AlibabaPromptCacheOptions>,
    /// Enables the native `x-dashscope-session-cache: enable` wire header.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_cache: Option<bool>,
    /// Provider-native Responses tools, extracted by the configured codec policy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_tools: Vec<AlibabaResponsesTool>,
}

impl fmt::Debug for AlibabaResponsesOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AlibabaResponsesOptions")
            .field(
                "previous_response_id",
                &self.previous_response_id.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "conversation",
                &self.conversation.as_ref().map(|_| "[REDACTED]"),
            )
            .field("store", &self.store)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("prompt_cache_options", &self.prompt_cache_options)
            .field("session_cache", &self.session_cache)
            .field("native_tools", &self.native_tools)
            .finish()
    }
}

impl AlibabaResponsesOptions {
    pub const fn new() -> Self {
        Self {
            previous_response_id: None,
            conversation: None,
            store: None,
            reasoning_effort: None,
            prompt_cache_options: None,
            session_cache: None,
            native_tools: Vec::new(),
        }
    }

    pub fn with_previous_response_id(mut self, value: impl Into<String>) -> Self {
        self.previous_response_id = Some(value.into());
        self
    }

    pub fn with_conversation(mut self, value: Value) -> Self {
        self.conversation = Some(value);
        self
    }

    pub const fn with_store(mut self, enabled: bool) -> Self {
        self.store = Some(enabled);
        self
    }

    pub const fn with_reasoning_effort(mut self, value: AlibabaReasoningEffort) -> Self {
        self.reasoning_effort = Some(value);
        self
    }

    pub const fn with_prompt_cache_options(mut self, options: AlibabaPromptCacheOptions) -> Self {
        self.prompt_cache_options = Some(options);
        self
    }

    pub const fn with_session_cache(mut self, enabled: bool) -> Self {
        self.session_cache = Some(enabled);
        self
    }

    pub fn with_native_tool(mut self, tool: AlibabaResponsesTool) -> Self {
        self.native_tools.push(tool);
        self
    }
}

impl TypedProviderOptions for AlibabaResponsesOptions {
    const NAMESPACE: &'static str = "alibaba";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(RESPONSES_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_previous_response_id(self.previous_response_id.as_deref())?;
        for (index, tool) in self.native_tools.iter().enumerate() {
            tool.validate(index)?;
        }
        Ok(())
    }
}

/// Explicit Responses-session cache wire header used by Alibaba Model Studio.
pub const ALIBABA_SESSION_CACHE_HEADER: &str = "x-dashscope-session-cache";
