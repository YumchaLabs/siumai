use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_compat_core::anthropic_compatible::MessagesCallOptions;
use siumai_core::{
    LanguageRequest, Message, MessageRole, ModelFamily, ProviderOptionError, ProviderOptions,
    TypedProviderOptions,
};
use siumai_protocol_anthropic::messages::{
    API_MODE_ID, CacheControl, CacheTtl, ContextManagement, InferenceGeo, InferenceSpeed,
    McpServer, MessagesContainer, MessagesMetadata, MessagesRequestOptions,
    MessagesServiceTierPreference, MessagesTokenCountOptions, OnDemandCompaction, OutputEffort,
    ServerFallbacks, ThinkingBlockBinding, ThinkingConfig, ThinkingDisplay,
    ThinkingPrefixMismatchBehavior, TokenTaskBudget, is_protected_option_field,
};

use crate::annotations::AnthropicCacheTtl;

/// Anthropic extended-thinking policy for one Messages call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
#[non_exhaustive]
pub enum AnthropicThinking {
    Disabled,
    Enabled {
        budget_tokens: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        display: Option<ThinkingDisplay>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block_binding: Option<ThinkingBlockBinding>,
    },
    Adaptive {
        #[serde(skip_serializing_if = "Option::is_none")]
        display: Option<ThinkingDisplay>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block_binding: Option<ThinkingBlockBinding>,
    },
    /// Disable up-front thinking while preserving thinking between tool calls.
    #[serde(rename = "between_tools")]
    BetweenTools,
}

impl AnthropicThinking {
    pub const fn enabled(budget_tokens: u64) -> Self {
        Self::Enabled {
            budget_tokens,
            display: None,
            block_binding: None,
        }
    }

    pub const fn adaptive() -> Self {
        Self::Adaptive {
            display: None,
            block_binding: None,
        }
    }

    pub const fn with_display(self, display: ThinkingDisplay) -> Self {
        match self {
            Self::Disabled | Self::BetweenTools => self,
            Self::Enabled {
                budget_tokens,
                block_binding,
                ..
            } => Self::Enabled {
                budget_tokens,
                display: Some(display),
                block_binding,
            },
            Self::Adaptive { block_binding, .. } => Self::Adaptive {
                display: Some(display),
                block_binding,
            },
        }
    }

    pub const fn with_block_binding(self, block_binding: ThinkingBlockBinding) -> Self {
        match self {
            Self::Disabled | Self::BetweenTools => self,
            Self::Enabled {
                budget_tokens,
                display,
                ..
            } => Self::Enabled {
                budget_tokens,
                display,
                block_binding: Some(block_binding),
            },
            Self::Adaptive { display, .. } => Self::Adaptive {
                display,
                block_binding: Some(block_binding),
            },
        }
    }

    pub const fn with_prefix_mismatch_behavior(
        self,
        behavior: ThinkingPrefixMismatchBehavior,
    ) -> Self {
        self.with_block_binding(ThinkingBlockBinding::new(behavior))
    }

    pub const fn block_binding(self) -> Option<ThinkingBlockBinding> {
        match self {
            Self::Disabled | Self::BetweenTools => None,
            Self::Enabled { block_binding, .. } | Self::Adaptive { block_binding, .. } => {
                block_binding
            }
        }
    }

    const fn without_block_binding(self) -> Self {
        match self {
            Self::Disabled => Self::Disabled,
            Self::BetweenTools => Self::BetweenTools,
            Self::Enabled {
                budget_tokens,
                display,
                ..
            } => Self::Enabled {
                budget_tokens,
                display,
                block_binding: None,
            },
            Self::Adaptive { display, .. } => Self::Adaptive {
                display,
                block_binding: None,
            },
        }
    }

    const fn protocol(self) -> ThinkingConfig {
        match self {
            Self::Disabled => ThinkingConfig::Disabled,
            Self::BetweenTools => ThinkingConfig::BetweenTools,
            Self::Enabled {
                budget_tokens,
                display,
                ..
            } => ThinkingConfig::Enabled {
                budget_tokens,
                display,
            },
            Self::Adaptive { display, .. } => ThinkingConfig::Adaptive { display },
        }
    }
}

/// Typed call options for Anthropic's Messages API.
///
/// Unknown request fields can be carried in `extra`. Exact top-level canonical
/// request and transport-authority names remain protected; nested provider-body
/// data is bounded by the protocol codec and does not gain HTTP authority.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "snake_case")]
pub struct AnthropicMessagesOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<MessagesMetadata>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<AnthropicThinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_block_binding: Option<ThinkingBlockBinding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_effort: Option<OutputEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    task_budget: Option<TokenTaskBudget>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fallbacks: Option<ServerFallbacks>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disable_parallel_tool_use: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<MessagesServiceTierPreference>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speed: Option<InferenceSpeed>,
    #[serde(skip_serializing_if = "Option::is_none")]
    inference_geo: Option<InferenceGeo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    container: Option<MessagesContainer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_management: Option<ContextManagement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compaction: Option<OnDemandCompaction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mcp_servers: Option<Vec<McpServer>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    extra: BTreeMap<String, Value>,
}

impl fmt::Debug for AnthropicMessagesOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AnthropicMessagesOptions")
            .field("has_metadata", &self.metadata.is_some())
            .field("has_thinking", &self.thinking.is_some())
            .field(
                "has_thinking_block_binding",
                &self.effective_thinking_block_binding().is_some(),
            )
            .field("has_output_effort", &self.output_effort.is_some())
            .field("has_task_budget", &self.task_budget.is_some())
            .field("has_fallbacks", &self.fallbacks.is_some())
            .field("has_top_k", &self.top_k.is_some())
            .field("disable_parallel_tool_use", &self.disable_parallel_tool_use)
            .field("has_service_tier", &self.service_tier.is_some())
            .field("has_cache_control", &self.cache_control.is_some())
            .field("has_speed", &self.speed.is_some())
            .field("has_inference_geo", &self.inference_geo.is_some())
            .field("has_container", &self.container.is_some())
            .field("has_context_management", &self.context_management.is_some())
            .field("has_compaction", &self.compaction.is_some())
            .field("mcp_server_count", &self.mcp_servers.as_ref().map(Vec::len))
            .field("extra_field_count", &self.extra.len())
            .finish()
    }
}

impl AnthropicMessagesOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn metadata(&self) -> Option<&MessagesMetadata> {
        self.metadata.as_ref()
    }

    pub const fn thinking(&self) -> Option<AnthropicThinking> {
        self.thinking
    }

    pub const fn thinking_block_binding(&self) -> Option<ThinkingBlockBinding> {
        self.effective_thinking_block_binding()
    }

    const fn effective_thinking_block_binding(&self) -> Option<ThinkingBlockBinding> {
        match self.thinking_block_binding {
            Some(binding) => Some(binding),
            None => match self.thinking {
                Some(thinking) => thinking.block_binding(),
                None => None,
            },
        }
    }

    pub const fn output_effort(&self) -> Option<OutputEffort> {
        self.output_effort
    }

    pub const fn task_budget(&self) -> Option<TokenTaskBudget> {
        self.task_budget
    }

    pub fn fallbacks(&self) -> Option<&ServerFallbacks> {
        self.fallbacks.as_ref()
    }

    pub const fn top_k(&self) -> Option<u64> {
        self.top_k
    }

    pub const fn disable_parallel_tool_use(&self) -> Option<bool> {
        self.disable_parallel_tool_use
    }

    pub const fn service_tier(&self) -> Option<MessagesServiceTierPreference> {
        self.service_tier
    }

    pub const fn automatic_cache_ttl(&self) -> Option<AnthropicCacheTtl> {
        match self.cache_control {
            Some(cache_control) => match cache_control.ttl() {
                CacheTtl::FiveMinutes => Some(AnthropicCacheTtl::FiveMinutes),
                CacheTtl::OneHour => Some(AnthropicCacheTtl::OneHour),
            },
            None => None,
        }
    }

    pub const fn speed(&self) -> Option<InferenceSpeed> {
        self.speed
    }

    pub const fn inference_geo(&self) -> Option<InferenceGeo> {
        self.inference_geo
    }

    pub fn container(&self) -> Option<&MessagesContainer> {
        self.container.as_ref()
    }

    pub fn context_management(&self) -> Option<&ContextManagement> {
        self.context_management.as_ref()
    }

    pub fn compaction(&self) -> Option<&OnDemandCompaction> {
        self.compaction.as_ref()
    }

    pub fn mcp_servers(&self) -> Option<&[McpServer]> {
        self.mcp_servers.as_deref()
    }

    pub fn extra(&self) -> &BTreeMap<String, Value> {
        &self.extra
    }

    pub fn with_metadata(mut self, metadata: MessagesMetadata) -> Self {
        self.metadata = Some(metadata);
        self
    }

    pub const fn with_thinking(mut self, thinking: AnthropicThinking) -> Self {
        if let Some(binding) = thinking.block_binding() {
            self.thinking_block_binding = Some(binding);
        }
        self.thinking = Some(thinking);
        self
    }

    pub const fn with_thinking_block_binding(mut self, binding: ThinkingBlockBinding) -> Self {
        self.thinking_block_binding = Some(binding);
        if let Some(thinking) = self.thinking {
            self.thinking = Some(thinking.with_block_binding(binding));
        }
        self
    }

    pub const fn with_thinking_prefix_mismatch_behavior(
        self,
        behavior: ThinkingPrefixMismatchBehavior,
    ) -> Self {
        self.with_thinking_block_binding(ThinkingBlockBinding::new(behavior))
    }

    pub const fn without_thinking(mut self) -> Self {
        self.thinking = Some(AnthropicThinking::Disabled);
        self.thinking_block_binding = None;
        self
    }

    pub const fn with_adaptive_thinking(mut self) -> Self {
        self.thinking = Some(AnthropicThinking::adaptive());
        self
    }

    pub const fn with_enabled_thinking(mut self, budget_tokens: u64) -> Self {
        self.thinking = Some(AnthropicThinking::enabled(budget_tokens));
        self
    }

    pub const fn with_output_effort(mut self, effort: OutputEffort) -> Self {
        self.output_effort = Some(effort);
        self
    }

    pub const fn with_task_budget(mut self, task_budget: TokenTaskBudget) -> Self {
        self.task_budget = Some(task_budget);
        self
    }

    pub fn with_fallbacks(mut self, fallbacks: ServerFallbacks) -> Self {
        self.fallbacks = Some(fallbacks);
        self
    }

    pub const fn with_top_k(mut self, top_k: u64) -> Self {
        self.top_k = Some(top_k);
        self
    }

    pub const fn with_disable_parallel_tool_use(mut self, disable: bool) -> Self {
        self.disable_parallel_tool_use = Some(disable);
        self
    }

    pub const fn with_service_tier(mut self, service_tier: MessagesServiceTierPreference) -> Self {
        self.service_tier = Some(service_tier);
        self
    }

    /// Enable request-level automatic prompt caching.
    ///
    /// Explicit cache annotations remain available on messages, content nodes,
    /// and tools. Anthropic counts the automatic target against the same four-slot
    /// breakpoint budget unless the final cacheable block already has the same TTL.
    pub const fn with_automatic_cache(mut self, ttl: AnthropicCacheTtl) -> Self {
        let ttl = match ttl {
            AnthropicCacheTtl::FiveMinutes => CacheTtl::FiveMinutes,
            AnthropicCacheTtl::OneHour => CacheTtl::OneHour,
        };
        self.cache_control = Some(CacheControl::new(ttl));
        self
    }

    pub const fn with_speed(mut self, speed: InferenceSpeed) -> Self {
        self.speed = Some(speed);
        self
    }

    pub fn with_inference_geo(mut self, inference_geo: InferenceGeo) -> Self {
        self.inference_geo = Some(inference_geo);
        self
    }

    pub fn with_container(mut self, container: MessagesContainer) -> Self {
        self.container = Some(container);
        self
    }

    pub fn with_context_management(mut self, context_management: ContextManagement) -> Self {
        self.context_management = Some(context_management);
        self
    }

    /// Summarize this conversation instead of generating a reply.
    pub fn with_compaction(mut self, compaction: OnDemandCompaction) -> Self {
        self.compaction = Some(compaction);
        self
    }

    pub fn with_mcp_servers(mut self, servers: impl IntoIterator<Item = McpServer>) -> Self {
        self.mcp_servers = Some(servers.into_iter().collect());
        self
    }

    pub fn try_with_extra(
        mut self,
        name: impl Into<String>,
        value: Value,
    ) -> Result<Self, ProviderOptionError> {
        let name = name.into();
        if name.trim().is_empty()
            || name.chars().any(char::is_control)
            || is_protected_option_field(&name)
            || matches!(
                name.as_str(),
                "compaction" | "thinking_block_binding" | "disable_parallel_tool_use"
            )
        {
            return Err(ProviderOptionError::Rejected {
                path: name,
                reason: "field is owned by the canonical request or transport".to_string(),
            });
        }
        self.extra.insert(name, value);
        Ok(self)
    }

    /// Erase these options into one call-scoped `anthropic` layer.
    pub fn provider_options(&self) -> Result<ProviderOptions, ProviderOptionError> {
        let mut normalized = self.clone();
        normalized.thinking_block_binding = normalized.effective_thinking_block_binding();
        normalized.thinking = normalized
            .thinking
            .map(AnthropicThinking::without_block_binding);
        ProviderOptions::typed(&normalized)
    }

    pub(crate) fn to_engine(&self) -> MessagesCallOptions {
        let mut extra = self.extra.clone();
        if let Some(compaction) = &self.compaction {
            // The shared engine carries additional body fields through its bounded extension map.
            extra.insert("compaction".to_string(), serde_json::json!(compaction));
        }
        if let Some(binding) = self.effective_thinking_block_binding() {
            extra.insert(
                "thinking_block_binding".to_string(),
                serde_json::json!(binding),
            );
        }
        if let Some(disable) = self.disable_parallel_tool_use {
            extra.insert(
                "disable_parallel_tool_use".to_string(),
                Value::Bool(disable),
            );
        }
        let mut options = MessagesCallOptions::new().with_extra(extra);
        if let Some(metadata) = &self.metadata {
            options = options.with_metadata(metadata.clone());
        }
        if let Some(thinking) = self.thinking {
            options = options.with_thinking(thinking.protocol());
        }
        if let Some(effort) = self.output_effort {
            options = options.with_output_effort(effort);
        }
        if let Some(task_budget) = self.task_budget {
            options = options.with_task_budget(task_budget);
        }
        if let Some(fallbacks) = &self.fallbacks {
            options = options.with_fallbacks(fallbacks.clone());
        }
        if let Some(top_k) = self.top_k {
            options = options.with_top_k(top_k);
        }
        if let Some(service_tier) = self.service_tier {
            options = options.with_service_tier(service_tier);
        }
        if let Some(cache_control) = self.cache_control {
            options = options.with_cache_control(cache_control);
        }
        if let Some(speed) = self.speed {
            options = options.with_speed(speed);
        }
        if let Some(inference_geo) = self.inference_geo {
            options = options.with_inference_geo(inference_geo);
        }
        if let Some(container) = &self.container {
            options = options.with_container(container.clone());
        }
        if let Some(context_management) = &self.context_management {
            options = options.with_context_management(context_management.clone());
        }
        if let Some(mcp_servers) = &self.mcp_servers {
            options = options.with_mcp_servers(mcp_servers.clone());
        }
        options
    }

    pub(crate) fn suppress_tools(&mut self) {
        self.mcp_servers = None;
        self.disable_parallel_tool_use = None;
        if let Some(MessagesContainer::Configured { id, skills }) = &mut self.container
            && !skills.is_empty()
        {
            skills.clear();
            if id.is_none() {
                self.container = None;
            }
        }
        self.extra.retain(|name, _| {
            let name: String = name
                .bytes()
                .filter(u8::is_ascii_alphanumeric)
                .map(|byte| char::from(byte.to_ascii_lowercase()))
                .collect();
            !matches!(
                name.as_str(),
                "tools"
                    | "toolchoice"
                    | "disableparalleltooluse"
                    | "paralleltoolcalls"
                    | "toolconfig"
                    | "nativetools"
                    | "servertools"
                    | "anthropictool"
                    | "anthropictools"
                    | "mcpservers"
                    | "websearch"
                    | "websearchoptions"
                    | "webfetch"
                    | "bash"
                    | "texteditor"
                    | "computeruse"
                    | "codeexecution"
            )
        });
        if let Some(container) = self
            .extra
            .get_mut("container")
            .and_then(Value::as_object_mut)
            && container.remove("skills").is_some()
            && container.is_empty()
        {
            self.extra.remove("container");
        }
    }

    pub(crate) fn to_protocol(&self, stream: bool) -> MessagesRequestOptions {
        let mut options = MessagesRequestOptions::new(stream).with_extra(self.extra.clone());
        if let Some(compaction) = &self.compaction {
            options = options.with_compaction(compaction.clone());
        }
        if let Some(metadata) = &self.metadata {
            options = options.with_metadata(metadata.clone());
        }
        if let Some(thinking) = self.thinking {
            options = options.with_thinking(thinking.protocol());
        }
        if let Some(binding) = self.effective_thinking_block_binding() {
            options = options.with_thinking_block_binding(binding);
        }
        if let Some(effort) = self.output_effort {
            options = options.with_output_effort(effort);
        }
        if let Some(task_budget) = self.task_budget {
            options = options.with_task_budget(task_budget);
        }
        if let Some(fallbacks) = &self.fallbacks {
            options = options.with_fallbacks(fallbacks.clone());
        }
        if let Some(top_k) = self.top_k {
            options = options.with_top_k(top_k);
        }
        if let Some(disable) = self.disable_parallel_tool_use {
            options = options.with_disable_parallel_tool_use(disable);
        }
        if let Some(service_tier) = self.service_tier {
            options = options.with_service_tier(service_tier);
        }
        if let Some(cache_control) = self.cache_control {
            options = options.with_cache_control(cache_control);
        }
        if let Some(speed) = self.speed {
            options = options.with_speed(speed);
        }
        if let Some(inference_geo) = self.inference_geo {
            options = options.with_inference_geo(inference_geo);
        }
        if let Some(container) = &self.container {
            options = options.with_container(container.clone());
        }
        if let Some(context_management) = &self.context_management {
            options = options.with_context_management(context_management.clone());
        }
        if let Some(mcp_servers) = &self.mcp_servers {
            options = options.with_mcp_servers(mcp_servers.clone());
        }
        options
    }
}

/// Typed options accepted by Anthropic's token-count operation.
///
/// Generation controls and Messages-create-only fields are intentionally absent.
#[derive(Debug, Clone, Default)]
pub struct AnthropicTokenCountOptions {
    cache_control: Option<CacheControl>,
    thinking: Option<AnthropicThinking>,
    thinking_block_binding: Option<ThinkingBlockBinding>,
    output_effort: Option<OutputEffort>,
    task_budget: Option<TokenTaskBudget>,
    speed: Option<InferenceSpeed>,
    context_management: Option<ContextManagement>,
    mcp_servers: Option<Vec<McpServer>>,
}

impl AnthropicTokenCountOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn automatic_cache_ttl(&self) -> Option<AnthropicCacheTtl> {
        match self.cache_control {
            Some(cache_control) => match cache_control.ttl() {
                CacheTtl::FiveMinutes => Some(AnthropicCacheTtl::FiveMinutes),
                CacheTtl::OneHour => Some(AnthropicCacheTtl::OneHour),
            },
            None => None,
        }
    }

    pub const fn thinking(&self) -> Option<AnthropicThinking> {
        self.thinking
    }

    pub const fn thinking_block_binding(&self) -> Option<ThinkingBlockBinding> {
        match self.thinking_block_binding {
            Some(binding) => Some(binding),
            None => match self.thinking {
                Some(thinking) => thinking.block_binding(),
                None => None,
            },
        }
    }

    pub const fn output_effort(&self) -> Option<OutputEffort> {
        self.output_effort
    }

    pub const fn task_budget(&self) -> Option<TokenTaskBudget> {
        self.task_budget
    }

    pub const fn speed(&self) -> Option<InferenceSpeed> {
        self.speed
    }

    pub fn context_management(&self) -> Option<&ContextManagement> {
        self.context_management.as_ref()
    }

    pub fn mcp_servers(&self) -> Option<&[McpServer]> {
        self.mcp_servers.as_deref()
    }

    pub const fn with_automatic_cache(mut self, ttl: AnthropicCacheTtl) -> Self {
        let ttl = match ttl {
            AnthropicCacheTtl::FiveMinutes => CacheTtl::FiveMinutes,
            AnthropicCacheTtl::OneHour => CacheTtl::OneHour,
        };
        self.cache_control = Some(CacheControl::new(ttl));
        self
    }

    pub const fn with_thinking(mut self, thinking: AnthropicThinking) -> Self {
        if let Some(binding) = thinking.block_binding() {
            self.thinking_block_binding = Some(binding);
        }
        self.thinking = Some(thinking);
        self
    }

    pub const fn with_thinking_block_binding(mut self, binding: ThinkingBlockBinding) -> Self {
        self.thinking_block_binding = Some(binding);
        if let Some(thinking) = self.thinking {
            self.thinking = Some(thinking.with_block_binding(binding));
        }
        self
    }

    pub const fn with_thinking_prefix_mismatch_behavior(
        self,
        behavior: ThinkingPrefixMismatchBehavior,
    ) -> Self {
        self.with_thinking_block_binding(ThinkingBlockBinding::new(behavior))
    }

    pub const fn with_output_effort(mut self, output_effort: OutputEffort) -> Self {
        self.output_effort = Some(output_effort);
        self
    }

    pub const fn with_task_budget(mut self, task_budget: TokenTaskBudget) -> Self {
        self.task_budget = Some(task_budget);
        self
    }

    pub const fn with_speed(mut self, speed: InferenceSpeed) -> Self {
        self.speed = Some(speed);
        self
    }

    pub fn with_context_management(mut self, context_management: ContextManagement) -> Self {
        self.context_management = Some(context_management);
        self
    }

    pub fn with_mcp_servers(mut self, servers: impl IntoIterator<Item = McpServer>) -> Self {
        self.mcp_servers = Some(servers.into_iter().collect());
        self
    }

    pub(crate) fn to_protocol(&self) -> MessagesTokenCountOptions {
        let mut options = MessagesTokenCountOptions::new();
        if let Some(cache_control) = self.cache_control {
            options = options.with_cache_control(cache_control);
        }
        if let Some(thinking) = self.thinking {
            options = options.with_thinking(thinking.protocol());
        }
        if let Some(binding) = self.thinking_block_binding() {
            options = options.with_thinking_block_binding(binding);
        }
        if let Some(output_effort) = self.output_effort {
            options = options.with_output_effort(output_effort);
        }
        if let Some(task_budget) = self.task_budget {
            options = options.with_task_budget(task_budget);
        }
        if let Some(speed) = self.speed {
            options = options.with_speed(speed);
        }
        if let Some(context_management) = &self.context_management {
            options = options.with_context_management(context_management.clone());
        }
        if let Some(mcp_servers) = &self.mcp_servers {
            options = options.with_mcp_servers(mcp_servers.clone());
        }
        options
    }

    pub(crate) fn suppress_tools(&mut self) {
        self.mcp_servers = None;
    }

    pub(crate) fn to_engine(&self) -> MessagesCallOptions {
        let mut options = MessagesCallOptions::new();
        if let Some(cache_control) = self.cache_control {
            options = options.with_cache_control(cache_control);
        }
        if let Some(thinking) = self.thinking {
            options = options.with_thinking(thinking.protocol());
        }
        if let Some(binding) = self.thinking_block_binding() {
            options = options.with_extra(BTreeMap::from([(
                "thinking_block_binding".to_string(),
                serde_json::json!(binding),
            )]));
        }
        if let Some(output_effort) = self.output_effort {
            options = options.with_output_effort(output_effort);
        }
        if let Some(task_budget) = self.task_budget {
            options = options.with_task_budget(task_budget);
        }
        if let Some(speed) = self.speed {
            options = options.with_speed(speed);
        }
        if let Some(context_management) = &self.context_management {
            options = options.with_context_management(context_management.clone());
        }
        if let Some(mcp_servers) = &self.mcp_servers {
            options = options.with_mcp_servers(mcp_servers.clone());
        }
        options
    }
}

impl TypedProviderOptions for AnthropicMessagesOptions {
    const NAMESPACE: &'static str = "anthropic";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Some(AnthropicThinking::Enabled { budget_tokens, .. }) = self.thinking
            && budget_tokens < 1_024
        {
            return Err(ProviderOptionError::Rejected {
                path: "thinking.budget_tokens".to_string(),
                reason: "must be at least 1024".to_string(),
            });
        }
        if let (Some(thinking_binding), Some(top_binding)) = (
            self.thinking.and_then(AnthropicThinking::block_binding),
            self.thinking_block_binding,
        ) && thinking_binding != top_binding
        {
            return Err(ProviderOptionError::Rejected {
                path: "thinking_block_binding".to_string(),
                reason: "conflicts with thinking.block_binding".to_string(),
            });
        }
        let mut request =
            LanguageRequest::new(vec![Message::text(MessageRole::User, "option validation")]);
        request.generation.max_output_tokens = Some(u64::MAX);
        if self.disable_parallel_tool_use.is_some() {
            request.tools.push(
                siumai_core::ToolSpec::new(
                    "validation_tool",
                    None,
                    serde_json::json!({"type": "object"}),
                )
                .expect("validation tool"),
            );
        }
        let mut protocol = self.to_protocol(false);
        if self.thinking.is_none() && self.effective_thinking_block_binding().is_some() {
            // Allow partial option layers that supply only a thinking_block_binding override
            // on top of a provider default or Claude 5.6 model policy; protocol encoding still
            // enforces enabled or adaptive thinking once all layers are merged.
            protocol = protocol.with_thinking(ThinkingConfig::adaptive());
        }
        protocol
            .validate(&request)
            .map_err(|error| ProviderOptionError::Rejected {
                path: "messages".to_string(),
                reason: error.to_string(),
            })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn debug_redacts_nested_provider_body_values() {
        let options = AnthropicMessagesOptions::new()
            .try_with_extra(
                "future_feature",
                json!({
                    "headers": {"Authorization": "provider-body-token-canary"},
                    "url": "https://private.example/mcp?token=url-canary"
                }),
            )
            .unwrap();

        let debug = format!("{options:?}");
        assert!(debug.contains("extra_field_count: 1"));
        assert!(!debug.contains("provider-body-token-canary"));
        assert!(!debug.contains("url-canary"));
        assert!(!debug.contains("Authorization"));
    }

    #[test]
    fn provider_options_hoist_block_binding_so_call_override_merges_without_conflict() {
        let base = AnthropicMessagesOptions::new().with_thinking(
            AnthropicThinking::adaptive().with_block_binding(ThinkingBlockBinding::drop_block()),
        );
        let base_json = base.provider_options().unwrap();
        assert!(
            base_json.value()["thinking"]
                .as_object()
                .unwrap()
                .get("block_binding")
                .is_none()
        );
        assert_eq!(
            base_json.value()["thinking_block_binding"],
            json!({"prefix_mismatch_behavior": "drop_block"})
        );

        let override_layer = AnthropicMessagesOptions::new()
            .with_thinking_block_binding(ThinkingBlockBinding::error())
            .provider_options()
            .unwrap();
        let mut merged = base_json.value().clone();
        merged.extend(override_layer.value().clone());
        let decoded: AnthropicMessagesOptions =
            serde_json::from_value(Value::Object(merged)).unwrap();
        decoded.validate().unwrap();
        assert_eq!(
            decoded.thinking_block_binding(),
            Some(ThinkingBlockBinding::error())
        );

        let cleared = base.without_thinking();
        assert_eq!(cleared.thinking_block_binding(), None);
        cleared.validate().unwrap();
    }
}
