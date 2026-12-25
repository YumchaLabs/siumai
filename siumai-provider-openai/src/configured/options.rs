use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use siumai_core::{ModelFamily, ProviderOptionError, TypedProviderOptions};
use siumai_protocol_openai::chat_completions::API_MODE_ID as CHAT_API_MODE_ID;
use siumai_protocol_openai::responses::API_MODE_ID as RESPONSES_API_MODE_ID;
use siumai_protocol_openai::responses::{
    FunctionToolCaller, FunctionToolEncodingOptions, SystemMessageMode,
};

use super::tools::{
    OpenAiApproximateLocation, OpenAiResponsesTool, OpenAiToolCaller, OpenAiToolNamespace,
    OpenAiWebSearchContextSize,
};

const MAX_TOP_LOGPROBS: u8 = 20;
const MAX_METADATA_ENTRIES: usize = 16;
const MAX_METADATA_KEY_CHARS: usize = 64;
const MAX_METADATA_VALUE_CHARS: usize = 512;
const MAX_PROMPT_CACHE_KEY_CHARS: usize = 64;
const MAX_REASONING_MODE_BYTES: usize = 512;
const MAX_RESOURCE_ID_BYTES: usize = 512;
const MAX_SAFETY_IDENTIFIER_CHARS: usize = 128;

/// Reasoning efforts accepted by the Responses and Chat Completions APIs.
/// Individual models support different subsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiReasoningEffort {
    None,
    /// Supported by selected earlier reasoning models, but not by GPT-5.6.
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl OpenAiReasoningEffort {
    pub(crate) const fn as_wire(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// OpenAI reasoning execution mode.
///
/// Known values are exposed as constants while checked custom values keep this
/// provider-owned option open to future protocol additions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct OpenAiReasoningMode(Cow<'static, str>);

impl OpenAiReasoningMode {
    /// The provider's standard reasoning execution mode.
    pub const STANDARD: Self = Self(Cow::Borrowed("standard"));
    /// The provider's higher-work reasoning execution mode.
    pub const PRO: Self = Self(Cow::Borrowed("pro"));

    /// Construct a checked current or future provider mode.
    pub fn new(value: impl Into<String>) -> Result<Self, ProviderOptionError> {
        let value = value.into();
        validate_reasoning_mode(&value)?;
        Ok(Self(Cow::Owned(value)))
    }

    /// Return the provider wire value.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for OpenAiReasoningMode {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Display for OpenAiReasoningMode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl TryFrom<String> for OpenAiReasoningMode {
    type Error = ProviderOptionError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<&str> for OpenAiReasoningMode {
    type Error = ProviderOptionError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl std::str::FromStr for OpenAiReasoningMode {
    type Err = ProviderOptionError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::new(value)
    }
}

impl<'de> Deserialize<'de> for OpenAiReasoningMode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// Reasoning history made available to a Responses request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiReasoningContext {
    /// Use the selected model's current default.
    #[default]
    Auto,
    CurrentTurn,
    AllTurns,
}

/// Optional reasoning summary detail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

/// Responses `reasoning` request object.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiReasoning {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<OpenAiReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<OpenAiReasoningMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<OpenAiReasoningContext>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<OpenAiReasoningSummary>,
}

impl OpenAiReasoning {
    pub fn with_effort(mut self, effort: OpenAiReasoningEffort) -> Self {
        self.effort = Some(effort);
        self
    }

    pub fn with_mode(mut self, mode: OpenAiReasoningMode) -> Self {
        self.mode = Some(mode);
        self
    }

    pub fn with_context(mut self, context: OpenAiReasoningContext) -> Self {
        self.context = Some(context);
        self
    }

    pub fn with_summary(mut self, summary: OpenAiReasoningSummary) -> Self {
        self.summary = Some(summary);
        self
    }
}

/// Prompt-cache breakpoint placement behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiPromptCacheMode {
    Implicit,
    Explicit,
}

/// Minimum prompt-cache lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpenAiPromptCacheTtl {
    #[serde(rename = "30m")]
    ThirtyMinutes,
    /// Available in Responses.
    #[serde(rename = "12h")]
    TwelveHours,
}

/// Maximum prompt-cache retention policy.
///
/// This legacy field remains available for wire fidelity to earlier documented
/// model generations. [`OpenAiPromptCacheOptions::ttl`] is the current control;
/// serializing both fields does not claim that one model accepts them together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiPromptCacheRetention {
    InMemory,
    #[serde(rename = "24h")]
    TwentyFourHours,
}

/// GPT-5.6 prompt-cache controls.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiPromptCacheOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<OpenAiPromptCacheMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl: Option<OpenAiPromptCacheTtl>,
}

impl OpenAiPromptCacheOptions {
    pub const fn explicit() -> Self {
        Self {
            mode: Some(OpenAiPromptCacheMode::Explicit),
            ttl: None,
        }
    }

    pub const fn explicit_30_minutes() -> Self {
        Self {
            mode: Some(OpenAiPromptCacheMode::Explicit),
            ttl: Some(OpenAiPromptCacheTtl::ThirtyMinutes),
        }
    }
}

/// Responses-only controls applied to one `LanguageRequest` function tool.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiFunctionToolOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_callers: Vec<OpenAiToolCaller>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub namespace: Option<OpenAiToolNamespace>,
}

impl OpenAiFunctionToolOptions {
    pub fn programmatic() -> Self {
        Self::default().with_allowed_caller(OpenAiToolCaller::Programmatic)
    }

    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }

    pub fn with_defer_loading(mut self, defer_loading: bool) -> Self {
        self.defer_loading = Some(defer_loading);
        self
    }

    pub fn with_allowed_caller(mut self, caller: OpenAiToolCaller) -> Self {
        if !self.allowed_callers.contains(&caller) {
            self.allowed_callers.push(caller);
        }
        self
    }

    pub fn with_output_schema(mut self, output_schema: Value) -> Self {
        self.output_schema = Some(output_schema);
        self
    }

    pub fn with_namespace(mut self, namespace: OpenAiToolNamespace) -> Self {
        self.namespace = Some(namespace);
        self
    }

    fn validate(&self, tool_name: &str) -> Result<(), ProviderOptionError> {
        validate_tool_name(tool_name)?;
        if self
            .output_schema
            .as_ref()
            .is_some_and(|schema| !schema.is_object() && !schema.is_boolean())
        {
            return Err(rejected(
                format!("function_tool_options.{tool_name}.output_schema"),
                "output schema must be a JSON Schema object or boolean",
            ));
        }
        if self
            .allowed_callers
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len()
            != self.allowed_callers.len()
        {
            return Err(rejected(
                format!("function_tool_options.{tool_name}.allowed_callers"),
                "allowed callers must be unique",
            ));
        }
        if let Some(namespace) = &self.namespace {
            namespace.validate()?;
        }
        Ok(())
    }

    fn into_encoding_options(self) -> FunctionToolEncodingOptions {
        let mut options = FunctionToolEncodingOptions::default();
        if let Some(strict) = self.strict {
            options = options.with_strict(strict);
        }
        if let Some(defer_loading) = self.defer_loading {
            options = options.with_defer_loading(defer_loading);
        }
        for caller in self.allowed_callers {
            options = options.with_allowed_caller(match caller {
                OpenAiToolCaller::Direct => FunctionToolCaller::Direct,
                OpenAiToolCaller::Programmatic => FunctionToolCaller::Programmatic,
            });
        }
        if let Some(output_schema) = self.output_schema {
            options = options.with_output_schema(output_schema);
        }
        if let Some(namespace) = self.namespace {
            options = options.with_namespace(namespace.name, namespace.description);
        }
        options
    }
}

/// Responses context-management entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAiContextManagement {
    Compaction {
        #[serde(skip_serializing_if = "Option::is_none")]
        compact_threshold: Option<u64>,
    },
}

impl OpenAiContextManagement {
    pub fn compaction(compact_threshold: impl Into<Option<u64>>) -> Self {
        Self::Compaction {
            compact_threshold: compact_threshold.into(),
        }
    }
}

/// Additional Responses payloads requested from OpenAI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OpenAiResponseInclude {
    #[serde(rename = "reasoning.encrypted_content")]
    ReasoningEncryptedContent,
    #[serde(rename = "file_search_call.results")]
    FileSearchResults,
    #[serde(rename = "web_search_call.action.sources")]
    WebSearchActionSources,
    #[serde(rename = "web_search_call.results")]
    WebSearchResults,
    #[serde(rename = "code_interpreter_call.outputs")]
    CodeInterpreterOutputs,
    #[serde(rename = "computer_call_output.output.image_url")]
    ComputerOutputImageUrl,
    #[serde(rename = "message.input_image.image_url")]
    InputImageUrl,
    #[serde(rename = "message.output_text.logprobs")]
    OutputTextLogprobs,
}

impl OpenAiResponseInclude {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReasoningEncryptedContent => "reasoning.encrypted_content",
            Self::FileSearchResults => "file_search_call.results",
            Self::WebSearchActionSources => "web_search_call.action.sources",
            Self::WebSearchResults => "web_search_call.results",
            Self::CodeInterpreterOutputs => "code_interpreter_call.outputs",
            Self::ComputerOutputImageUrl => "computer_call_output.output.image_url",
            Self::InputImageUrl => "message.input_image.image_url",
            Self::OutputTextLogprobs => "message.output_text.logprobs",
        }
    }
}

/// OpenAI request service tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiServiceTier {
    Auto,
    Default,
    Flex,
    Scale,
    Fast,
    Priority,
    /// Access-controlled Responses service tier.
    Ultrafast,
}

/// GPT-5 family output verbosity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiTextVerbosity {
    Low,
    Medium,
    High,
}

/// Responses automatic context truncation behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiTruncation {
    Auto,
    Disabled,
}

/// Streaming-only controls for OpenAI Responses HTTP SSE requests.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct OpenAiResponsesStreamOptions {
    /// Whether the server should include stream obfuscation padding in Responses SSE frames.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_obfuscation: Option<bool>,
}

impl OpenAiResponsesStreamOptions {
    pub const fn new() -> Self {
        Self {
            include_obfuscation: None,
        }
    }

    pub const fn with_include_obfuscation(mut self, include_obfuscation: bool) -> Self {
        self.include_obfuscation = Some(include_obfuscation);
        self
    }
}

/// Typed OpenAI Responses options.
///
/// These are provider-owned options layered through [`siumai_core::CallOptions`].
/// Model, input, portable function tools, output schema, streaming, and common
/// generation fields remain owned by the canonical language request and cannot
/// be overridden here. `tools` is the explicit provider-specific lane for OpenAI
/// Responses tools that have no portable `ToolSpec` representation.
///
/// Checked raw options are a separate bounded body escape hatch. After typed
/// options are validated and encoded, raw fields replace conflicting top-level
/// provider fields as a whole. Canonical request and transport-authority names
/// remain protected; nested raw values are not recursively merged.
/// The independently selected `OpenAiPersistentReasoning` option survives a raw
/// `reasoning` object that omits `experimental`. Explicit raw `reasoning: null`
/// or `reasoning.experimental` takes precedence over that option.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct OpenAiResponsesOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    /// Additional response fields in caller order. Image web search automatically
    /// requests web_search_call.results once, including after an include override.
    pub include: Vec<OpenAiResponseInclude>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tool_calls: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<OpenAiPromptCacheOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<OpenAiPromptCacheRetention>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<OpenAiReasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<OpenAiServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<OpenAiResponsesStreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_message_mode: Option<SystemMessageMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_verbosity: Option<OpenAiTextVerbosity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation: Option<OpenAiTruncation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context_management: Vec<OpenAiContextManagement>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<OpenAiResponsesTool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub function_tool_options: BTreeMap<String, OpenAiFunctionToolOptions>,
}

impl fmt::Debug for OpenAiResponsesOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiResponsesOptions")
            .field("include", &self.include)
            .field("tool_count", &self.tools.len())
            .field("service_tier", &self.service_tier)
            .field("stream_options", &self.stream_options)
            .field("system_message_mode", &self.system_message_mode)
            .finish_non_exhaustive()
    }
}

impl OpenAiResponsesOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_conversation(mut self, conversation: impl Into<String>) -> Self {
        self.conversation = Some(conversation.into());
        self
    }

    pub fn with_include(
        mut self,
        include: impl IntoIterator<Item = OpenAiResponseInclude>,
    ) -> Self {
        self.include.extend(include);
        self
    }

    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    pub fn with_max_tool_calls(mut self, max_tool_calls: u32) -> Self {
        self.max_tool_calls = Some(max_tool_calls);
        self
    }

    pub fn with_top_logprobs(mut self, top_logprobs: u8) -> Self {
        self.top_logprobs = Some(top_logprobs);
        self
    }

    pub fn with_metadata(mut self, metadata: BTreeMap<String, String>) -> Self {
        self.metadata = Some(metadata);
        self
    }

    pub fn with_parallel_tool_calls(mut self, parallel_tool_calls: bool) -> Self {
        self.parallel_tool_calls = Some(parallel_tool_calls);
        self
    }

    pub fn with_previous_response_id(mut self, previous_response_id: impl Into<String>) -> Self {
        self.previous_response_id = Some(previous_response_id.into());
        self
    }

    pub fn with_prompt_cache_key(mut self, prompt_cache_key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(prompt_cache_key.into());
        self
    }

    pub fn with_reasoning(mut self, reasoning: OpenAiReasoning) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    pub fn with_prompt_cache(mut self, cache: OpenAiPromptCacheOptions) -> Self {
        self.prompt_cache_options = Some(cache);
        self
    }

    pub fn with_prompt_cache_retention(mut self, retention: OpenAiPromptCacheRetention) -> Self {
        self.prompt_cache_retention = Some(retention);
        self
    }

    pub fn with_safety_identifier(mut self, safety_identifier: impl Into<String>) -> Self {
        self.safety_identifier = Some(safety_identifier.into());
        self
    }

    pub fn with_service_tier(mut self, service_tier: OpenAiServiceTier) -> Self {
        self.service_tier = Some(service_tier);
        self
    }

    pub fn with_store(mut self, store: bool) -> Self {
        self.store = Some(store);
        self
    }

    pub fn with_stream_options(mut self, stream_options: OpenAiResponsesStreamOptions) -> Self {
        self.stream_options = Some(stream_options);
        self
    }

    pub fn with_include_obfuscation(mut self, include_obfuscation: bool) -> Self {
        self.stream_options
            .get_or_insert_with(OpenAiResponsesStreamOptions::new)
            .include_obfuscation = Some(include_obfuscation);
        self
    }

    pub fn with_system_message_mode(mut self, mode: SystemMessageMode) -> Self {
        self.system_message_mode = Some(mode);
        self
    }

    pub fn with_text_verbosity(mut self, verbosity: OpenAiTextVerbosity) -> Self {
        self.text_verbosity = Some(verbosity);
        self
    }

    pub fn with_truncation(mut self, truncation: OpenAiTruncation) -> Self {
        self.truncation = Some(truncation);
        self
    }

    pub fn with_user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }

    pub fn with_context_management(
        mut self,
        entries: impl IntoIterator<Item = OpenAiContextManagement>,
    ) -> Self {
        self.context_management.extend(entries);
        self
    }

    pub fn with_tool(mut self, tool: OpenAiResponsesTool) -> Self {
        self.tools.push(tool);
        self
    }

    pub fn with_function_tool_options(
        mut self,
        name: impl Into<String>,
        options: OpenAiFunctionToolOptions,
    ) -> Self {
        self.function_tool_options.insert(name.into(), options);
        self
    }

    pub(crate) fn validate_values(&self) -> Result<(), ProviderOptionError> {
        if self.conversation.is_some() && self.previous_response_id.is_some() {
            return Err(rejected(
                "conversation",
                "conversation and previous_response_id are mutually exclusive",
            ));
        }
        validate_optional_resource_id("conversation", self.conversation.as_deref())?;
        validate_optional_resource_id(
            "previous_response_id",
            self.previous_response_id.as_deref(),
        )?;
        validate_prompt_cache_key(self.prompt_cache_key.as_deref())?;
        validate_safety_identifier(self.safety_identifier.as_deref())?;
        validate_metadata(self.metadata.as_ref())?;
        if self
            .top_logprobs
            .is_some_and(|value| value > MAX_TOP_LOGPROBS)
        {
            return Err(rejected("top_logprobs", "top_logprobs must not exceed 20"));
        }
        for tool in &self.tools {
            tool.validate()?;
        }
        for (name, options) in &self.function_tool_options {
            options.validate(name)?;
        }
        Ok(())
    }

    pub(crate) fn into_request_options(
        mut self,
    ) -> Result<OpenAiResponsesRequestOptions, ProviderOptionError> {
        if self.top_logprobs.is_some()
            && !self
                .include
                .contains(&OpenAiResponseInclude::OutputTextLogprobs)
        {
            self.include.push(OpenAiResponseInclude::OutputTextLogprobs);
        }
        let system_message_mode = self.system_message_mode.take();
        let native_tools = std::mem::take(&mut self.tools)
            .into_iter()
            .map(OpenAiResponsesTool::into_value)
            .collect::<Result<Vec<_>, _>>()?;
        let function_tools = std::mem::take(&mut self.function_tool_options)
            .into_iter()
            .map(|(name, options)| (name, options.into_encoding_options()))
            .collect();
        let value = object_from(self)?;
        debug_assert!(!value.contains_key("tools"));
        debug_assert!(!value.contains_key("function_tool_options"));
        debug_assert!(!value.contains_key("system_message_mode"));
        Ok(OpenAiResponsesRequestOptions {
            wire: value.into_iter().collect(),
            native_tools,
            function_tools,
            system_message_mode,
        })
    }
}

/// Apply automatic includes after raw overrides, using only tools that survived suppression.
pub(super) fn include_web_search_results(wire: &mut BTreeMap<String, Value>, tools: &[Value]) {
    if !tools.iter().any(|tool| {
        matches!(
            tool["type"].as_str(),
            Some(
                "web_search"
                    | "web_search_2025_08_26"
                    | "web_search_preview"
                    | "web_search_preview_2025_03_11"
            )
        ) && tool["search_content_types"]
            .as_array()
            .is_some_and(|types| types.iter().any(|kind| kind == "image"))
    }) {
        return;
    }
    let include = wire.entry("include".into()).or_default();
    if include.is_null() {
        *include = Value::Array(Vec::new());
    }
    let Some(includes) = include.as_array_mut() else {
        // Preserve malformed values for the existing wire validator.
        return;
    };
    let results = OpenAiResponseInclude::WebSearchResults.as_str();
    let mut seen = BTreeSet::new();
    includes.retain(|value| value.as_str().is_none_or(|s| seen.insert(s.to_owned())));
    if !seen.contains(results) {
        includes.push(Value::from(results));
    }
}

pub(crate) struct OpenAiResponsesRequestOptions {
    pub(crate) wire: BTreeMap<String, Value>,
    pub(crate) native_tools: Vec<Value>,
    pub(crate) function_tools: BTreeMap<String, FunctionToolEncodingOptions>,
    pub(crate) system_message_mode: Option<SystemMessageMode>,
}

impl TypedProviderOptions for OpenAiResponsesOptions {
    const NAMESPACE: &'static str = "openai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(RESPONSES_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        self.validate_values()
    }
}

/// Chat Completions hosted web-search controls.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiChatWebSearchOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_context_size: Option<OpenAiWebSearchContextSize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<OpenAiApproximateLocation>,
}

/// Typed OpenAI Chat Completions options.
///
/// Checked raw options are applied after typed encoding with whole-field,
/// raw-last replacement. They cannot override canonical request or transport
/// authority, but may carry bounded future provider fields and enum strings.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct OpenAiChatCompletionsOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<BTreeMap<String, i16>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<OpenAiReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<OpenAiServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_verbosity: Option<OpenAiTextVerbosity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<OpenAiPromptCacheOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<OpenAiPromptCacheRetention>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub web_search_options: Option<OpenAiChatWebSearchOptions>,
}

impl fmt::Debug for OpenAiChatCompletionsOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiChatCompletionsOptions")
            .field("service_tier", &self.service_tier)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("web_search_enabled", &self.web_search_options.is_some())
            .finish_non_exhaustive()
    }
}

impl OpenAiChatCompletionsOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_logit_bias(mut self, logit_bias: BTreeMap<String, i16>) -> Self {
        self.logit_bias = Some(logit_bias);
        self
    }

    pub fn with_logprobs(mut self, logprobs: bool) -> Self {
        self.logprobs = Some(logprobs);
        self
    }

    pub fn with_top_logprobs(mut self, top_logprobs: u8) -> Self {
        self.top_logprobs = Some(top_logprobs);
        self
    }

    pub fn with_parallel_tool_calls(mut self, parallel_tool_calls: bool) -> Self {
        self.parallel_tool_calls = Some(parallel_tool_calls);
        self
    }

    pub fn with_user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }

    pub fn with_reasoning_effort(mut self, reasoning_effort: OpenAiReasoningEffort) -> Self {
        self.reasoning_effort = Some(reasoning_effort);
        self
    }

    pub fn with_store(mut self, store: bool) -> Self {
        self.store = Some(store);
        self
    }

    pub fn with_metadata(mut self, metadata: BTreeMap<String, String>) -> Self {
        self.metadata = Some(metadata);
        self
    }

    pub fn with_service_tier(mut self, service_tier: OpenAiServiceTier) -> Self {
        self.service_tier = Some(service_tier);
        self
    }

    pub fn with_text_verbosity(mut self, verbosity: OpenAiTextVerbosity) -> Self {
        self.text_verbosity = Some(verbosity);
        self
    }

    pub fn with_prompt_cache_key(mut self, prompt_cache_key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(prompt_cache_key.into());
        self
    }

    pub fn with_prompt_cache(mut self, cache: OpenAiPromptCacheOptions) -> Self {
        self.prompt_cache_options = Some(cache);
        self
    }

    pub fn with_prompt_cache_retention(mut self, retention: OpenAiPromptCacheRetention) -> Self {
        self.prompt_cache_retention = Some(retention);
        self
    }

    pub fn with_safety_identifier(mut self, safety_identifier: impl Into<String>) -> Self {
        self.safety_identifier = Some(safety_identifier.into());
        self
    }

    pub fn with_web_search(mut self, options: OpenAiChatWebSearchOptions) -> Self {
        self.web_search_options = Some(options);
        self
    }

    pub(crate) fn validate_values(&self) -> Result<(), ProviderOptionError> {
        if self
            .prompt_cache_options
            .as_ref()
            .and_then(|cache| cache.ttl)
            == Some(OpenAiPromptCacheTtl::TwelveHours)
        {
            return Err(rejected(
                "prompt_cache_options.ttl",
                "12h requires the Responses API",
            ));
        }
        if self.service_tier == Some(OpenAiServiceTier::Ultrafast) {
            return Err(rejected(
                "service_tier",
                "ultrafast requires the Responses API",
            ));
        }
        if let Some(location) = self
            .web_search_options
            .as_ref()
            .and_then(|search| search.user_location.as_ref())
        {
            location.validate_at("web_search_options.user_location")?;
        }
        validate_prompt_cache_key(self.prompt_cache_key.as_deref())?;
        validate_safety_identifier(self.safety_identifier.as_deref())?;
        validate_metadata(self.metadata.as_ref())?;
        if self
            .top_logprobs
            .is_some_and(|value| value > MAX_TOP_LOGPROBS)
        {
            return Err(rejected("top_logprobs", "top_logprobs must not exceed 20"));
        }
        if self.top_logprobs.is_some() && self.logprobs != Some(true) {
            return Err(rejected(
                "top_logprobs",
                "top_logprobs requires logprobs=true",
            ));
        }
        if self
            .logit_bias
            .as_ref()
            .is_some_and(|biases| biases.values().any(|value| !(-100..=100).contains(value)))
        {
            return Err(rejected(
                "logit_bias",
                "logit bias values must be between -100 and 100",
            ));
        }
        Ok(())
    }

    pub(crate) fn into_request_options(
        self,
    ) -> Result<OpenAiChatCompletionsRequestOptions, ProviderOptionError> {
        let mut value = object_from(self)?;
        if let Some(verbosity) = value.remove("text_verbosity") {
            value.insert("verbosity".to_string(), verbosity);
        }
        if let Some(Value::Object(location)) = value
            .get_mut("web_search_options")
            .and_then(|search| search.get_mut("user_location"))
        {
            location.remove("type");
            let approximate = std::mem::take(location);
            location.insert("type".to_string(), Value::from("approximate"));
            location.insert("approximate".to_string(), Value::Object(approximate));
        }
        Ok(OpenAiChatCompletionsRequestOptions {
            wire: value.into_iter().collect(),
        })
    }
}

pub(crate) struct OpenAiChatCompletionsRequestOptions {
    pub(crate) wire: BTreeMap<String, Value>,
}

impl TypedProviderOptions for OpenAiChatCompletionsOptions {
    const NAMESPACE: &'static str = "openai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(CHAT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        self.validate_values()
    }
}

fn validate_metadata(
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<(), ProviderOptionError> {
    let Some(metadata) = metadata else {
        return Ok(());
    };
    if metadata.len() > MAX_METADATA_ENTRIES {
        return Err(rejected("metadata", "metadata must not exceed 16 entries"));
    }
    for (key, value) in metadata {
        if key.is_empty() || key.chars().count() > MAX_METADATA_KEY_CHARS {
            return Err(rejected(
                "metadata",
                "metadata keys must contain 1..=64 characters",
            ));
        }
        if value.chars().count() > MAX_METADATA_VALUE_CHARS {
            return Err(rejected(
                "metadata",
                "metadata values must not exceed 512 characters",
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_safety_identifier(value: Option<&str>) -> Result<(), ProviderOptionError> {
    if value.is_some_and(|value| {
        value.trim().is_empty()
            || value != value.trim()
            || value.chars().count() > MAX_SAFETY_IDENTIFIER_CHARS
            || value.chars().any(char::is_control)
    }) {
        return Err(rejected(
            "safety_identifier",
            "safety_identifier must be non-empty, trimmed, free of control characters, and at most 128 characters",
        ));
    }
    Ok(())
}

fn validate_prompt_cache_key(value: Option<&str>) -> Result<(), ProviderOptionError> {
    if value.is_some_and(|value| {
        value.chars().count() > MAX_PROMPT_CACHE_KEY_CHARS || value.chars().any(char::is_control)
    }) {
        return Err(rejected(
            "prompt_cache_key",
            "prompt_cache_key must not contain control characters or exceed 64 characters",
        ));
    }
    Ok(())
}

fn validate_reasoning_mode(value: &str) -> Result<(), ProviderOptionError> {
    if value.is_empty()
        || value.len() > MAX_REASONING_MODE_BYTES
        || value.chars().any(char::is_control)
    {
        return Err(rejected(
            "reasoning.mode",
            "reasoning mode must be non-empty, at most 512 bytes, and contain no control characters",
        ));
    }
    Ok(())
}

fn validate_optional_resource_id(
    path: &'static str,
    value: Option<&str>,
) -> Result<(), ProviderOptionError> {
    if value.is_some_and(|value| {
        value.is_empty()
            || value.len() > MAX_RESOURCE_ID_BYTES
            || value.chars().any(char::is_control)
    }) {
        return Err(rejected(
            path,
            "resource identifier must be non-empty, bounded, and contain no control characters",
        ));
    }
    Ok(())
}

fn object_from<T: Serialize>(value: T) -> Result<Map<String, Value>, ProviderOptionError> {
    match serde_json::to_value(value)
        .map_err(|error| ProviderOptionError::Serialization(error.to_string()))?
    {
        Value::Object(value) => Ok(value),
        _ => Err(ProviderOptionError::ExpectedObject {
            namespace: "openai".to_string(),
        }),
    }
}

fn validate_tool_name(name: &str) -> Result<(), ProviderOptionError> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(rejected(
            "function_tool_options",
            "function tool names must be 1..=128 ASCII letters, digits, '-' or '_'",
        ));
    }
    Ok(())
}

fn rejected(path: impl Into<String>, reason: impl Into<String>) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.into(),
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_modes_round_trip_known_and_future_values() {
        for mode in [
            OpenAiReasoningMode::STANDARD,
            OpenAiReasoningMode::PRO,
            OpenAiReasoningMode::new("deliberate_v2").unwrap(),
        ] {
            let options = OpenAiResponsesOptions::default().with_reasoning(
                OpenAiReasoning::default()
                    .with_mode(mode.clone())
                    .with_effort(OpenAiReasoningEffort::Low),
            );
            let value = serde_json::to_value(&options).unwrap();
            assert_eq!(value["reasoning"]["effort"], "low");
            assert_eq!(value["reasoning"]["mode"], mode.as_str());

            let decoded: OpenAiResponsesOptions = serde_json::from_value(value).unwrap();
            assert_eq!(decoded.reasoning.unwrap().mode, Some(mode));
        }
    }

    #[test]
    fn reasoning_mode_rejects_invalid_values_without_disclosing_them() {
        for invalid in [
            String::new(),
            "private\nmode".to_string(),
            "x".repeat(MAX_REASONING_MODE_BYTES + 1),
        ] {
            let error = OpenAiReasoningMode::new(invalid.clone()).unwrap_err();
            let message = error.to_string();
            assert!(message.contains("reasoning.mode"));
            if !invalid.is_empty() {
                assert!(!message.contains(&invalid));
            }

            let encoded = serde_json::to_string(&invalid).unwrap();
            let error = serde_json::from_str::<OpenAiReasoningMode>(&encoded).unwrap_err();
            if !invalid.is_empty() {
                assert!(!error.to_string().contains(&invalid));
            }
        }
    }

    #[test]
    fn prompt_cache_uses_current_wire_shape() {
        let options = OpenAiResponsesOptions {
            prompt_cache_retention: Some(OpenAiPromptCacheRetention::TwentyFourHours),
            ..OpenAiResponsesOptions::default()
        };
        let value = serde_json::to_value(options).unwrap();
        assert_eq!(value["prompt_cache_retention"], "24h");

        let options =
            OpenAiResponsesOptions::default().with_prompt_cache(OpenAiPromptCacheOptions {
                mode: Some(OpenAiPromptCacheMode::Explicit),
                ttl: Some(OpenAiPromptCacheTtl::ThirtyMinutes),
            });
        let value = serde_json::to_value(options).unwrap();

        assert_eq!(
            value["prompt_cache_options"],
            serde_json::json!({"mode": "explicit", "ttl": "30m"})
        );
        assert!(value.get("prompt_cache_retention").is_none());
    }

    #[test]
    fn conversation_and_previous_response_are_exclusive() {
        let options = OpenAiResponsesOptions {
            conversation: Some("conv_1".to_string()),
            previous_response_id: Some("resp_1".to_string()),
            ..OpenAiResponsesOptions::default()
        };

        assert!(options.validate_values().is_err());

        let opaque = OpenAiResponsesOptions {
            conversation: Some("conv/part?view#fragment%2F资源".to_string()),
            ..OpenAiResponsesOptions::default()
        };
        assert!(opaque.validate_values().is_ok());
    }

    #[test]
    fn cache_lifetime_metadata_and_safety_values_fail_closed() {
        let current_cache_control = OpenAiResponsesOptions {
            prompt_cache_options: Some(OpenAiPromptCacheOptions::explicit_30_minutes()),
            ..OpenAiResponsesOptions::default()
        };
        assert!(current_cache_control.validate_values().is_ok());
        let value = serde_json::to_value(current_cache_control).unwrap();
        assert_eq!(value["prompt_cache_options"]["ttl"], "30m");
        assert!(value.get("prompt_cache_retention").is_none());

        let legacy_cache_control = OpenAiResponsesOptions {
            prompt_cache_retention: Some(OpenAiPromptCacheRetention::TwentyFourHours),
            ..OpenAiResponsesOptions::default()
        };
        assert!(legacy_cache_control.validate_values().is_ok());
        let value = serde_json::to_value(legacy_cache_control).unwrap();
        assert_eq!(value["prompt_cache_retention"], "24h");
        assert!(value.get("prompt_cache_options").is_none());

        let excessive_metadata = OpenAiChatCompletionsOptions {
            metadata: Some(
                (0..17)
                    .map(|index| (format!("key-{index}"), "value".to_string()))
                    .collect(),
            ),
            ..OpenAiChatCompletionsOptions::default()
        };
        assert!(excessive_metadata.validate_values().is_err());

        let invalid_safety = OpenAiResponsesOptions {
            safety_identifier: Some("user\nidentifier".to_string()),
            ..OpenAiResponsesOptions::default()
        };
        assert!(invalid_safety.validate_values().is_err());

        let mut safety = OpenAiResponsesOptions {
            safety_identifier: Some("x".repeat(128)),
            ..OpenAiResponsesOptions::default()
        };
        assert!(safety.validate_values().is_ok());
        safety.safety_identifier = Some("x".repeat(129));
        assert!(safety.validate_values().is_err());

        let oversized_cache_key = OpenAiChatCompletionsOptions {
            prompt_cache_key: Some("x".repeat(65)),
            ..OpenAiChatCompletionsOptions::default()
        };
        assert!(oversized_cache_key.validate_values().is_err());

        let control_cache_key = OpenAiResponsesOptions {
            prompt_cache_key: Some("cache\nkey".to_string()),
            ..OpenAiResponsesOptions::default()
        };
        assert!(control_cache_key.validate_values().is_err());
    }

    #[test]
    fn current_response_include_service_tier_and_zero_values_are_typed() {
        assert_eq!(
            serde_json::to_value(OpenAiServiceTier::Fast).unwrap(),
            serde_json::json!("fast")
        );
        assert_eq!(
            serde_json::to_value(OpenAiServiceTier::Scale).unwrap(),
            serde_json::json!("scale")
        );
        assert_eq!(
            serde_json::to_value(OpenAiResponseInclude::WebSearchResults).unwrap(),
            serde_json::json!("web_search_call.results")
        );

        let zero_values = OpenAiResponsesOptions {
            instructions: Some(String::new()),
            max_tool_calls: Some(0),
            prompt_cache_key: Some(String::new()),
            user: Some(String::new()),
            context_management: vec![OpenAiContextManagement::compaction(0)],
            ..OpenAiResponsesOptions::default()
        };
        assert!(zero_values.validate_values().is_ok());
        let value = serde_json::to_value(zero_values).unwrap();
        assert_eq!(value["instructions"], "");
        assert_eq!(value["max_tool_calls"], 0);
        assert_eq!(value["prompt_cache_key"], "");
        assert_eq!(value["user"], "");
        assert_eq!(value["context_management"][0]["compact_threshold"], 0);

        let chat = OpenAiChatCompletionsOptions {
            prompt_cache_key: Some("  ".to_string()),
            user: Some(String::new()),
            ..OpenAiChatCompletionsOptions::default()
        };
        assert!(chat.validate_values().is_ok());
    }
}
