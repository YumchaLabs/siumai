use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{self, Write};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    Citation, ContentPart, Error, ErrorKind, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageRequest, LanguageResponse, LanguageTermination, MediaData, MediaPart, Message,
    MessageRole, ModelId, OpaqueProviderItem, ProviderItemRelation, ProviderProvenance,
    ProviderScope, ToolCall, ToolChoice, ToolOutcome, ToolResult, ToolResultPart, ToolSpec, Usage,
    Warning, WarningKind,
};

use crate::partial_output;

use super::controls::{
    GenerateContentCacheControl, GenerateContentHostedTool, GenerateContentMediaProcessing,
    GenerateContentMediaResolution, GenerateContentSafetySetting,
    valid_developer_cached_content_name, valid_vertex_cached_content_name, validate_hosted_tools,
    validate_safety_settings,
};

/// Stable v1 target template for Google's Legacy Generate Content product mode.
pub const LEGACY_STABLE_V1_GENERATE_CONTENT_TARGET: &str = "v1/models/{model}:generateContent";
/// Stable v1 SSE target template for Google's Legacy Generate Content product mode.
pub const LEGACY_STABLE_V1_STREAM_GENERATE_CONTENT_TARGET: &str =
    "v1/models/{model}:streamGenerateContent?alt=sse";

/// Provider-native replay kind used for one Generate Content response part.
pub const GENERATE_CONTENT_PART_KIND: &str = "google.generate_content.part";

pub(super) const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;
pub(super) const MAX_RESPONSE_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_MEDIA_BYTES: usize = 32 * 1024 * 1024;
const MAX_MEDIA_ENCODED_BYTES: usize = (MAX_MEDIA_BYTES / 3 + 1) * 4;
pub(super) const MAX_CONTENTS: usize = 512;
pub(super) const MAX_PARTS_PER_CONTENT: usize = 256;
const MAX_CANDIDATES: usize = 1;
pub(super) const MAX_RESPONSE_ID_BYTES: usize = 4 * 1024;
pub(super) const MAX_METADATA_TEXT_BYTES: usize = 4 * 1024;
pub(super) const MAX_PROVIDER_METADATA_BYTES: usize = 1024 * 1024;
pub(super) const MAX_MODALITY_ENTRIES: usize = 32;
const MAX_MODALITY_BYTES: usize = 64;
pub(super) const MAX_STOP_SEQUENCES: usize = 5;
const MAX_GROUNDING_URI_BYTES: usize = 16 * 1024;

/// Service tier accepted by stable v1 Generate Content requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GenerateContentServiceTier {
    Unspecified,
    Standard,
    Flex,
    Priority,
}

impl GenerateContentServiceTier {
    const fn as_wire(self) -> &'static str {
        match self {
            Self::Unspecified => "unspecified",
            Self::Standard => "standard",
            Self::Flex => "flex",
            Self::Priority => "priority",
        }
    }
}

/// Thinking level accepted by stable v1 Generate Content generation config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GenerateContentThinkingLevel {
    #[serde(alias = "MINIMAL")]
    Minimal,
    #[serde(alias = "LOW")]
    Low,
    #[serde(alias = "MEDIUM")]
    Medium,
    #[serde(alias = "HIGH")]
    High,
    #[serde(alias = "XHIGH")]
    XHigh,
}

impl GenerateContentThinkingLevel {
    const fn as_wire(self) -> &'static str {
        match self {
            Self::Minimal => "MINIMAL",
            Self::Low => "LOW",
            Self::Medium => "MEDIUM",
            Self::High => "HIGH",
            Self::XHigh => "XHIGH",
        }
    }
}

/// Checked provider-owned thinking controls for Generate Content.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenerateContentThinkingConfig {
    include_thoughts: Option<bool>,
    budget: Option<i32>,
    level: Option<GenerateContentThinkingLevel>,
}

impl GenerateContentThinkingConfig {
    pub const fn new() -> Self {
        Self {
            include_thoughts: None,
            budget: None,
            level: None,
        }
    }

    pub const fn with_include_thoughts(mut self, include: bool) -> Self {
        self.include_thoughts = Some(include);
        self
    }

    pub const fn with_budget(mut self, budget: i32) -> Self {
        self.budget = Some(budget);
        self
    }

    pub const fn with_level(mut self, level: GenerateContentThinkingLevel) -> Self {
        self.level = Some(level);
        self
    }

    pub const fn include_thoughts(&self) -> Option<bool> {
        self.include_thoughts
    }

    pub const fn budget(&self) -> Option<i32> {
        self.budget
    }

    pub const fn level(&self) -> Option<GenerateContentThinkingLevel> {
        self.level
    }

    /// Check the budget range and exclusivity of Generate Content thinking controls.
    pub fn validate(&self) -> Result<(), Error> {
        if self.budget.is_some_and(|budget| budget < -1) {
            return Err(Error::configuration(
                "Gemini thinking budget must be at least -1",
            ));
        }
        if self.budget.is_some() && self.level.is_some() {
            return Err(Error::configuration(
                "Gemini thinking budget and thinking level are mutually exclusive",
            ));
        }
        Ok(())
    }
}

/// Checked protocol-level settings for one portable Generate Content request.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct GenerateContentLanguageConfig {
    service_tier: Option<GenerateContentServiceTier>,
    store: Option<bool>,
    top_k: Option<u32>,
    thinking: Option<GenerateContentThinkingConfig>,
    hosted_tools: Vec<GenerateContentHostedTool>,
    safety_settings: Vec<GenerateContentSafetySetting>,
    media_resolution: Option<GenerateContentMediaResolution>,
    cached_content: Option<String>,
    cache_control: Option<GenerateContentCacheControl>,
    tools_disabled: bool,
}

impl std::fmt::Debug for GenerateContentLanguageConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GenerateContentLanguageConfig")
            .field("service_tier", &self.service_tier)
            .field("store", &self.store)
            .field("top_k", &self.top_k)
            .field("thinking", &self.thinking)
            .field("hosted_tools", &self.hosted_tools)
            .field("safety_settings", &self.safety_settings)
            .field("media_resolution", &self.media_resolution)
            .field("cached_content_present", &self.cached_content.is_some())
            .field("cache_control", &self.cache_control)
            .field("tools_disabled", &self.tools_disabled)
            .finish()
    }
}

impl GenerateContentLanguageConfig {
    pub const fn new() -> Self {
        Self {
            service_tier: None,
            store: None,
            top_k: None,
            thinking: None,
            hosted_tools: Vec::new(),
            safety_settings: Vec::new(),
            media_resolution: None,
            cached_content: None,
            cache_control: None,
            tools_disabled: false,
        }
    }

    pub const fn with_service_tier(mut self, tier: GenerateContentServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    pub const fn with_store(mut self, store: bool) -> Self {
        self.store = Some(store);
        self
    }

    pub const fn with_top_k(mut self, top_k: u32) -> Self {
        self.top_k = Some(top_k);
        self
    }

    pub const fn with_thinking(mut self, thinking: GenerateContentThinkingConfig) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub fn with_hosted_tools(mut self, tools: Vec<GenerateContentHostedTool>) -> Self {
        self.hosted_tools = tools;
        self
    }

    pub fn with_safety_settings(mut self, settings: Vec<GenerateContentSafetySetting>) -> Self {
        self.safety_settings = settings;
        self
    }

    pub const fn with_media_resolution(
        mut self,
        resolution: GenerateContentMediaResolution,
    ) -> Self {
        self.media_resolution = Some(resolution);
        self
    }

    pub fn with_cached_content(mut self, name: impl Into<String>) -> Self {
        self.cached_content = Some(name.into());
        self
    }

    pub const fn with_cache_control(mut self, control: GenerateContentCacheControl) -> Self {
        self.cache_control = Some(control);
        self
    }

    /// Omit tool declarations, tool choice, and the cache reference. A cache may
    /// contain additional tools, so it cannot participate in a tool-free call.
    pub const fn with_tools_disabled(mut self, disabled: bool) -> Self {
        self.tools_disabled = disabled;
        self
    }

    pub const fn cache_control(&self) -> Option<GenerateContentCacheControl> {
        self.cache_control
    }

    pub fn hosted_tools(&self) -> &[GenerateContentHostedTool] {
        if self.tools_disabled {
            &[]
        } else {
            &self.hosted_tools
        }
    }

    pub const fn service_tier(&self) -> Option<GenerateContentServiceTier> {
        self.service_tier
    }

    pub const fn store(&self) -> Option<bool> {
        self.store
    }

    pub const fn top_k(&self) -> Option<u32> {
        self.top_k
    }

    pub const fn thinking(&self) -> Option<&GenerateContentThinkingConfig> {
        self.thinking.as_ref()
    }
}

/// Lossless direct Generate Content response plus its portable projection.
pub struct DecodedGenerateContent {
    native: Value,
    portable: Result<LanguageResponse, Error>,
}

impl std::fmt::Debug for DecodedGenerateContent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DecodedGenerateContent")
            .field("native", &"<redacted>")
            .field("portable_is_ok", &self.portable.is_ok())
            .finish_non_exhaustive()
    }
}

impl DecodedGenerateContent {
    pub fn native(&self) -> &Value {
        &self.native
    }

    pub fn portable(&self) -> Result<&LanguageResponse, &Error> {
        self.portable.as_ref()
    }

    pub fn into_parts(self) -> (Value, Result<LanguageResponse, Error>) {
        (self.native, self.portable)
    }

    pub fn map_canonical(mut self, map: impl FnOnce(LanguageResponse) -> LanguageResponse) -> Self {
        self.portable = self.portable.map(map);
        self
    }

    pub fn into_result(self) -> Result<LanguageResponse, Error> {
        self.portable
    }
}

/// Encode one Generate Content language request.
///
/// Gemini Developer API callers must use v1beta when sending `cachedContent`.
pub fn encode_language_request(
    request: &LanguageRequest,
    model: &ModelId,
    scope: &ProviderScope,
    config: &GenerateContentLanguageConfig,
) -> Result<Value, Error> {
    let mut without_tools;
    let request =
        if config.tools_disabled && (!request.tools.is_empty() || request.tool_choice.is_some()) {
            without_tools = request.clone();
            without_tools.tools.clear();
            without_tools.tool_choice = None;
            &without_tools
        } else {
            request
        };
    let mut body = encode_context(
        request,
        model,
        scope,
        config.hosted_tools(),
        &mut InlineMedia::Base64,
    )?;

    if !body.contains_key("contents") {
        return Err(Error::invalid_input(
            "Gemini Generate Content requires at least one non-system content turn",
        ));
    }
    if let Some(name) = config
        .cached_content
        .as_ref()
        .filter(|_| !config.tools_disabled)
    {
        if !valid_developer_cached_content_name(name) && !valid_vertex_cached_content_name(name) {
            return Err(Error::invalid_input(
                "Gemini cached content name is invalid",
            ));
        }
        if body.contains_key("systemInstruction")
            || body.contains_key("tools")
            || request.tool_choice.is_some()
        {
            return Err(Error::invalid_input(
                "Gemini cached content cannot be combined with request-level system instructions, tools, or tool choice",
            ));
        }
        body.insert("cachedContent".to_string(), Value::from(name.as_str()));
    }
    if let Some(cache_control) = config.cache_control {
        body.insert("cacheControl".to_string(), json!(cache_control));
    }
    validate_safety_settings(&config.safety_settings)?;
    if !config.safety_settings.is_empty() {
        body.insert("safetySettings".to_string(), json!(config.safety_settings));
    }

    let generation_config = encode_generation_config(request, config)?;
    if !generation_config.is_empty() {
        body.insert(
            "generationConfig".to_string(),
            Value::Object(generation_config),
        );
    }
    if let Some(tier) = config.service_tier {
        body.insert(
            "serviceTier".to_string(),
            Value::String(tier.as_wire().to_string()),
        );
    }
    if let Some(store) = config.store {
        body.insert("store".to_string(), Value::Bool(store));
    }

    let body = Value::Object(body);
    ensure_encoded_value_limit(
        &body,
        MAX_REQUEST_BODY_BYTES,
        "Gemini Generate Content request exceeded the protocol body limit",
    )?;
    Ok(body)
}

/// Encode the content and tool fields shared by Generate Content and CachedContent.
///
/// The resource caller supplies its model name, expiration and display name.
pub fn encode_cached_content_context(
    model: &ModelId,
    scope: &ProviderScope,
    messages: Vec<Message>,
    tools: Vec<ToolSpec>,
    hosted_tools: &[GenerateContentHostedTool],
) -> Result<Map<String, Value>, Error> {
    encode_cached_context(model, scope, messages, tools, hosted_tools, None)
}

/// Encode a cached content context within a compact JSON byte budget.
///
/// Reserve space for resource fields such as `model` before choosing the budget.
/// Inline base64 data are allocated only after the context fits.
pub fn encode_cached_content_context_with_limit(
    model: &ModelId,
    scope: &ProviderScope,
    messages: Vec<Message>,
    tools: Vec<ToolSpec>,
    hosted_tools: &[GenerateContentHostedTool],
    max_bytes: usize,
) -> Result<Map<String, Value>, Error> {
    encode_cached_context(model, scope, messages, tools, hosted_tools, Some(max_bytes))
}

fn encode_cached_context(
    model: &ModelId,
    scope: &ProviderScope,
    messages: Vec<Message>,
    tools: Vec<ToolSpec>,
    hosted_tools: &[GenerateContentHostedTool],
    max_bytes: Option<usize>,
) -> Result<Map<String, Value>, Error> {
    let request = LanguageRequest::new(messages).with_tools(tools);
    let mut media = if max_bytes.is_some() {
        InlineMedia::Measure(0)
    } else {
        InlineMedia::Base64
    };
    let body = encode_context(&request, model, scope, hosted_tools, &mut media)?;
    if body.is_empty() {
        return Err(Error::invalid_input(
            "Gemini cached content requires content, instructions, or tools",
        ));
    }
    if let (Some(max_bytes), InlineMedia::Measure(base64_bytes)) = (max_bytes, media) {
        let json_bytes = encoded_json_size(&body).map_err(|source| {
            Error::invalid_input("Gemini cached content context could not be measured")
                .with_source(source)
        })?;
        if json_bytes.saturating_add(base64_bytes) > max_bytes {
            return Err(Error::invalid_input(
                "Gemini cached content request exceeded the configured body limit",
            ));
        }
        if base64_bytes != 0 {
            drop(body);
            return encode_context(
                &request,
                model,
                scope,
                hosted_tools,
                &mut InlineMedia::Base64,
            );
        }
    }
    Ok(body)
}

fn encode_context(
    request: &LanguageRequest,
    model: &ModelId,
    scope: &ProviderScope,
    hosted_tools: &[GenerateContentHostedTool],
    media: &mut InlineMedia,
) -> Result<Map<String, Value>, Error> {
    request.validate().map_err(|source| {
        Error::invalid_input("Gemini language context is invalid").with_source(source)
    })?;
    let (system_instruction, contents) = encode_messages(&request.messages, scope, model, media)?;
    if contents.len() > MAX_CONTENTS
        || system_instruction
            .as_ref()
            .is_some_and(|parts| parts.len() > MAX_PARTS_PER_CONTENT)
    {
        return Err(Error::new(
            ErrorKind::LimitExceeded,
            "Gemini language context exceeded the content limit",
        ));
    }
    let mut body = Map::new();
    if !contents.is_empty() {
        body.insert("contents".to_string(), Value::Array(contents));
    }
    if let Some(parts) = system_instruction {
        body.insert("systemInstruction".to_string(), json!({"parts": parts}));
    }
    let tools = encode_tools(&request.tools, hosted_tools)?;
    if !tools.is_empty() {
        body.insert("tools".to_string(), Value::Array(tools));
    }
    let mixed_tools = !hosted_tools.is_empty() && !request.tools.is_empty();
    if let Some(tool_config) = encode_tool_config(request, mixed_tools)? {
        body.insert("toolConfig".to_string(), tool_config);
    }
    Ok(body)
}

/// Decode one complete stable v1 Generate Content language response.
///
/// Web and Maps grounding sources with citable URIs become portable citations.
/// Original grounding attribution remains available in the response's provider metadata.
pub fn decode_language_response(
    body: &[u8],
    scope: &ProviderScope,
    requested_model: &ModelId,
) -> Result<DecodedGenerateContent, Error> {
    if body.len() > MAX_RESPONSE_BODY_BYTES {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini Generate Content response exceeded the protocol body limit",
        ));
    }
    let native = serde_json::from_slice::<Value>(body).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "provider returned malformed Gemini Generate Content JSON",
        )
        .with_source(source)
    })?;
    let portable = project_response_value(&native, scope, requested_model, None)?;
    Ok(DecodedGenerateContent { native, portable })
}

fn encode_generation_config(
    request: &LanguageRequest,
    config: &GenerateContentLanguageConfig,
) -> Result<Map<String, Value>, Error> {
    let generation = &request.generation;
    let mut wire = Map::new();
    if let Some(maximum) = generation.max_output_tokens {
        if maximum > i32::MAX as u64 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Gemini max output tokens exceed the stable v1 integer range",
            ));
        }
        wire.insert("maxOutputTokens".to_string(), Value::from(maximum));
    }
    if let Some(temperature) = generation.temperature {
        if temperature > 2.0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Gemini temperature must be between zero and two",
            ));
        }
        wire.insert("temperature".to_string(), Value::from(temperature));
    }
    if let Some(top_p) = generation.top_p {
        wire.insert("topP".to_string(), Value::from(top_p));
    }
    if !generation.stop_sequences.is_empty() {
        if generation.stop_sequences.len() > MAX_STOP_SEQUENCES {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Gemini accepts at most five stop sequences",
            ));
        }
        wire.insert(
            "stopSequences".to_string(),
            serde_json::to_value(&generation.stop_sequences).map_err(|source| {
                Error::new(
                    ErrorKind::Internal,
                    "Gemini stop sequences could not be encoded",
                )
                .with_source(source)
            })?,
        );
    }
    if let Some(seed) = generation.seed {
        if seed > i32::MAX as u64 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Gemini seed exceeds the stable v1 integer range",
            ));
        }
        wire.insert("seed".to_string(), Value::from(seed));
    }
    if let Some(top_k) = config.top_k.or(generation.top_k) {
        if top_k == 0 || top_k > i32::MAX as u32 {
            return Err(Error::new(
                if config.top_k.is_some() {
                    ErrorKind::Configuration
                } else {
                    ErrorKind::InvalidInput
                },
                "Gemini top-k must be positive and within the stable v1 integer range",
            ));
        }
        wire.insert("topK".to_string(), Value::from(top_k));
    }
    if let Some(presence_penalty) = generation.presence_penalty {
        wire.insert("presencePenalty".to_string(), Value::from(presence_penalty));
    }
    if let Some(frequency_penalty) = generation.frequency_penalty {
        wire.insert(
            "frequencyPenalty".to_string(),
            Value::from(frequency_penalty),
        );
    }
    if let Some(resolution) = config.media_resolution {
        wire.insert("mediaResolution".to_string(), json!(resolution));
    }
    let mut thinking = config.thinking.unwrap_or_default();
    if let Some(reasoning) = generation.reasoning {
        if thinking.budget.is_some() || thinking.level.is_some() {
            return Err(Error::configuration(
                "Gemini thinking budget or level conflicts with the unified reasoning effort",
            ));
        }
        use siumai_core::ReasoningEffort;
        thinking = match reasoning {
            ReasoningEffort::None => thinking.with_budget(0),
            ReasoningEffort::Minimal => thinking.with_level(GenerateContentThinkingLevel::Minimal),
            ReasoningEffort::Low => thinking.with_level(GenerateContentThinkingLevel::Low),
            ReasoningEffort::Medium => thinking.with_level(GenerateContentThinkingLevel::Medium),
            ReasoningEffort::High => thinking.with_level(GenerateContentThinkingLevel::High),
            ReasoningEffort::XHigh => thinking.with_level(GenerateContentThinkingLevel::XHigh),
            _ => {
                return Err(Error::unsupported(
                    "Gemini Generate Content does not support this reasoning effort",
                ));
            }
        };
    }
    thinking.validate()?;
    let mut value = Map::new();
    if let Some(include) = thinking.include_thoughts {
        value.insert("includeThoughts".to_string(), Value::Bool(include));
    }
    if let Some(budget) = thinking.budget {
        value.insert("thinkingBudget".to_string(), Value::from(budget));
    }
    if let Some(level) = thinking.level {
        value.insert("thinkingLevel".to_string(), Value::from(level.as_wire()));
    }
    if !value.is_empty() {
        wire.insert("thinkingConfig".to_string(), Value::Object(value));
    }
    if let Some(structured) = &request.structured_output {
        if !structured.strict {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini Generate Content cannot preserve non-strict structured-output semantics",
            ));
        }
        wire.insert(
            "responseFormat".to_string(),
            json!({
                "text": {
                    "mimeType": "APPLICATION_JSON",
                    "schema": structured.schema,
                }
            }),
        );
    }
    Ok(wire)
}

fn encode_messages(
    messages: &[Message],
    scope: &ProviderScope,
    model: &ModelId,
    inline_media: &mut InlineMedia,
) -> Result<(Option<Vec<Value>>, Vec<Value>), Error> {
    let mut system_parts = Vec::new();
    let mut contents = Vec::new();
    let mut preceding_calls = None;

    for turn in messages.chunk_by(|left, right| {
        left.role() == MessageRole::Tool && right.role() == MessageRole::Tool
    }) {
        let message = &turn[0];
        match message.role() {
            MessageRole::System | MessageRole::Developer => {
                if !contents.is_empty() {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "Gemini cannot preserve a system or developer instruction after conversation content",
                    ));
                }
                for part in message.content() {
                    let ContentPart::Text { text } = part.content() else {
                        return Err(Error::new(
                            ErrorKind::Unsupported,
                            "Gemini system and developer instructions support text only",
                        ));
                    };
                    system_parts.push(json!({"text": text}));
                }
            }
            MessageRole::User => {
                preceding_calls = None;
                let parts = message
                    .content()
                    .iter()
                    .map(|part| {
                        let processing = decode_media_processing(part.annotations())?;
                        match part.content() {
                            ContentPart::Text { text } => {
                                if processing.is_some() {
                                    return Err(Error::invalid_input(
                                        "Gemini mediaProcessing annotation requires a video media part",
                                    ));
                                }
                                Ok(json!({"text": text}))
                            }
                            ContentPart::Media(media) => {
                                encode_media_with_processing(media, processing, inline_media)
                            }
                            _ => Err(Error::new(
                                ErrorKind::InvalidInput,
                                "Gemini user content contains an unsupported part",
                            )),
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                push_content(&mut contents, "user", parts)?;
            }
            MessageRole::Assistant => {
                let assistant = encode_assistant_message(message, scope, model, inline_media)?;
                push_content(&mut contents, "model", assistant.parts)?;
                preceding_calls = Some(assistant.calls);
            }
            MessageRole::Tool => {
                if let Some(calls) = preceding_calls.take() {
                    let parts = encode_tool_turn(turn, &calls, inline_media)?;
                    push_content(&mut contents, "user", parts)?;
                } else {
                    let calls = BTreeMap::new();
                    for message in turn {
                        let parts =
                            encode_tool_turn(std::slice::from_ref(message), &calls, inline_media)?;
                        push_content(&mut contents, "user", parts)?;
                    }
                }
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "Gemini Generate Content does not support this message role",
                ));
            }
        }
    }

    Ok(((!system_parts.is_empty()).then_some(system_parts), contents))
}

fn push_content(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) -> Result<(), Error> {
    if parts.is_empty() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini content turns must not be empty",
        ));
    }
    if parts.len() > MAX_PARTS_PER_CONTENT {
        return Err(Error::new(
            ErrorKind::LimitExceeded,
            "Gemini content turn exceeded the part limit",
        ));
    }
    contents.push(json!({"role": role, "parts": parts}));
    Ok(())
}

#[derive(Default)]
struct AssistantTurn<'a> {
    parts: Vec<Value>,
    calls: BTreeMap<&'a str, ReplayedCall<'a>>,
}

struct ReplayedCall<'a> {
    name: &'a str,
    native_id: Option<&'a str>,
    position: usize,
}

impl<'a> AssistantTurn<'a> {
    fn record_call(&mut self, local_id: &'a str, call: ReplayedCall<'a>) -> Result<(), Error> {
        if self.calls.insert(local_id, call).is_some() {
            return Err(Error::invalid_input(
                "Gemini assistant history has duplicate function-call identities in one turn",
            ));
        }
        Ok(())
    }
}

fn encode_assistant_message<'a>(
    message: &'a Message,
    scope: &ProviderScope,
    model: &ModelId,
    inline_media: &mut InlineMedia,
) -> Result<AssistantTurn<'a>, Error> {
    let mut assistant = AssistantTurn::default();
    let mut suppressed = BTreeSet::new();
    for (opaque_index, part) in message.content().iter().enumerate() {
        let ContentPart::ProviderOpaque(opaque) = part.content() else {
            continue;
        };
        validate_replay_item(opaque, scope, model)?;
        let raw = opaque.data();
        if let Some(call) = raw.get("functionCall") {
            let name = required_text(call, "name", "Gemini replay function call omitted its name")?;
            let arguments = call.get("args").cloned().unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "Gemini replay function-call arguments must be a JSON object",
                ));
            }
            let native_id = call.get("id").and_then(Value::as_str);
            let local_id = opaque
                .relations()
                .iter()
                .find(|relation| relation.kind() == "call")
                .map(ProviderItemRelation::target_id)
                .or(native_id);
            if let Some(local_id) = local_id {
                assistant.record_call(
                    local_id,
                    ReplayedCall {
                        name,
                        native_id,
                        position: opaque_index,
                    },
                )?;
                if let Some((index, sibling)) =
                    message
                        .content()
                        .iter()
                        .enumerate()
                        .find_map(|(index, candidate)| match candidate.content() {
                            ContentPart::ToolCall(call) if call.id() == local_id => {
                                Some((index, call))
                            }
                            _ => None,
                        })
                {
                    if sibling.name() != name || sibling.arguments() != &arguments {
                        return Err(Error::invalid_input(
                            "Gemini native function-call replay disagrees with its portable sibling",
                        ));
                    }
                    suppressed.insert(index);
                }
            }
        } else if raw.get("thoughtSignature").is_some()
            && (raw.get("inlineData").is_some() || raw.get("fileData").is_some())
        {
            // Projection places the matching media immediately before its native part.
            // Pair by position so a separate attachment with the same data is preserved.
            if let Some(index) = opaque_index.checked_sub(1)
                && let ContentPart::Media(media) = message.content()[index].content()
                && media == &decode_media(raw)?
            {
                suppressed.insert(index);
            }
        } else if !is_code_part(raw)
            && let Some(text) = raw.get("text").and_then(Value::as_str)
            && let Some(index) = opaque_index.checked_sub(1)
        {
            let thought = raw.get("thought").and_then(Value::as_bool) == Some(true);
            let matches_companion = match message.content()[index].content() {
                ContentPart::Reasoning { text: sibling } => thought && sibling == text,
                ContentPart::Text { text: sibling } => !thought && sibling == text,
                _ => false,
            };
            if matches_companion {
                suppressed.insert(index);
            }
        }
    }

    let mut has_function_call_signature = message.content().iter().any(|part| {
        matches!(
            part.content(),
            ContentPart::ProviderOpaque(opaque)
                if opaque.data().get("functionCall").is_some()
                    && opaque.data().get("thoughtSignature").is_some()
        )
    });
    let supports_signature_sentinel = model_accepts_thought_signature_sentinel(model);

    for (index, part) in message.content().iter().enumerate() {
        if suppressed.contains(&index) {
            continue;
        }
        let wire = match part.content() {
            ContentPart::Text { text } => json!({"text": text}),
            ContentPart::Reasoning { text } => json!({"text": text, "thought": true}),
            ContentPart::Media(media) => encode_media(media, inline_media)?,
            ContentPart::ToolCall(call) => {
                if !call.arguments().is_object() {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "Gemini function-call arguments must be a JSON object",
                    ));
                }
                assistant.record_call(
                    call.id(),
                    ReplayedCall {
                        name: call.name(),
                        native_id: None,
                        position: index,
                    },
                )?;
                let mut part_obj = Map::new();
                part_obj.insert(
                    "functionCall".to_string(),
                    json!({
                        "name": call.name(),
                        "args": call.arguments(),
                    }),
                );
                if supports_signature_sentinel && !has_function_call_signature {
                    part_obj.insert(
                        "thoughtSignature".to_string(),
                        Value::String("skip_thought_signature_validator".to_string()),
                    );
                    has_function_call_signature = true;
                }
                Value::Object(part_obj)
            }
            ContentPart::ProviderOpaque(opaque) => opaque.data().clone(),
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "Gemini assistant history contains an unsupported content part",
                ));
            }
        };
        assistant.parts.push(wire);
    }
    Ok(assistant)
}

fn validate_replay_item(
    item: &OpaqueProviderItem,
    scope: &ProviderScope,
    model: &ModelId,
) -> Result<(), Error> {
    if item.kind() != GENERATE_CONTENT_PART_KIND
        || !item.provenance().matches_replay_target(scope)
        || item.provenance().model() != model
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini Generate Content replay state does not match the target execution scope",
        ));
    }
    if !item.data().is_object() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini Generate Content replay state is malformed",
        ));
    }
    Ok(())
}

pub(super) enum InlineMedia {
    Base64,
    Measure(usize),
}

pub(super) fn encode_media(
    media: &MediaPart,
    inline_media: &mut InlineMedia,
) -> Result<Value, Error> {
    encode_media_with_processing(media, None, inline_media)
}

fn decode_media_processing(
    annotations: &siumai_core::ContentAnnotations,
) -> Result<Option<GenerateContentMediaProcessing>, Error> {
    annotations
        .decode::<GenerateContentMediaProcessing>()
        .map_err(|source| {
            Error::new(
                ErrorKind::InvalidInput,
                "Gemini Generate Content mediaProcessing annotation is invalid",
            )
            .with_source(source)
        })
}

fn encode_media_with_processing(
    media: &MediaPart,
    processing: Option<GenerateContentMediaProcessing>,
    inline_media: &mut InlineMedia,
) -> Result<Value, Error> {
    if media.name.is_some() {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "Gemini Generate Content cannot preserve portable media names",
        ));
    }
    if !valid_media_type(&media.media_type) {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini media input has an invalid MIME type",
        ));
    }
    if processing.is_some() && !media.media_type.starts_with("video/") {
        return Err(Error::invalid_input(
            "Gemini mediaProcessing annotation requires a video media part",
        ));
    }
    let mut part = match &media.data {
        MediaData::Bytes(bytes) => {
            if bytes.is_empty() || bytes.len() > MAX_MEDIA_BYTES {
                return Err(Error::new(
                    ErrorKind::LimitExceeded,
                    "Gemini inline media violated the protocol media limit",
                ));
            }
            let data = match inline_media {
                InlineMedia::Base64 => base64::engine::general_purpose::STANDARD.encode(bytes),
                InlineMedia::Measure(encoded_bytes) => {
                    *encoded_bytes = encoded_bytes.saturating_add(bytes.len().div_ceil(3) * 4);
                    String::new()
                }
            };
            json!({
                "inlineData": {
                    "mimeType": media.media_type,
                    "data": data,
                }
            })
        }
        MediaData::Url(uri) => {
            if !valid_bounded_text(uri, MAX_METADATA_TEXT_BYTES * 4) {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "Gemini file media URI is invalid",
                ));
            }
            json!({
                "fileData": {
                    "mimeType": media.media_type,
                    "fileUri": uri,
                }
            })
        }
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini Generate Content does not support this media carrier",
            ));
        }
    };
    if let Some(processing) = processing
        && let Some(object) = part.as_object_mut()
    {
        object.insert(
            "mediaProcessing".to_string(),
            json!(processing.media_processing),
        );
    }
    Ok(part)
}

fn encode_tool_turn(
    messages: &[Message],
    calls: &BTreeMap<&str, ReplayedCall<'_>>,
    inline_media: &mut InlineMedia,
) -> Result<Vec<Value>, Error> {
    let mut responses = BTreeMap::new();
    for message in messages {
        if message.content().is_empty() {
            return Err(Error::invalid_input(
                "Gemini content turns must not be empty",
            ));
        }
        for part in message.content() {
            let ContentPart::ToolResult(result) = part.content() else {
                return Err(Error::invalid_input(
                    "Gemini tool message contains an unsupported part",
                ));
            };
            if responses.len() >= MAX_PARTS_PER_CONTENT {
                return Err(Error::new(
                    ErrorKind::LimitExceeded,
                    "Gemini content turn exceeded the part limit",
                ));
            }
            let (position, native_id) = if calls.is_empty() {
                (responses.len(), None)
            } else {
                let call = calls.get(result.call_id.as_str()).ok_or_else(|| {
                    Error::invalid_input(
                        "Gemini tool result does not match a call in the preceding model turn",
                    )
                })?;
                if call.name != result.name || responses.contains_key(&call.position) {
                    return Err(Error::invalid_input(
                        "Gemini tool result has a mismatched name or duplicates a call in this turn",
                    ));
                }
                (call.position, call.native_id)
            };
            responses.insert(
                position,
                encode_tool_result(result, native_id, inline_media)?,
            );
        }
    }
    if !calls.is_empty() && responses.len() != calls.len() {
        return Err(Error::invalid_input(
            "Gemini requires a result for every function call in the preceding model turn",
        ));
    }
    Ok(responses.into_values().collect())
}

fn model_accepts_thought_signature_sentinel(model: &ModelId) -> bool {
    let bare = model
        .as_str()
        .strip_prefix("models/")
        .unwrap_or(model.as_str())
        .to_ascii_lowercase();
    !(bare.starts_with("gemini-1.")
        || bare.starts_with("gemini-2.0")
        || bare.starts_with("gemini-2.5")
        || bare.starts_with("gemini-pro"))
}

const MAX_REF_SCAN_DEPTH: usize = 64;
const MAX_REF_SCAN_NODES: usize = 16_384;

fn contains_ref_key(root: &Value) -> Result<bool, Error> {
    let mut stack = vec![(root, 0usize)];
    let mut visited = 0usize;
    while let Some((value, depth)) = stack.pop() {
        visited += 1;
        if depth > MAX_REF_SCAN_DEPTH || visited > MAX_REF_SCAN_NODES {
            return Err(Error::new(
                ErrorKind::LimitExceeded,
                "Gemini tool result JSON exceeded traversal depth or node limits",
            ));
        }
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    if key == "$ref" {
                        return Ok(true);
                    }
                    stack.push((child, depth + 1));
                }
            }
            Value::Array(items) => {
                for child in items {
                    stack.push((child, depth + 1));
                }
            }
            _ => {}
        }
    }
    Ok(false)
}

fn encode_tool_result(
    result: &ToolResult,
    native_id: Option<&str>,
    inline_media: &mut InlineMedia,
) -> Result<Value, Error> {
    if !valid_bounded_text(&result.call_id, MAX_METADATA_TEXT_BYTES)
        || !valid_bounded_text(&result.name, 128)
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini tool result contains an invalid identity",
        ));
    }
    let (response, media_parts) = match &result.outcome {
        ToolOutcome::Success { value } => match value {
            Value::Object(_) | Value::Array(_) if contains_ref_key(value)? => {
                let serialized = serde_json::to_string(value).map_err(|source| {
                    Error::new(
                        ErrorKind::Internal,
                        "Gemini tool result containing $ref could not be serialized",
                    )
                    .with_source(source)
                })?;
                (json!({"output": serialized}), Vec::new())
            }
            Value::Object(_) => (value.clone(), Vec::new()),
            value => (json!({"output": value}), Vec::new()),
        },
        ToolOutcome::Parts { parts } => encode_tool_result_parts(parts, inline_media)?,
        ToolOutcome::Denied { reason } => (
            json!({
                "error": {"type": "denied", "message": reason}
            }),
            Vec::new(),
        ),
        ToolOutcome::ExecutionFailed {
            message,
            retryable,
            details,
        } => {
            let safe_details = match details {
                Some(detail_value) if contains_ref_key(detail_value)? => {
                    let serialized = serde_json::to_string(detail_value).map_err(|source| {
                        Error::new(
                            ErrorKind::Internal,
                            "Gemini tool error details containing $ref could not be serialized",
                        )
                        .with_source(source)
                    })?;
                    Some(Value::String(serialized))
                }
                other => other.clone(),
            };
            (
                json!({
                    "error": {
                        "type": "execution_failed",
                        "message": message,
                        "retryable": retryable,
                        "details": safe_details,
                    }
                }),
                Vec::new(),
            )
        }
        ToolOutcome::Cancelled { reason } => (
            json!({
                "error": {"type": "cancelled", "message": reason}
            }),
            Vec::new(),
        ),
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini does not support this tool-result outcome",
            ));
        }
    };
    ensure_encoded_value_limit(
        &response,
        MAX_PROVIDER_METADATA_BYTES,
        "Gemini tool result exceeded the protocol value limit",
    )?;
    let mut function_response = Map::new();
    function_response.insert("name".to_string(), Value::from(result.name.as_str()));
    function_response.insert("response".to_string(), response);
    if !media_parts.is_empty() {
        function_response.insert("parts".to_string(), Value::Array(media_parts));
    }
    if let Some(id) = native_id {
        function_response.insert("id".to_string(), Value::from(id));
    }
    Ok(json!({"functionResponse": function_response}))
}

fn encode_tool_result_parts(
    parts: &[ToolResultPart],
    inline_media: &mut InlineMedia,
) -> Result<(Value, Vec<Value>), Error> {
    if parts.is_empty() || parts.len() > MAX_PARTS_PER_CONTENT {
        return Err(Error::invalid_input(
            "Gemini multimodal tool result must contain between 1 and 256 parts",
        ));
    }
    let mut outputs = Vec::new();
    let mut media_parts = Vec::new();
    for part in parts {
        match part {
            ToolResultPart::Text { text } => {
                outputs.push(Value::String(text.clone()));
            }
            ToolResultPart::Json { value } => {
                if contains_ref_key(value)? {
                    let serialized = serde_json::to_string(value).map_err(|source| {
                        Error::new(
                            ErrorKind::Internal,
                            "Gemini tool result JSON containing $ref could not be serialized",
                        )
                        .with_source(source)
                    })?;
                    outputs.push(Value::String(serialized));
                } else {
                    outputs.push(value.clone());
                }
            }
            ToolResultPart::Media(media) => {
                media_parts.push(encode_media(media, inline_media)?);
            }
            _ => {
                return Err(Error::unsupported(
                    "Gemini does not support this tool-result part",
                ));
            }
        }
    }
    let response = match outputs.as_slice() {
        [] => json!({}),
        [Value::Object(_)] => outputs.into_iter().next().expect("single object output"),
        [_] => json!({"output": outputs.into_iter().next().expect("single output")}),
        _ => json!({"output": outputs}),
    };
    Ok((response, media_parts))
}

fn encode_tools(
    functions: &[ToolSpec],
    hosted: &[GenerateContentHostedTool],
) -> Result<Vec<Value>, Error> {
    validate_hosted_tools(hosted)?;
    let declarations = functions
        .iter()
        .map(|tool| {
            if !tool.input_schema().is_object() {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "Gemini function declarations require an object schema",
                ));
            }
            let mut declaration = Map::new();
            declaration.insert("name".to_string(), Value::from(tool.name()));
            if let Some(description) = tool.description().filter(|text| !text.trim().is_empty()) {
                declaration.insert("description".to_string(), Value::from(description));
            }
            declaration.insert(
                "parametersJsonSchema".to_string(),
                tool.input_schema().clone(),
            );
            Ok(Value::Object(declaration))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let mut tools = Vec::with_capacity(usize::from(!declarations.is_empty()) + hosted.len());
    if !declarations.is_empty() {
        tools.push(json!({"functionDeclarations": declarations}));
    }
    tools.extend(hosted.iter().map(|tool| json!(tool)));
    Ok(tools)
}

fn encode_tool_config(
    request: &LanguageRequest,
    mixed_tools: bool,
) -> Result<Option<Value>, Error> {
    if request.tool_choice.is_some() && request.tools.is_empty() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini tool choice requires at least one function declaration",
        ));
    }
    let mut config = Map::new();
    if mixed_tools {
        config.insert(
            "includeServerSideToolInvocations".to_string(),
            Value::Bool(true),
        );
    }
    if let Some(choice) = &request.tool_choice {
        let calling = match choice {
            ToolChoice::Auto if mixed_tools => json!({"mode": "VALIDATED"}),
            ToolChoice::Auto => json!({"mode": "AUTO"}),
            ToolChoice::None => json!({"mode": "NONE"}),
            ToolChoice::Required => json!({"mode": "ANY"}),
            ToolChoice::Named { name } => json!({"mode": "ANY", "allowedFunctionNames": [name]}),
            _ => {
                return Err(Error::unsupported(
                    "Gemini does not support this portable tool choice",
                ));
            }
        };
        config.insert("functionCallingConfig".to_string(), calling);
    }
    Ok((!config.is_empty()).then_some(Value::Object(config)))
}

fn validate_grounding_indices(metadata: &Value) -> Result<(), Error> {
    if !metadata.is_object() {
        return Err(Error::protocol_violation(
            "Gemini grounding metadata was not an object",
        ));
    }
    let chunk_count = grounding_array(metadata, "groundingChunks")?.len();
    for support in grounding_array(metadata, "groundingSupports")? {
        if !support.is_object() {
            return Err(Error::protocol_violation(
                "Gemini grounding support was not an object",
            ));
        }
        if grounding_array(support, "groundingChunkIndices")?
            .iter()
            .any(|index| {
                index
                    .as_u64()
                    .is_none_or(|index| index >= chunk_count as u64)
            })
        {
            return Err(Error::protocol_violation(
                "Gemini grounding support contained an invalid grounding chunk index",
            ));
        }
    }
    Ok(())
}

fn grounding_array<'a>(parent: &'a Value, field: &str) -> Result<&'a [Value], Error> {
    match parent.get(field) {
        None | Some(Value::Null) => Ok(&[]),
        Some(Value::Array(values)) => Ok(values),
        _ => Err(Error::protocol_violation(
            "Gemini grounding metadata contained an invalid array",
        )),
    }
}

fn grounding_citations(metadata: &Value) -> impl Iterator<Item = Citation> {
    let mut seen = HashSet::new();
    metadata
        .get("groundingChunks")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(move |(index, chunk)| {
            let (kind, source) = chunk
                .get("web")
                .and_then(Value::as_object)
                .map(|web| ("web", web))
                .or_else(|| {
                    chunk
                        .get("maps")
                        .and_then(Value::as_object)
                        .map(|maps| ("maps", maps))
                })?;
            let uri = source.get("uri")?.as_str()?;
            if !valid_grounding_uri(uri) || !seen.insert(uri) {
                return None;
            }
            let title = source
                .get("title")
                .and_then(Value::as_str)
                .filter(|title| valid_bounded_text(title, MAX_METADATA_TEXT_BYTES));
            Some(Citation {
                source_id: format!("gemini-grounding-{kind}-{index}"),
                title: title.map(str::to_owned),
                url: Some(uri.to_owned()),
                start: None,
                end: None,
                provider: BTreeMap::new(),
            })
        })
}

pub(super) fn valid_grounding_uri(uri: &str) -> bool {
    valid_bounded_text(uri, MAX_GROUNDING_URI_BYTES)
        && !uri.chars().any(char::is_whitespace)
        && ["https://", "http://"].iter().any(|prefix| {
            uri.strip_prefix(prefix)
                .is_some_and(|rest| !rest.is_empty())
        })
}

pub(crate) fn project_response_value(
    native: &Value,
    scope: &ProviderScope,
    requested_model: &ModelId,
    streamed_parts: Option<&[Value]>,
) -> Result<Result<LanguageResponse, Error>, Error> {
    let wire = serde_json::from_value::<GenerateContentResponseWire>(native.clone()).map_err(
        |source| {
            Error::protocol_violation("Gemini Generate Content response is malformed")
                .with_source(source)
        },
    )?;
    if wire.candidates.len() > MAX_CANDIDATES {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "portable Gemini Generate Content responses support exactly one candidate",
        ));
    }

    let response_id = checked_optional_text(
        wire.response_id,
        MAX_RESPONSE_ID_BYTES,
        "response identifier",
    )?;
    let response_model = wire
        .model_version
        .map(ModelId::new)
        .transpose()
        .map_err(|source| {
            Error::protocol_violation("Gemini returned an invalid response model")
                .with_source(source)
        })?
        .unwrap_or_else(|| requested_model.clone());
    let usage = decode_usage(wire.usage_metadata)?;
    let mut provider = BTreeMap::new();
    retain_provider_metadata(
        &mut provider,
        "google.generate_content.prompt_feedback",
        wire.prompt_feedback.as_ref(),
    )?;
    retain_provider_metadata(
        &mut provider,
        "google.generate_content.model_status",
        wire.model_status.as_ref(),
    )?;

    let (terminal, content, warnings) = if let Some(candidate) = wire.candidates.first() {
        if candidate.index.unwrap_or(0) != 0 {
            return Err(Error::protocol_violation(
                "Gemini portable response candidate had a non-zero index",
            ));
        }
        let content_wire = candidate.content.clone().unwrap_or_default();
        if content_wire
            .role
            .as_deref()
            .is_some_and(|role| role != "model")
        {
            return Err(Error::protocol_violation(
                "Gemini response candidate used an invalid content role",
            ));
        }
        if content_wire.parts.len() > MAX_PARTS_PER_CONTENT {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini response candidate exceeded the content-part limit",
            ));
        }
        let normalized;
        let parts = if let Some(parts) = streamed_parts {
            parts
        } else {
            normalized = normalize_response_parts(content_wire.parts)?;
            &normalized
        };
        let mut projected = Vec::new();
        let mut warnings = Vec::new();
        for (part_index, part) in parts.iter().enumerate() {
            project_response_part(
                part,
                scope,
                requested_model,
                response_id.as_deref(),
                0,
                part_index,
                &mut projected,
                &mut warnings,
            )?;
        }
        let terminal = map_finish_reason(
            candidate.finish_reason.as_deref(),
            projected
                .iter()
                .any(|part| matches!(part, ContentPart::ToolCall(_))),
        )?;
        let metadata = candidate.metadata_value();
        retain_provider_metadata(
            &mut provider,
            "google.generate_content.candidate",
            Some(&metadata),
        )?;
        if let Some(grounding) = &candidate.grounding_metadata {
            validate_grounding_indices(grounding)?;
            projected.extend(grounding_citations(grounding).map(ContentPart::Citation));
        }
        (terminal, projected, warnings)
    } else if prompt_block_reason(wire.prompt_feedback.as_ref())?.is_some() {
        (
            GenerateContentTerminal::Success(LanguageTermination::Incomplete(
                LanguageIncompleteReason::ContentFilter,
            )),
            vec![ContentPart::Refusal { reason: None }],
            Vec::new(),
        )
    } else {
        return Err(Error::protocol_violation(
            "Gemini Generate Content response omitted both candidates and prompt-block feedback",
        ));
    };

    let termination = match terminal {
        GenerateContentTerminal::Success(termination) => termination,
        GenerateContentTerminal::Failed => {
            let error = Error::new(
                ErrorKind::Provider,
                "Gemini Generate Content failed to produce a valid result",
            );
            return Ok(Err(
                error.with_optional_partial(partial_output(&content, &usage))
            ));
        }
    };

    let mut response = LanguageResponse::new(termination, content, usage)
        .map_err(|source| {
            Error::protocol_violation(
                "Gemini Generate Content produced an invalid portable response",
            )
            .with_source(source)
        })?
        .with_model(response_model)
        .with_warnings(warnings)
        .with_provider_metadata(provider);
    if let Some(response_id) = response_id {
        response = response.with_id(response_id);
    }
    Ok(Ok(response))
}

pub(crate) fn normalize_response_parts(parts: Vec<Value>) -> Result<Vec<Value>, Error> {
    let mut normalized: Vec<Value> = Vec::with_capacity(parts.len());
    for part in parts {
        ensure_encoded_value_limit(
            &part,
            MAX_PROVIDER_METADATA_BYTES,
            "Gemini response part exceeded the protocol value limit",
        )?;
        // Validate before coalescing so a malformed flag cannot disappear into its neighbor.
        response_thought(&part)?;
        if compatible_text_part(&part) && part["text"] == "" {
            continue;
        }
        if let Some(previous) = normalized.last_mut()
            && merge_response_text(previous, &part)
        {
            continue;
        }
        normalized.push(part);
    }
    Ok(normalized)
}

pub(super) fn response_thought(part: &Value) -> Result<bool, Error> {
    match part.get("thought") {
        Some(Value::Bool(value)) => Ok(*value),
        None => Ok(false),
        _ => Err(Error::new(
            ErrorKind::Protocol,
            "Gemini thought must be a boolean",
        )),
    }
}

pub(super) fn merge_response_text(previous: &mut Value, next: &Value) -> bool {
    let is_thought = |part: &Value| part.get("thought").and_then(Value::as_bool) == Some(true);
    if compatible_text_part(previous)
        && compatible_text_part(next)
        && is_thought(previous) == is_thought(next)
        && let Some(Value::String(previous)) = previous.get_mut("text")
        && let Some(next) = next.get("text").and_then(Value::as_str)
    {
        previous.push_str(next);
        true
    } else {
        false
    }
}

pub(super) fn compatible_text_part(part: &Value) -> bool {
    part.as_object().is_some_and(|object| {
        object
            .keys()
            .all(|key| matches!(key.as_str(), "text" | "thought"))
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_response_part(
    part: &Value,
    scope: &ProviderScope,
    model: &ModelId,
    response_id: Option<&str>,
    candidate_index: usize,
    part_index: usize,
    content: &mut Vec<ContentPart>,
    warnings: &mut Vec<Warning>,
) -> Result<(), Error> {
    if is_code_part(part) {
        content.push(ContentPart::ProviderOpaque(opaque_part(
            part, scope, model, None, None,
        )?));
        return Ok(());
    }
    if let Some(text) = part.get("text").and_then(Value::as_str) {
        if text.is_empty() {
            if !compatible_text_part(part) {
                content.push(ContentPart::ProviderOpaque(opaque_part(
                    part, scope, model, None, None,
                )?));
            }
        } else if response_thought(part)? {
            content.push(ContentPart::Reasoning {
                text: text.to_string(),
            });
            // Merged plain reasoning needs no opaque companion once it outgrows one wire part.
            if !compatible_text_part(part)
                || encoded_json_size(part).is_ok_and(|size| size <= MAX_PROVIDER_METADATA_BYTES)
            {
                content.push(ContentPart::ProviderOpaque(opaque_part(
                    part, scope, model, None, None,
                )?));
            }
        } else {
            content.push(ContentPart::Text {
                text: text.to_string(),
            });
            if !compatible_text_part(part) {
                content.push(ContentPart::ProviderOpaque(opaque_part(
                    part, scope, model, None, None,
                )?));
            }
        }
        return Ok(());
    }
    if part.get("inlineData").is_some() || part.get("fileData").is_some() {
        content.push(ContentPart::Media(decode_media(part)?));
        if part.get("thoughtSignature").is_some() {
            content.push(ContentPart::ProviderOpaque(opaque_part(
                part, scope, model, None, None,
            )?));
        }
        return Ok(());
    }
    if let Some(call) = part.get("functionCall") {
        let name = required_text(call, "name", "Gemini function call omitted its name")?;
        let arguments = call.get("args").cloned().unwrap_or_else(|| json!({}));
        if !arguments.is_object() {
            return Err(Error::protocol_violation(
                "Gemini function-call arguments were not a JSON object",
            ));
        }
        let wire_id = checked_optional_text(
            call.get("id").and_then(Value::as_str).map(str::to_string),
            MAX_METADATA_TEXT_BYTES,
            "function call identifier",
        )?;
        let public_id = match wire_id.clone() {
            Some(wire_id) => wire_id,
            None => synthetic_call_id(response_id, candidate_index, part_index)?,
        };
        let portable = ToolCall::local(public_id.clone(), name, arguments).map_err(|source| {
            Error::protocol_violation("Gemini returned an invalid caller-executed function call")
                .with_source(source)
        })?;
        content.push(ContentPart::ToolCall(portable));
        content.push(ContentPart::ProviderOpaque(opaque_part(
            part,
            scope,
            model,
            wire_id.as_deref(),
            Some(public_id.as_str()),
        )?));
        return Ok(());
    }

    content.push(ContentPart::ProviderOpaque(opaque_part(
        part, scope, model, None, None,
    )?));
    warnings.push(Warning::new(
        WarningKind::UnsupportedOption,
        "Gemini returned a provider-native Generate Content part retained as replay data",
    ));
    Ok(())
}

pub(crate) fn is_code_part(part: &Value) -> bool {
    part.get("executableCode").is_some() || part.get("codeExecutionResult").is_some()
}

pub(super) fn decode_media(part: &Value) -> Result<MediaPart, Error> {
    if let Some(inline) = part.get("inlineData") {
        let media_type = required_text(
            inline,
            "mimeType",
            "Gemini inline media omitted its MIME type",
        )?;
        if !valid_media_type(media_type) {
            return Err(Error::protocol_violation(
                "Gemini returned an invalid inline-media MIME type",
            ));
        }
        let encoded = inline.get("data").and_then(Value::as_str).ok_or_else(|| {
            Error::protocol_violation("Gemini inline media omitted its base64 data")
        })?;
        if encoded.len() > MAX_MEDIA_ENCODED_BYTES {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini inline media exceeded the encoded media limit",
            ));
        }
        use base64::engine::general_purpose::{STANDARD_PAD_INDIFFERENT, URL_SAFE_PAD_INDIFFERENT};
        let engine = if encoded.contains(['-', '_']) {
            URL_SAFE_PAD_INDIFFERENT
        } else {
            STANDARD_PAD_INDIFFERENT
        };
        let decoded = engine.decode(encoded).map_err(|source| {
            Error::protocol_violation("Gemini returned invalid base64 media").with_source(source)
        })?;
        if decoded.is_empty() || decoded.len() > MAX_MEDIA_BYTES {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini inline media violated the decoded media limit",
            ));
        }
        return Ok(MediaPart {
            media_type: media_type.to_string(),
            data: MediaData::Bytes(decoded.into()),
            name: None,
        });
    }
    if let Some(file) = part.get("fileData") {
        let media_type =
            required_text(file, "mimeType", "Gemini file media omitted its MIME type")?;
        let uri = file
            .get("fileUri")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::protocol_violation("Gemini file media omitted its URI"))?;
        if !valid_media_type(media_type) || !valid_bounded_text(uri, MAX_METADATA_TEXT_BYTES * 4) {
            return Err(Error::protocol_violation(
                "Gemini returned invalid file media",
            ));
        }
        return Ok(MediaPart {
            media_type: media_type.to_string(),
            data: MediaData::Url(uri.to_string()),
            name: None,
        });
    }
    Err(Error::protocol_violation(
        "Gemini media part omitted inline or file data",
    ))
}

fn opaque_part(
    part: &Value,
    scope: &ProviderScope,
    model: &ModelId,
    wire_id: Option<&str>,
    public_call_id: Option<&str>,
) -> Result<OpaqueProviderItem, Error> {
    let provenance = ProviderProvenance::from_scope(scope, model.clone()).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "Gemini Generate Content replay requires an explicit replay domain",
        )
        .with_source(source)
    })?;
    let mut builder =
        OpaqueProviderItem::builder(provenance, GENERATE_CONTENT_PART_KIND, part.clone());
    if let Some(wire_id) = wire_id {
        builder = builder.item_id(wire_id);
    }
    if let Some(public_call_id) = public_call_id {
        let relation = ProviderItemRelation::call(public_call_id).map_err(|source| {
            Error::protocol_violation("Gemini function-call relation is invalid")
                .with_source(source)
        })?;
        builder = builder.relations([relation]);
    }
    builder.build().map_err(|source| {
        Error::new(
            ErrorKind::ResponseLimit,
            "Gemini Generate Content part exceeded the opaque replay limit",
        )
        .with_source(source)
    })
}

fn synthetic_call_id(
    response_id: Option<&str>,
    candidate_index: usize,
    part_index: usize,
) -> Result<String, Error> {
    let response_id = response_id.ok_or_else(|| {
        Error::protocol_violation(
            "Gemini function call omitted both its call ID and the enclosing response ID",
        )
    })?;
    Ok(format!(
        "gemini-call:{}:{response_id}:{candidate_index}:{part_index}",
        response_id.len()
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GenerateContentTerminal {
    Success(LanguageTermination),
    Failed,
}

fn map_finish_reason(
    reason: Option<&str>,
    has_tool_call: bool,
) -> Result<GenerateContentTerminal, Error> {
    let reason = reason.ok_or_else(|| {
        Error::protocol_violation("Gemini terminal response omitted its finish reason")
    })?;
    let value = match reason {
        "STOP" if has_tool_call => GenerateContentTerminal::Success(
            LanguageTermination::Completed(LanguageCompletionReason::ToolCalls),
        ),
        "STOP" => GenerateContentTerminal::Success(LanguageTermination::Completed(
            LanguageCompletionReason::Stop,
        )),
        "MAX_TOKENS" => GenerateContentTerminal::Success(LanguageTermination::Incomplete(
            LanguageIncompleteReason::MaxOutputTokens,
        )),
        "SAFETY"
        | "RECITATION"
        | "LANGUAGE"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "IMAGE_RECITATION"
        | "ESCALATION" => GenerateContentTerminal::Success(LanguageTermination::Incomplete(
            LanguageIncompleteReason::ContentFilter,
        )),
        "MALFORMED_FUNCTION_CALL"
        | "MALFORMED_RESPONSE"
        | "UNEXPECTED_TOOL_CALL"
        | "TOO_MANY_TOOL_CALLS"
        | "MISSING_THOUGHT_SIGNATURE"
        | "NO_IMAGE"
        | "IMAGE_OTHER" => GenerateContentTerminal::Failed,
        "FINISH_REASON_UNSPECIFIED" => {
            return Err(Error::protocol_violation(
                "Gemini terminal response used an unspecified finish reason",
            ));
        }
        other if valid_bounded_text(other, 128) => GenerateContentTerminal::Success(
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(other.to_string())),
        ),
        _ => {
            return Err(Error::protocol_violation(
                "Gemini returned an invalid finish reason",
            ));
        }
    };
    Ok(value)
}

/// Decode a Gemini Generate Content `usageMetadata` JSON object into canonical [`Usage`].
pub fn decode_usage_metadata(value: &Value) -> Result<Usage, Error> {
    let wire: UsageMetadataWire = serde_json::from_value(value.clone()).map_err(|source| {
        Error::protocol_violation("Gemini usage metadata was malformed").with_source(source)
    })?;
    decode_usage(Some(wire))
}

pub(crate) fn decode_usage(wire: Option<UsageMetadataWire>) -> Result<Usage, Error> {
    let Some(wire) = wire else {
        return Ok(Usage::default());
    };
    validate_modality_entries(wire.prompt_tokens_details.as_deref())?;
    validate_modality_entries(wire.candidates_tokens_details.as_deref())?;
    validate_modality_entries(wire.cache_tokens_details.as_deref())?;
    validate_modality_entries(wire.tool_use_prompt_tokens_details.as_deref())?;

    let audio_input = sum_modality(wire.prompt_tokens_details.as_deref(), "AUDIO")?;
    let audio_output = sum_modality(wire.candidates_tokens_details.as_deref(), "AUDIO")?;
    let text_output = match wire.candidates_tokens_details.as_deref() {
        Some(details) => sum_modality(Some(details), "TEXT")?,
        None => wire.candidates_token_count,
    };
    let cached = wire
        .cached_content_token_count
        .or(sum_all_modalities(wire.cache_tokens_details.as_deref())?);
    let mut usage = Usage::default()
        .with_input_tokens(wire.prompt_token_count)
        .with_no_cache_input_tokens(
            wire.prompt_token_count
                .zip(cached)
                .and_then(|(prompt, cached)| prompt.checked_sub(cached)),
        )
        .with_output_tokens(wire.candidates_token_count)
        .with_text_output_tokens(text_output)
        .with_total_tokens(wire.total_token_count)
        .with_reasoning_tokens(wire.thoughts_token_count)
        .with_cache_read_tokens(cached)
        .with_audio_input_tokens(audio_input)
        .with_audio_output_tokens(audio_output)
        .with_orchestration_tokens(wire.tool_use_prompt_token_count);

    for (name, value) in [
        (
            "google.prompt_tokens_by_modality",
            wire.prompt_tokens_details.as_ref(),
        ),
        (
            "google.output_tokens_by_modality",
            wire.candidates_tokens_details.as_ref(),
        ),
        (
            "google.cache_tokens_by_modality",
            wire.cache_tokens_details.as_ref(),
        ),
        (
            "google.tool_use_tokens_by_modality",
            wire.tool_use_prompt_tokens_details.as_ref(),
        ),
    ] {
        if let Some(value) = value {
            usage = usage.with_provider_value(
                name,
                serde_json::to_value(value).map_err(|source| {
                    Error::new(
                        ErrorKind::Internal,
                        "Gemini usage modalities could not be retained",
                    )
                    .with_source(source)
                })?,
            );
        }
    }
    if let Some(service_tier) = wire.service_tier {
        if !valid_bounded_text(&service_tier, 64) {
            return Err(Error::protocol_violation(
                "Gemini usage contained an invalid service tier",
            ));
        }
        usage = usage.with_provider_value("google.service_tier", service_tier);
    }
    Ok(usage)
}

pub(super) fn validate_modality_entries(
    entries: Option<&[ModalityTokenCountWire]>,
) -> Result<(), Error> {
    if entries.is_some_and(|entries| {
        entries.len() > MAX_MODALITY_ENTRIES
            || entries.iter().any(|entry| {
                !valid_bounded_text(&entry.modality, MAX_MODALITY_BYTES)
                    || !entry.modality.is_ascii()
            })
    }) {
        Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini usage modalities exceeded the protocol limit",
        ))
    } else {
        Ok(())
    }
}

fn sum_modality(
    entries: Option<&[ModalityTokenCountWire]>,
    modality: &str,
) -> Result<Option<u64>, Error> {
    let Some(entries) = entries else {
        return Ok(None);
    };
    entries
        .iter()
        .filter(|entry| entry.modality == modality)
        .try_fold(None::<u64>, |total, entry| {
            total
                .unwrap_or(0)
                .checked_add(entry.token_count)
                .map(Some)
                .ok_or_else(|| Error::protocol_violation("Gemini modality token counts overflowed"))
        })
}

fn sum_all_modalities(entries: Option<&[ModalityTokenCountWire]>) -> Result<Option<u64>, Error> {
    let Some(entries) = entries else {
        return Ok(None);
    };
    entries
        .iter()
        .try_fold(0_u64, |total, entry| {
            total
                .checked_add(entry.token_count)
                .ok_or_else(|| Error::protocol_violation("Gemini modality token counts overflowed"))
        })
        .map(Some)
}

fn retain_provider_metadata(
    provider: &mut BTreeMap<String, Value>,
    key: &str,
    value: Option<&Value>,
) -> Result<(), Error> {
    let Some(value) = value else {
        return Ok(());
    };
    if value.is_null() || value.as_object().is_some_and(Map::is_empty) {
        return Ok(());
    }
    ensure_encoded_value_limit(
        value,
        MAX_PROVIDER_METADATA_BYTES,
        "Gemini provider metadata exceeded the protocol limit",
    )?;
    provider.insert(key.to_string(), value.clone());
    Ok(())
}

fn prompt_block_reason(prompt_feedback: Option<&Value>) -> Result<Option<&str>, Error> {
    let Some(prompt_feedback) = prompt_feedback else {
        return Ok(None);
    };
    let reason = prompt_feedback.get("blockReason").and_then(Value::as_str);
    if reason.is_some_and(|reason| !valid_bounded_text(reason, 128)) {
        return Err(Error::protocol_violation(
            "Gemini prompt feedback contained an invalid block reason",
        ));
    }
    Ok(reason.filter(|reason| *reason != "BLOCK_REASON_UNSPECIFIED"))
}

fn required_text<'a>(
    value: &'a Value,
    field: &str,
    message: &'static str,
) -> Result<&'a str, Error> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| valid_bounded_text(value, MAX_METADATA_TEXT_BYTES))
        .ok_or_else(|| Error::protocol_violation(message))
}

fn checked_optional_text(
    value: Option<String>,
    maximum: usize,
    _field: &'static str,
) -> Result<Option<String>, Error> {
    value
        .map(|value| {
            if valid_bounded_text(&value, maximum) {
                Ok(value)
            } else {
                Err(Error::protocol_violation(
                    "Gemini returned invalid bounded response metadata",
                ))
            }
        })
        .transpose()
}

pub(crate) fn valid_bounded_text(value: &str, maximum: usize) -> bool {
    !value.is_empty() && value.len() <= maximum && !value.chars().any(char::is_control)
}

fn valid_media_type(value: &str) -> bool {
    valid_bounded_text(value, 256)
        && value.contains('/')
        && value.is_ascii()
        && !value.chars().any(char::is_whitespace)
}

fn ensure_encoded_value_limit(
    value: &Value,
    maximum: usize,
    message: &'static str,
) -> Result<(), Error> {
    let length = encoded_json_size(value).map_err(|source| {
        Error::new(
            ErrorKind::Internal,
            "Gemini protocol value could not be measured",
        )
        .with_source(source)
    })?;
    if length > maximum {
        Err(Error::new(ErrorKind::ResponseLimit, message))
    } else {
        Ok(())
    }
}

pub(super) fn encoded_json_size(value: &impl Serialize) -> Result<usize, serde_json::Error> {
    #[derive(Default)]
    struct ByteCounter(usize);

    impl Write for ByteCounter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 = self.0.saturating_add(bytes.len());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut counter = ByteCounter::default();
    serde_json::to_writer(&mut counter, value)?;
    Ok(counter.0)
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ContentWire {
    #[serde(default)]
    pub(crate) role: Option<String>,
    #[serde(default)]
    pub(crate) parts: Vec<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenerateContentResponseWire {
    #[serde(default)]
    candidates: Vec<CandidateWire>,
    #[serde(default)]
    prompt_feedback: Option<Value>,
    #[serde(default)]
    usage_metadata: Option<UsageMetadataWire>,
    #[serde(default)]
    model_version: Option<String>,
    #[serde(default)]
    response_id: Option<String>,
    #[serde(default)]
    model_status: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CandidateWire {
    #[serde(default)]
    content: Option<ContentWire>,
    #[serde(default)]
    finish_reason: Option<String>,
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    safety_ratings: Option<Value>,
    #[serde(default)]
    citation_metadata: Option<Value>,
    #[serde(default)]
    grounding_attributions: Option<Value>,
    #[serde(default)]
    grounding_metadata: Option<Value>,
    #[serde(default)]
    url_context_metadata: Option<Value>,
    #[serde(default)]
    finish_message: Option<String>,
    #[serde(default)]
    token_count: Option<u64>,
    #[serde(default)]
    avg_logprobs: Option<f64>,
    #[serde(default)]
    logprobs_result: Option<Value>,
}

impl CandidateWire {
    fn metadata_value(&self) -> Value {
        let mut metadata = Map::new();
        if let Some(index) = self.index {
            metadata.insert("index".to_string(), Value::from(index));
        }
        if let Some(reason) = &self.finish_reason {
            metadata.insert("finishReason".to_string(), Value::String(reason.clone()));
        }
        for (key, value) in [
            ("safetyRatings", self.safety_ratings.as_ref()),
            ("citationMetadata", self.citation_metadata.as_ref()),
            (
                "groundingAttributions",
                self.grounding_attributions.as_ref(),
            ),
            ("groundingMetadata", self.grounding_metadata.as_ref()),
            ("urlContextMetadata", self.url_context_metadata.as_ref()),
            ("logprobsResult", self.logprobs_result.as_ref()),
        ] {
            if let Some(value) = value {
                metadata.insert(key.to_string(), value.clone());
            }
        }
        if let Some(message) = &self.finish_message {
            metadata.insert("finishMessage".to_string(), Value::String(message.clone()));
        }
        if let Some(count) = self.token_count {
            metadata.insert("tokenCount".to_string(), Value::from(count));
        }
        if let Some(logprobs) = self.avg_logprobs {
            metadata.insert("avgLogprobs".to_string(), Value::from(logprobs));
        }
        Value::Object(metadata)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct UsageMetadataWire {
    #[serde(default)]
    pub(crate) prompt_token_count: Option<u64>,
    #[serde(default)]
    pub(crate) candidates_token_count: Option<u64>,
    #[serde(default)]
    pub(crate) total_token_count: Option<u64>,
    #[serde(default)]
    pub(crate) thoughts_token_count: Option<u64>,
    #[serde(default)]
    pub(crate) tool_use_prompt_token_count: Option<u64>,
    #[serde(default)]
    pub(crate) cached_content_token_count: Option<u64>,
    #[serde(default)]
    pub(crate) prompt_tokens_details: Option<Vec<ModalityTokenCountWire>>,
    #[serde(default)]
    pub(crate) candidates_tokens_details: Option<Vec<ModalityTokenCountWire>>,
    #[serde(default)]
    pub(crate) cache_tokens_details: Option<Vec<ModalityTokenCountWire>>,
    #[serde(default)]
    pub(crate) tool_use_prompt_tokens_details: Option<Vec<ModalityTokenCountWire>>,
    #[serde(default)]
    pub(crate) service_tier: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ModalityTokenCountWire {
    pub(crate) modality: String,
    pub(crate) token_count: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{
        ApiModeId, MessagePart, PartialLanguageOutputBudget, PlatformId, ProtocolId, ProviderId,
        ReplayDomain, ReplayDomainId, StructuredOutputSpec, ToolSpec,
    };

    fn scope() -> ProviderScope {
        ProviderScope::new(ProviderId::new("google").unwrap())
            .with_platform(PlatformId::new("gemini-api").unwrap())
            .with_protocol(ProtocolId::new("gemini-generate-content").unwrap())
            .with_api_mode(ApiModeId::new("generate-content").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("google-gemini-api").unwrap(),
            ))
    }

    #[test]
    fn failed_response_keeps_evidence_beyond_partial_output_limits() {
        let scope = scope();
        let model = ModelId::new("future-model").unwrap();
        let budget = PartialLanguageOutputBudget::default();
        let chunk = "é".repeat(budget.max_item_bytes() / 3);
        let cases = [
            (0..=budget.max_items())
                .map(|index| json!({"text":"first", "thought":index % 2 == 1}))
                .collect::<Vec<_>>(),
            vec![json!({"text":chunk}); 2],
        ];
        for parts in cases {
            for tokens in [None, Some(0), Some(7)] {
                let body = json!({
                    "candidates":[{"content":{"role":"model", "parts":parts}, "finishReason":"MALFORMED_FUNCTION_CALL"}],
                    "usageMetadata":{"totalTokenCount":tokens},
                });
                let error =
                    decode_language_response(&serde_json::to_vec(&body).unwrap(), &scope, &model)
                        .unwrap()
                        .into_result()
                        .unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Provider);
                let partial = error.partial().unwrap();
                partial.validate().unwrap();
                assert_eq!(partial.usage().total_tokens_opt(), tokens);
                if parts.len() > 2 {
                    assert_eq!(partial.content().len(), budget.max_items());
                } else {
                    let text = partial.output_text().unwrap();
                    assert!(!text.is_empty() && text.len() < chunk.len() * 2);
                    assert!(chunk.starts_with(&text));
                }
            }
        }
    }

    #[test]
    fn native_controls_encode_one_tool_kind_per_entry_and_documented_enums() {
        use super::super::controls::{
            GenerateContentHarmBlockThreshold::*, GenerateContentHarmCategory::*,
        };
        use GenerateContentHostedTool::*;
        use GenerateContentMediaResolution::*;

        let request = LanguageRequest::new(vec![Message::user("hello")])
            .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()])
            .with_tool_choice(ToolChoice::Auto);
        let model = ModelId::new("future-id").unwrap();
        let config = GenerateContentLanguageConfig::new()
            .with_hosted_tools(vec![
                GenerateContentHostedTool::google_search(),
                CodeExecution {},
                UrlContext {},
                GoogleMaps {
                    enable_widget: Some(true),
                },
            ])
            .with_safety_settings(vec![
                GenerateContentSafetySetting::new(HateSpeech, BlockNone),
                GenerateContentSafetySetting::new(Harassment, BlockOnlyHigh),
                GenerateContentSafetySetting::new(SexuallyExplicit, BlockMediumAndAbove),
                GenerateContentSafetySetting::new(DangerousContent, BlockLowAndAbove),
                GenerateContentSafetySetting::new(CivicIntegrity, Off),
            ]);
        for (resolution, wire_value) in [
            (Low, "MEDIA_RESOLUTION_LOW"),
            (Medium, "MEDIA_RESOLUTION_MEDIUM"),
            (High, "MEDIA_RESOLUTION_HIGH"),
        ] {
            let body = encode_language_request(
                &request,
                &model,
                &scope(),
                &config.clone().with_media_resolution(resolution),
            )
            .unwrap();
            assert_eq!(
                body["tools"],
                json!([
                    {"functionDeclarations": [{"name": "lookup", "parametersJsonSchema": {"type": "object"}}]},
                    {"googleSearch": {}}, {"codeExecution": {}}, {"urlContext": {}}, {"googleMaps": {"enableWidget": true}}
                ])
            );
            assert_eq!(
                body["toolConfig"],
                json!({"includeServerSideToolInvocations": true, "functionCallingConfig": {"mode": "VALIDATED"}})
            );
            assert_eq!(
                body["safetySettings"],
                json!([
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_LOW_AND_ABOVE"},
                    {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "OFF"}
                ])
            );
            assert_eq!(body["generationConfig"]["mediaResolution"], wire_value);
        }
        assert_eq!(
            json!(GoogleMaps {
                enable_widget: None
            }),
            json!({"googleMaps": {}})
        );
        assert_eq!(
            serde_json::from_value::<GenerateContentHostedTool>(
                json!({"googleMaps":{"enableWidget":false}})
            )
            .unwrap(),
            GoogleMaps {
                enable_widget: Some(false)
            }
        );
    }

    #[test]
    fn rejects_tool_and_safety_duplicates_and_suppresses_all_tool_sources() {
        use super::super::controls::{
            GenerateContentHarmBlockThreshold::Off, GenerateContentHarmCategory::Harassment,
        };
        let model = ModelId::new("future-id").unwrap();
        let request = LanguageRequest::new(vec![Message::user("hello")]);
        let tool = GenerateContentHostedTool::GoogleMaps {
            enable_widget: Some(true),
        };
        let setting = GenerateContentSafetySetting::new(Harassment, Off);
        for config in [
            GenerateContentLanguageConfig::new().with_hosted_tools(vec![
                tool,
                GenerateContentHostedTool::GoogleMaps {
                    enable_widget: None,
                },
            ]),
            GenerateContentLanguageConfig::new().with_safety_settings(vec![setting, setting]),
        ] {
            assert_eq!(
                encode_language_request(&request, &model, &scope(), &config)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidInput
            );
        }

        let request = request
            .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()])
            .with_tool_choice(ToolChoice::Named {
                name: "unused-choice".to_owned(),
            });
        let config = GenerateContentLanguageConfig::new()
            .with_hosted_tools(vec![tool])
            .with_cached_content("cachedContents/contains-tools")
            .with_safety_settings(vec![setting])
            .with_tools_disabled(true);
        let body = encode_language_request(&request, &model, &scope(), &config).unwrap();
        assert_eq!(
            body,
            json!({
                "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                "safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"}],
            })
        );
    }

    #[test]
    fn caches_encode_by_reference_and_reject_competing_context() {
        let model = ModelId::new("future-id").unwrap();
        let request = LanguageRequest::new(vec![Message::user("hello")]);
        for name in [
            "cachedContents/demo",
            "projects/123456789012/locations/global/cachedContents/demo",
        ] {
            let config = GenerateContentLanguageConfig::new().with_cached_content(name);
            let body = encode_language_request(&request, &model, &scope(), &config).unwrap();
            assert_eq!(body["cachedContent"], name);
            let with_instruction = request.clone().with_system("override");
            let with_function = request.clone().with_tools([ToolSpec::new(
                "lookup",
                None,
                json!({"type": "object"}),
            )
            .unwrap()]);
            let with_choice = request.clone().with_tool_choice(ToolChoice::Auto);
            for conflict in [with_instruction, with_function, with_choice] {
                assert_eq!(
                    encode_language_request(&conflict, &model, &scope(), &config)
                        .unwrap_err()
                        .kind(),
                    ErrorKind::InvalidInput
                );
            }
            assert_eq!(
                encode_language_request(
                    &request,
                    &model,
                    &scope(),
                    &config.with_hosted_tools(vec![GenerateContentHostedTool::google_search()])
                )
                .unwrap_err()
                .kind(),
                ErrorKind::InvalidInput
            );
        }
        let config =
            GenerateContentLanguageConfig::new().with_cached_content("cachedContents/../invalid");
        assert_eq!(
            encode_language_request(&request, &model, &scope(), &config)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn grounding_projects_citable_web_and_maps_uris_and_retains_native_metadata() {
        let model = ModelId::new("future-id").unwrap();
        let mut chunks = vec![
            json!({"web": {"uri": "https://example.test/first", "title": "First"}}),
            json!({"web": {"uri": "https://example.test/first", "title": "Repeated"}}),
            json!({"web": null, "maps": {"uri": "https://example.test/map", "title": "Place", "placeId": "places/123"}}),
            json!({"maps": {"placeId": "places/456"}}),
            json!({"web": {"uri": "javascript:ignored"}}),
            json!({"web": {"uri": format!("https://example.test/{}", "a".repeat(MAX_GROUNDING_URI_BYTES))}}),
            json!({"web": {"uri": "https://example.test/missing-title"}}),
            json!({"web": {"uri": "https://example.test/long-title", "title": "t".repeat(MAX_METADATA_TEXT_BYTES + 1)}}),
        ];
        chunks.extend(
            (0..129)
                .map(|index| json!({ "web": {"uri": format!("https://example.test/{index}")} })),
        );
        let metadata = json!({"groundingChunks": chunks, "groundingSupports": [{"groundingChunkIndices": [0]}], "future": {"value": true}});
        let native = json!({"candidates": [{"content": {"parts": [{"text": "answer"}]}, "finishReason": "STOP", "groundingMetadata": metadata}]});
        let decoded =
            decode_language_response(native.to_string().as_bytes(), &scope(), &model).unwrap();
        let response = decoded.portable().unwrap();
        let citations = response
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::Citation(citation) => Some(citation),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(citations.len(), 133);
        assert_eq!(citations[0].title.as_deref(), Some("First"));
        assert_eq!(
            citations[0].url.as_deref(),
            Some("https://example.test/first")
        );
        assert_eq!(citations[0].source_id, "gemini-grounding-web-0");
        assert_eq!(citations[1].source_id, "gemini-grounding-maps-2");
        assert_eq!(citations[1].url(), Some("https://example.test/map"));
        assert_eq!(citations[1].title.as_deref(), Some("Place"));
        assert_eq!(
            citations[2].url(),
            Some("https://example.test/missing-title")
        );
        assert_eq!(citations[3].url(), Some("https://example.test/long-title"));
        assert!(citations[2].title.is_none() && citations[3].title.is_none());
        assert_eq!(
            response.provider_metadata()["google.generate_content.candidate"]["groundingMetadata"],
            metadata
        );

        let oversized = json!({"candidates": [{"finishReason": "STOP", "groundingMetadata": {"future": "a".repeat(MAX_PROVIDER_METADATA_BYTES)}}]});
        assert_eq!(
            decode_language_response(oversized.to_string().as_bytes(), &scope(), &model)
                .unwrap_err()
                .kind(),
            ErrorKind::ResponseLimit
        );
    }

    #[test]
    fn usage_keeps_candidate_and_thought_output_separate() {
        use siumai_core::UsageValue;

        let model = ModelId::new("gemini-3.6-flash").unwrap();
        for (cached, no_cache) in [(Some(4), UsageValue::Known(6)), (None, UsageValue::Unknown)] {
            let body = serde_json::to_vec(&json!({
                "candidates": [{
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": "result"}]},
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "cachedContentTokenCount": cached,
                    "candidatesTokenCount": 20,
                    "thoughtsTokenCount": 7
                }
            }))
            .unwrap();
            let decoded = decode_language_response(&body, &scope(), &model).unwrap();
            let usage = decoded.portable().unwrap().usage();
            assert_eq!(usage.no_cache_input_tokens(), no_cache);
            assert_eq!(usage.text_output_tokens(), UsageValue::Known(20));
            assert_eq!(usage.reasoning_tokens, UsageValue::Known(7));
        }
    }

    #[test]
    fn thinking_options_merge_include_thoughts_with_unified_reasoning() {
        use siumai_core::ReasoningEffort;

        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let mut request = LanguageRequest::new(vec![Message::user("hello")]);
        let thinking = GenerateContentThinkingConfig::new().with_include_thoughts(true);
        let config = GenerateContentLanguageConfig::new().with_thinking(thinking);
        for (effort, expected) in [
            (
                ReasoningEffort::High,
                json!({"includeThoughts": true, "thinkingLevel": "HIGH"}),
            ),
            (
                ReasoningEffort::None,
                json!({"includeThoughts": true, "thinkingBudget": 0}),
            ),
        ] {
            request.generation.reasoning = Some(effort);
            let body = encode_language_request(&request, &model, &scope(), &config).unwrap();
            assert_eq!(body["generationConfig"]["thinkingConfig"], expected);
        }
        for conflict in [
            thinking.with_budget(1024),
            thinking.with_level(GenerateContentThinkingLevel::Low),
        ] {
            let error = encode_language_request(
                &request,
                &model,
                &scope(),
                &GenerateContentLanguageConfig::new().with_thinking(conflict),
            )
            .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Configuration);
        }
    }

    #[test]
    fn request_preserves_instruction_order_and_uses_current_response_format() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let tool = ToolSpec::new(
            "lookup",
            Some("Lookup a value".to_string()),
            json!({"type": "object", "properties": {"key": {"type": "string"}}}),
        )
        .unwrap();
        let user = Message::user_parts([
            MessagePart::text("lookup x"),
            MessagePart::new(ContentPart::Media(MediaPart {
                media_type: "image/png".to_string(),
                data: MediaData::Bytes(vec![1, 2, 3].into()),
                name: None,
            })),
        ])
        .unwrap();
        let mut request = LanguageRequest::new(vec![
            Message::system("policy-a"),
            Message::developer("policy-b"),
            user,
        ]);
        request.generation.max_output_tokens = Some(128);
        request.generation.temperature = Some(0.7);
        request.generation.top_p = Some(0.9);
        request.generation.stop_sequences = vec!["END".to_string()];
        request.generation.seed = Some(7);
        request.tools.push(tool);
        request.tool_choice = Some(ToolChoice::Named {
            name: "lookup".to_string(),
        });
        request.structured_output = Some(StructuredOutputSpec {
            name: "answer".to_string(),
            description: None,
            schema: json!({"type": "object"}),
            strict: true,
        });

        let body = encode_language_request(
            &request,
            &model,
            &scope(),
            &GenerateContentLanguageConfig::default(),
        )
        .unwrap();

        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "policy-a");
        assert_eq!(body["systemInstruction"]["parts"][1]["text"], "policy-b");
        assert_eq!(
            body["generationConfig"]["responseFormat"]["text"]["mimeType"],
            "APPLICATION_JSON"
        );
        assert!(body["generationConfig"].get("responseMimeType").is_none());
        assert_eq!(
            body["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
            "lookup"
        );
    }

    #[test]
    fn direct_response_preserves_synthetic_call_identity_and_raw_replay() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let body = serde_json::to_vec(&json!({
            "responseId": "response-1",
            "modelVersion": model.as_str(),
            "candidates": [{
                "index": 0,
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "reason", "thought": true, "thoughtSignature": "signed"},
                        {"functionCall": {"name": "lookup", "args": {"key": "x"}}}
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 4,
                "candidatesTokenCount": 2,
                "totalTokenCount": 6,
                "cachedContentTokenCount": 3
            }
        }))
        .unwrap();

        let decoded = decode_language_response(&body, &scope(), &model).unwrap();
        let response = decoded.portable().unwrap();
        assert_eq!(
            response.usage().cache_read_tokens,
            siumai_core::UsageValue::Known(3)
        );
        let call = response
            .content()
            .iter()
            .find_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call),
                _ => None,
            })
            .unwrap();
        assert_eq!(call.id(), "gemini-call:10:response-1:0:1");
        let opaque = response
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::ProviderOpaque(item) if item.data().get("functionCall").is_some() => {
                    Some(item)
                }
                _ => None,
            })
            .next()
            .unwrap();
        assert!(opaque.item_id().is_none());
        assert!(opaque.data()["functionCall"].get("id").is_none());
        assert_eq!(opaque.relations()[0].target_id(), call.id());

        let history = response.project_assistant_history().into_message().unwrap();
        let replay = LanguageRequest::new(vec![history, Message::user("continue")]);
        let encoded = encode_language_request(
            &replay,
            &model,
            &scope(),
            &GenerateContentLanguageConfig::default(),
        )
        .unwrap();
        assert!(
            encoded["contents"][0]["parts"][1]["functionCall"]
                .get("id")
                .is_none()
        );
    }

    #[test]
    fn parallel_tool_results_follow_call_order_and_preserve_optional_native_ids() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        for native_ids in [
            [None, None],
            [Some("native-first"), Some("native-second")],
            [None, Some("native-second")],
        ] {
            let mut calls = [
                json!({"functionCall": {"name": "lookup", "args": {"key": "first"}}, "thoughtSignature": "c2ln"}),
                json!({"functionCall": {"name": "lookup", "args": {"key": "second"}}}),
            ];
            for (part, id) in calls.iter_mut().zip(native_ids) {
                if let Some(id) = id {
                    part["functionCall"]["id"] = json!(id);
                }
            }
            let native = json!({
                "responseId": "parallel-calls",
                "candidates": [{
                    "content": {"role": "model", "parts": calls},
                    "finishReason": "STOP"
                }]
            });
            let response =
                decode_language_response(native.to_string().as_bytes(), &scope(), &model)
                    .unwrap()
                    .into_result()
                    .unwrap();
            let calls_in_response = response
                .content()
                .iter()
                .filter_map(|part| match part {
                    ContentPart::ToolCall(call) => Some(call),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(calls_in_response.len(), 2);
            assert_ne!(calls_in_response[0].id(), calls_in_response[1].id());

            let mut turns = vec![
                Message::user("look up both keys"),
                response.project_assistant_history().into_message().unwrap(),
            ];
            turns.extend(calls_in_response.iter().rev().map(|call| {
                Message::tool_result(ToolResult {
                    call_id: call.id().to_owned(),
                    name: call.name().to_owned(),
                    outcome: ToolOutcome::Success {
                        value: call.arguments().clone(),
                    },
                })
            }));
            turns.push(Message::user("summarize"));
            let encoded = encode_language_request(
                &LanguageRequest::new(turns),
                &model,
                &scope(),
                &GenerateContentLanguageConfig::new(),
            )
            .unwrap();
            let contents = encoded["contents"].as_array().unwrap();
            assert_eq!(contents.len(), 4);
            assert_eq!(contents[1], native["candidates"][0]["content"]);
            assert_eq!(contents[2]["role"], "user");
            let responses = contents[2]["parts"].as_array().unwrap();
            assert_eq!(responses.len(), 2);
            for ((part, key), native_id) in
                responses.iter().zip(["first", "second"]).zip(native_ids)
            {
                let mut expected = json!({"name": "lookup", "response": {"key": key}});
                if let Some(id) = native_id {
                    expected["id"] = json!(id);
                }
                assert_eq!(part["functionResponse"], expected);
            }
            assert_eq!(contents[3]["parts"], json!([{"text": "summarize"}]));
        }
    }

    #[test]
    fn portable_tool_call_ids_are_local_and_results_must_match_the_call() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let assistant = Message::assistant_parts([ContentPart::ToolCall(
            ToolCall::local("local-id", "lookup", json!({})).unwrap(),
        )])
        .unwrap();
        let result = |id: &str, name: &str| {
            Message::tool_result(ToolResult {
                call_id: id.to_owned(),
                name: name.to_owned(),
                outcome: ToolOutcome::Success { value: json!(42) },
            })
        };
        let encode = |messages| {
            encode_language_request(
                &LanguageRequest::new(messages),
                &model,
                &scope(),
                &GenerateContentLanguageConfig::new(),
            )
        };
        let body = encode(vec![assistant.clone(), result("local-id", "lookup")]).unwrap();
        assert!(
            body["contents"][0]["parts"][0]["functionCall"]
                .get("id")
                .is_none()
        );
        assert!(
            body["contents"][1]["parts"][0]["functionResponse"]
                .get("id")
                .is_none()
        );
        for invalid in [result("unmatched", "lookup"), result("local-id", "other")] {
            assert_eq!(
                encode(vec![assistant.clone(), invalid]).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            encode(vec![
                assistant,
                result("local-id", "lookup"),
                result("local-id", "lookup")
            ])
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn signed_gemini_parts_are_never_merged_with_adjacent_parts() {
        let parts = normalize_response_parts(vec![
            json!({"text": "signed", "thoughtSignature": "sig-1"}),
            json!({"text": "unsigned"}),
            json!({"text": "signed-2", "thoughtSignature": "sig-2"}),
        ])
        .unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0]["thoughtSignature"], "sig-1");
        assert_eq!(parts[1]["text"], "unsigned");
        assert_eq!(parts[2]["thoughtSignature"], "sig-2");
    }

    #[test]
    fn synthetic_call_ids_are_response_scoped_and_fail_without_response_identity() {
        let first = synthetic_call_id(Some("response-a"), 0, 0).unwrap();
        let second = synthetic_call_id(Some("response-b"), 0, 0).unwrap();
        assert_ne!(first, second);
        assert_eq!(first, "gemini-call:10:response-a:0:0");
        assert!(matches!(
            synthetic_call_id(None, 0, 0),
            Err(error) if error.kind() == ErrorKind::ProtocolViolation
        ));
    }

    #[test]
    fn tool_results_use_explicit_object_envelopes() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let request = LanguageRequest::new(vec![Message::tool_result(ToolResult {
            call_id: "call-1".to_string(),
            name: "lookup".to_string(),
            outcome: ToolOutcome::Success { value: json!(42) },
        })]);
        let body = encode_language_request(
            &request,
            &model,
            &scope(),
            &GenerateContentLanguageConfig::default(),
        )
        .unwrap();
        assert_eq!(
            body["contents"][0]["parts"][0]["functionResponse"],
            json!({"name": "lookup", "response": {"output": 42}})
        );
    }

    #[test]
    fn descriptions_are_optional_and_parameter_schemas_must_be_objects() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let schema = json!({
            "type": "object",
            "properties": {"key": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
            "additionalProperties": false,
        });
        let encode = |tool| {
            encode_language_request(
                &LanguageRequest::new(vec![Message::user("lookup x")]).with_tools([tool]),
                &model,
                &scope(),
                &GenerateContentLanguageConfig::new(),
            )
        };
        for description in [None, Some(String::new()), Some("  ".to_owned())] {
            let tool = ToolSpec::new("lookup", description, schema.clone()).unwrap();
            assert_eq!(
                encode(tool).unwrap()["tools"],
                json!([{
                    "functionDeclarations": [{"name": "lookup", "parametersJsonSchema": schema}]
                }])
            );
        }
        assert!(ToolSpec::new("invalid name", None, schema).is_err());
        let invalid = ToolSpec::new("lookup", None, json!(true)).unwrap();
        assert_eq!(encode(invalid).unwrap_err().kind(), ErrorKind::Unsupported);
    }

    #[test]
    fn blocked_prompt_is_a_typed_incomplete_response() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let body = serde_json::to_vec(&json!({
            "responseId": "blocked-1",
            "modelVersion": model.as_str(),
            "promptFeedback": {"blockReason": "SAFETY", "safetyRatings": []},
            "usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3}
        }))
        .unwrap();
        let response = decode_language_response(&body, &scope(), &model)
            .unwrap()
            .into_result()
            .unwrap();
        assert_eq!(
            response.termination(),
            &LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter)
        );
    }

    #[test]
    fn dollar_ref_collision_thought_signature_sentinel_generation_controls_and_parts_encode() {
        let model = ModelId::new("gemini-helium").unwrap();
        let mut request = LanguageRequest::new(vec![
            Message::user("Inspect schema"),
            Message::new(
                MessageRole::Assistant,
                [ContentPart::ToolCall(
                    ToolCall::local("call-cross-1", "read_schema", json!({"id": 1})).unwrap(),
                )],
            ),
            Message::new(
                MessageRole::Tool,
                [ContentPart::ToolResult(ToolResult {
                    call_id: "call-cross-1".to_string(),
                    name: "read_schema".to_string(),
                    outcome: ToolOutcome::Success {
                        value: json!({
                            "schema": {"$ref": "#/definitions/User"}
                        }),
                    },
                })],
            ),
            Message::new(
                MessageRole::Assistant,
                [ContentPart::ToolCall(
                    ToolCall::local("call-parts-1", "screenshot", json!({})).unwrap(),
                )],
            ),
            Message::new(
                MessageRole::Tool,
                [ContentPart::ToolResult(ToolResult {
                    call_id: "call-parts-1".to_string(),
                    name: "screenshot".to_string(),
                    outcome: ToolOutcome::Parts {
                        parts: vec![
                            ToolResultPart::text("captured"),
                            ToolResultPart::media(MediaPart::bytes("image/png", vec![9, 8, 7])),
                        ],
                    },
                })],
            ),
        ]);
        request.generation.top_k = Some(40);
        request.generation.presence_penalty = Some(0.25);
        request.generation.frequency_penalty = Some(0.5);

        let body = encode_language_request(
            &request,
            &model,
            &scope(),
            &GenerateContentLanguageConfig::new(),
        )
        .unwrap();

        assert_eq!(body["generationConfig"]["topK"], 40);
        assert_eq!(body["generationConfig"]["presencePenalty"], 0.25);
        assert_eq!(body["generationConfig"]["frequencyPenalty"], 0.5);

        // Portable tool call without native opaque thoughtSignature injects sentinel.
        assert_eq!(
            body["contents"][1]["parts"][0]["thoughtSignature"],
            "skip_thought_signature_validator"
        );

        // Tool output object containing nested `$ref` is serialized into `output` string.
        let wrapped = body["contents"][2]["parts"][0]["functionResponse"]["response"]["output"]
            .as_str()
            .expect("expected string-wrapped JSON output");
        assert_eq!(
            serde_json::from_str::<Value>(wrapped).unwrap(),
            json!({"schema": {"$ref": "#/definitions/User"}})
        );

        // Multimodal ToolOutcome::Parts emits response + parts[].
        let mm = &body["contents"][4]["parts"][0]["functionResponse"];
        assert_eq!(mm["name"], "screenshot");
        assert_eq!(mm["response"], json!({"output": "captured"}));
        assert_eq!(
            mm["parts"],
            json!([{"inlineData": {"mimeType": "image/png", "data": "CQgH"}}])
        );
    }
}
