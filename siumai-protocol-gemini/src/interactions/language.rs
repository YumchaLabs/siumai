use std::collections::{BTreeMap, BTreeSet};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    Citation, ContentPart, DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT, DEFAULT_OPAQUE_ITEM_LIMIT, Error,
    ErrorKind, LanguageCompletionReason, LanguageIncompleteReason, LanguageRequest,
    LanguageResponse, LanguageTermination, MediaData, MediaPart, Message, MessageRole, ModelId,
    OpaqueProviderItem, ProviderItemRelation, ProviderProvenance, ProviderScope, ToolCall,
    ToolChoice, ToolOutcome, ToolResult, Usage, Warning, WarningKind,
};

use crate::partial_output;

use super::controls::{
    InteractionHostedTool, InteractionServiceTier, InteractionVideoProcessing,
    validate_hosted_tools,
};

/// Stable Gemini Interactions create target relative to the official API origin.
pub const STABLE_V1_LANGUAGE_TARGET: &str = "v1/interactions";

/// Provider-native replay kind used for one Gemini Interactions step.
pub const INTERACTIONS_STEP_KIND: &str = "google.interactions.step";
/// Provider-native replay kind used for one non-portable model-output content block.
pub const INTERACTIONS_CONTENT_KIND: &str = "google.interactions.content";

const MAX_RESPONSE_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_MEDIA_BYTES: usize = 32 * 1024 * 1024;
const MAX_MEDIA_ENCODED_BYTES: usize = (MAX_MEDIA_BYTES / 3 + 1) * 4;
const MAX_STEPS: usize = 256;
const MAX_CONTENT_PARTS_PER_STEP: usize = 256;
const MAX_RESPONSE_ID_BYTES: usize = 4 * 1024;
const MAX_METADATA_TEXT_BYTES: usize = 4 * 1024;
const MAX_MCP_SERVER_NAME_BYTES: usize = 256;
const MAX_MODALITY_ENTRIES: usize = 32;
const MAX_MODALITY_BYTES: usize = 64;
const MAX_CITATION_TEXT_BYTES: usize = 4 * 1024;
const MAX_CITATION_URL_BYTES: usize = 8 * 1024;

/// Whether the Interactions service may retain the request and response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum InteractionStorage {
    #[default]
    Disabled,
    Enabled,
}

impl InteractionStorage {
    const fn as_bool(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Thinking depth accepted by the stable Interactions generation config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InteractionThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
    #[serde(rename = "xhigh")]
    XHigh,
}

impl InteractionThinkingLevel {
    const fn as_wire(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

/// Whether stable Interactions returns provider thought summaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InteractionThinkingSummaries {
    Auto,
    None,
}

impl InteractionThinkingSummaries {
    const fn as_wire(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
        }
    }
}

/// Checked protocol-level settings for one portable language request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InteractionLanguageConfig {
    storage: InteractionStorage,
    previous_interaction_id: Option<String>,
    background: Option<bool>,
    thinking_level: Option<InteractionThinkingLevel>,
    thinking_summaries: Option<InteractionThinkingSummaries>,
    service_tier: Option<InteractionServiceTier>,
}

impl Default for InteractionLanguageConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl InteractionLanguageConfig {
    pub const fn new() -> Self {
        Self {
            storage: InteractionStorage::Disabled,
            previous_interaction_id: None,
            background: None,
            thinking_level: None,
            thinking_summaries: None,
            service_tier: None,
        }
    }

    pub const fn with_storage(mut self, storage: InteractionStorage) -> Self {
        self.storage = storage;
        self
    }

    pub fn with_previous_interaction_id(
        mut self,
        interaction_id: impl Into<String>,
    ) -> Result<Self, Error> {
        let interaction_id = interaction_id.into();
        if !valid_interaction_id(&interaction_id) {
            return Err(Error::invalid_input(
                "Gemini Interactions previous_interaction_id must be non-empty and bounded",
            ));
        }
        self.previous_interaction_id = Some(interaction_id);
        Ok(self)
    }

    pub const fn with_background(mut self, background: bool) -> Self {
        self.background = Some(background);
        self
    }

    pub const fn with_thinking_level(mut self, level: InteractionThinkingLevel) -> Self {
        self.thinking_level = Some(level);
        self
    }

    pub const fn with_thinking_summaries(
        mut self,
        summaries: InteractionThinkingSummaries,
    ) -> Self {
        self.thinking_summaries = Some(summaries);
        self
    }

    pub const fn storage(&self) -> InteractionStorage {
        self.storage
    }

    pub fn previous_interaction_id(&self) -> Option<&str> {
        self.previous_interaction_id.as_deref()
    }

    pub const fn background(&self) -> Option<bool> {
        self.background
    }

    pub const fn with_service_tier(mut self, tier: InteractionServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    pub const fn thinking_level(&self) -> Option<InteractionThinkingLevel> {
        self.thinking_level
    }

    pub const fn thinking_summaries(&self) -> Option<InteractionThinkingSummaries> {
        self.thinking_summaries
    }
}

/// Lossless direct Interactions resource plus its portable terminal projection.
pub struct DecodedInteraction {
    native: Value,
    status: InteractionStatus,
    portable: Result<LanguageResponse, Error>,
}

impl std::fmt::Debug for DecodedInteraction {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DecodedInteraction")
            .field("native", &"<redacted>")
            .field("status", &self.status)
            .field("portable_is_ok", &self.portable.is_ok())
            .finish_non_exhaustive()
    }
}

impl DecodedInteraction {
    pub fn native(&self) -> &Value {
        &self.native
    }

    /// Return the provider-assigned interaction identifier when storage returned one.
    pub fn id(&self) -> Option<&str> {
        self.native.get("id").and_then(Value::as_str)
    }

    /// Return the provider lifecycle status without requiring a terminal projection.
    pub const fn status(&self) -> InteractionStatus {
        self.status
    }

    /// Whether the native resource has reached a terminal lifecycle state.
    pub const fn is_terminal(&self) -> bool {
        self.status.is_terminal()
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

/// Encode one stable v1 Interactions language request.
pub fn encode_language_request(
    request: &LanguageRequest,
    model: &ModelId,
    scope: &ProviderScope,
    config: &InteractionLanguageConfig,
    stream: bool,
) -> Result<Value, Error> {
    encode_language_request_with_tools(request, model, scope, config, &[], stream)
}

/// Encode a stable v1 Interactions language request with provider-executed tools.
pub fn encode_language_request_with_tools(
    request: &LanguageRequest,
    model: &ModelId,
    scope: &ProviderScope,
    config: &InteractionLanguageConfig,
    hosted_tools: &[InteractionHostedTool],
    stream: bool,
) -> Result<Value, Error> {
    request.validate().map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "Gemini Interactions language request is invalid",
        )
        .with_source(source)
    })?;

    if request.generation.temperature.is_some() || request.generation.top_p.is_some() {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "stable Gemini Interactions does not expose portable temperature or top-p fields",
        ));
    }

    let (system_instruction, input) = encode_messages(&request.messages, scope, model)?;
    if input.is_empty() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini Interactions requires at least one non-system input step",
        ));
    }

    let mut body = Map::new();
    body.insert(
        "model".to_string(),
        Value::String(model.as_str().to_string()),
    );
    body.insert("input".to_string(), Value::Array(input));
    body.insert("store".to_string(), Value::Bool(config.storage.as_bool()));
    if let Some(previous_interaction_id) = config.previous_interaction_id.as_deref() {
        body.insert(
            "previous_interaction_id".to_string(),
            Value::String(previous_interaction_id.to_string()),
        );
    }
    if let Some(background) = config.background {
        if background && !config.storage.as_bool() {
            return Err(Error::invalid_input(
                "Gemini Interactions background execution requires store=true",
            ));
        }
        body.insert("background".to_string(), Value::Bool(background));
    }
    if stream {
        body.insert("stream".to_string(), Value::Bool(true));
    }
    if let Some(tier) = config.service_tier {
        body.insert("service_tier".into(), json!(tier));
    }
    if let Some(system_instruction) = system_instruction {
        body.insert(
            "system_instruction".to_string(),
            Value::String(system_instruction),
        );
    }

    let generation_config = encode_generation_config(request, config)?;
    if !generation_config.is_empty() {
        body.insert(
            "generation_config".to_string(),
            Value::Object(generation_config),
        );
    }
    validate_hosted_tools(hosted_tools)?;
    let mut tools: Vec<_> = request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name(),
                "description": tool.description(),
                "parameters": tool.input_schema(),
            })
        })
        .collect();
    for tool in hosted_tools {
        tools.push(serde_json::to_value(tool).map_err(|source| {
            Error::invalid_input("Gemini Interactions hosted tool could not be encoded")
                .with_source(source)
        })?);
    }
    if !tools.is_empty() {
        body.insert("tools".to_string(), Value::Array(tools));
    }
    if let Some(structured) = &request.structured_output {
        if !structured.strict {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini Interactions cannot preserve non-strict structured-output semantics",
            ));
        }
        body.insert(
            "response_format".to_string(),
            json!({
                "type": "text",
                "mime_type": "application/json",
                "schema": structured.schema,
            }),
        );
    }

    Ok(Value::Object(body))
}

/// Decode one complete stable v1 Interactions language resource.
pub fn decode_language_response(
    body: &[u8],
    scope: &ProviderScope,
    requested_model: &ModelId,
) -> Result<DecodedInteraction, Error> {
    let (native, wire) = parse_interaction_resource(body)?;
    let status = wire.status;
    let portable = project_interaction(wire, scope, requested_model, [], None)?;
    Ok(DecodedInteraction {
        native,
        status,
        portable,
    })
}

/// Decode and validate a provider-native Interactions resource without
/// requiring it to be terminal or portable.
pub fn decode_interaction_resource(body: &[u8]) -> Result<Value, Error> {
    parse_interaction_resource(body).map(|(native, _)| native)
}

fn parse_interaction_resource(body: &[u8]) -> Result<(Value, InteractionWire), Error> {
    if body.len() > MAX_RESPONSE_BODY_BYTES {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini Interactions response exceeded the protocol body limit",
        ));
    }
    let native = serde_json::from_slice::<Value>(body).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "provider returned malformed Gemini Interactions JSON",
        )
        .with_source(source)
    })?;
    let wire = serde_json::from_value::<InteractionWire>(native.clone()).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "provider returned an invalid Gemini Interactions resource",
        )
        .with_source(source)
    })?;
    Ok((native, wire))
}

pub(crate) fn project_interaction<'step>(
    wire: InteractionWire,
    scope: &ProviderScope,
    requested_model: &ModelId,
    streamed_steps: impl IntoIterator<Item = &'step Value>,
    streamed_usage: Option<Usage>,
) -> Result<Result<LanguageResponse, Error>, Error> {
    if wire.steps.len() > MAX_STEPS {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini Interactions response exceeded the step limit",
        ));
    }
    let response_id = checked_optional_text(wire.id, MAX_RESPONSE_ID_BYTES, "interaction ID")?;
    let response_model = checked_optional_text(wire.model, MAX_METADATA_TEXT_BYTES, "model ID")?
        .map(ModelId::new)
        .transpose()
        .map_err(|source| {
            Error::new(
                ErrorKind::Protocol,
                "Gemini Interactions returned an invalid model identifier",
            )
            .with_source(source)
        })?
        .unwrap_or_else(|| requested_model.clone());
    let terminal = match terminal_mapping(wire.status, &wire.steps) {
        Ok(terminal) => terminal,
        Err(error) => return Ok(Err(error)),
    };
    let mut content = Vec::new();
    let mut warnings = Vec::new();
    for step in &wire.steps {
        project_step(step, scope, &response_model, &mut content, &mut warnings)?;
    }
    let mut streamed_steps = streamed_steps.into_iter().peekable();
    if streamed_steps.peek().is_some() {
        let mut streamed_content = Vec::new();
        let mut streamed_warnings = Vec::new();
        for step in streamed_steps {
            project_step(
                step,
                scope,
                &response_model,
                &mut streamed_content,
                &mut streamed_warnings,
            )?;
        }
        if wire.steps.is_empty() || streamed_content != content {
            return Err(Error::protocol_violation(
                "Gemini streamed steps disagree with the terminal interaction",
            ));
        }
    }
    let usage = match streamed_usage {
        Some(usage) => usage,
        None => decode_usage(wire.usage)?,
    };
    let mut provider = BTreeMap::new();
    if let Some(value) =
        checked_optional_text(wire.service_tier, MAX_METADATA_TEXT_BYTES, "service tier")?
    {
        provider.insert("google.service_tier".to_string(), Value::String(value));
    }
    if let Some(value) = checked_optional_text(wire.created, MAX_METADATA_TEXT_BYTES, "created")? {
        provider.insert("google.created".to_string(), Value::String(value));
    }
    if let Some(value) = checked_optional_text(wire.updated, MAX_METADATA_TEXT_BYTES, "updated")? {
        provider.insert("google.updated".to_string(), Value::String(value));
    }
    if let Some(response_id) = response_id.as_deref() {
        provider.insert(
            "google.interaction_id".to_string(),
            Value::String(response_id.to_string()),
        );
    }
    provider.insert(
        "google.interaction_status".to_string(),
        Value::String(wire.status.as_str().to_string()),
    );
    let termination = match terminal {
        InteractionTerminal::Success(termination) => termination,
        terminal => {
            let error = match terminal {
                InteractionTerminal::Failed => {
                    Error::new(ErrorKind::Provider, "Gemini interaction failed")
                }
                InteractionTerminal::Cancelled => {
                    Error::new(ErrorKind::Cancelled, "Gemini interaction was cancelled")
                }
                InteractionTerminal::Success(_) => unreachable!(),
            };
            return Ok(Err(
                error.with_optional_partial(partial_output(&content, &usage))
            ));
        }
    };
    let mut response = LanguageResponse::new(termination, content, usage)
        .map_err(|source| {
            Error::protocol_violation("invalid Gemini terminal response").with_source(source)
        })?
        .with_model(response_model)
        .with_warnings(warnings)
        .with_provider_metadata(provider);
    if let Some(response_id) = response_id {
        response = response.with_id(response_id);
    }
    Ok(Ok(response))
}

fn encode_generation_config(
    request: &LanguageRequest,
    config: &InteractionLanguageConfig,
) -> Result<Map<String, Value>, Error> {
    let mut generation = Map::new();
    if let Some(maximum) = request.generation.max_output_tokens {
        let maximum = u32::try_from(maximum).map_err(|_| {
            Error::new(
                ErrorKind::InvalidInput,
                "Gemini max output tokens exceeds the stable wire range",
            )
        })?;
        generation.insert("max_output_tokens".to_string(), Value::from(maximum));
    }
    if let Some(seed) = request.generation.seed {
        let seed = i32::try_from(seed).map_err(|_| {
            Error::new(
                ErrorKind::InvalidInput,
                "Gemini seed exceeds the stable Interactions wire range",
            )
        })?;
        generation.insert("seed".to_string(), Value::from(seed));
    }
    if !request.generation.stop_sequences.is_empty() {
        generation.insert(
            "stop_sequences".to_string(),
            serde_json::to_value(&request.generation.stop_sequences).map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "Gemini stop sequences could not be encoded",
                )
                .with_source(source)
            })?,
        );
    }
    if let Some(level) = config.thinking_level {
        generation.insert(
            "thinking_level".to_string(),
            Value::String(level.as_wire().to_string()),
        );
    } else if let Some(reasoning) = request.generation.reasoning {
        let level = match reasoning {
            siumai_core::ReasoningEffort::Minimal
            | siumai_core::ReasoningEffort::Low
            | siumai_core::ReasoningEffort::Medium
            | siumai_core::ReasoningEffort::High
            | siumai_core::ReasoningEffort::XHigh => reasoning.as_str(),
            _ => {
                return Err(Error::unsupported(
                    "Gemini Interactions supports minimal/low/medium/high/xhigh thinking levels only",
                ));
            }
        };
        generation.insert(
            "thinking_level".to_string(),
            Value::String(level.to_string()),
        );
    }
    if let Some(summaries) = config.thinking_summaries {
        generation.insert(
            "thinking_summaries".to_string(),
            Value::String(summaries.as_wire().to_string()),
        );
    }
    if let Some(choice) = &request.tool_choice {
        let value = match choice {
            ToolChoice::Auto => Value::String("auto".to_string()),
            ToolChoice::None => Value::String("none".to_string()),
            ToolChoice::Required => Value::String("any".to_string()),
            ToolChoice::Named { name } => json!({
                "allowed_tools": {
                    "mode": "any",
                    "tools": [name],
                }
            }),
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "Gemini Interactions does not support this portable tool choice",
                ));
            }
        };
        generation.insert("tool_choice".to_string(), value);
    }
    Ok(generation)
}

fn encode_messages(
    messages: &[Message],
    scope: &ProviderScope,
    model: &ModelId,
) -> Result<(Option<String>, Vec<Value>), Error> {
    let mut system = Vec::new();
    let mut steps = Vec::new();
    let mut mcp_replay = McpReplay::new(messages);
    let mut conversation_started = false;
    for message in messages {
        match message.role() {
            MessageRole::System => {
                if conversation_started {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "Gemini Interactions requires system instructions before conversation input",
                    ));
                }
                for part in message.content() {
                    let ContentPart::Text { text } = part.content() else {
                        return Err(Error::new(
                            ErrorKind::InvalidInput,
                            "Gemini system and developer messages support text only",
                        ));
                    };
                    system.push(text.clone());
                }
            }
            MessageRole::Developer => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "Gemini Interactions does not expose a distinct developer-message role",
                ));
            }
            MessageRole::User => {
                conversation_started = true;
                let mut content = Vec::new();
                for part in message.content() {
                    let processing = decode_video_processing(part.annotations())?;
                    match part.content() {
                        ContentPart::Text { text } => {
                            if processing.is_some() {
                                return Err(Error::invalid_input(
                                    "Gemini Interactions video processing annotation requires a video media part",
                                ));
                            }
                            content.push(json!({"type": "text", "text": text}));
                        }
                        ContentPart::Media(media) => {
                            content.push(encode_media_with_processing(media, processing)?)
                        }
                        _ => {
                            return Err(Error::new(
                                ErrorKind::InvalidInput,
                                "Gemini user messages contain an unsupported content part",
                            ));
                        }
                    }
                }
                if !content.is_empty() {
                    steps.push(json!({"type": "user_input", "content": content}));
                }
            }
            MessageRole::Assistant => {
                conversation_started = true;
                encode_assistant_message(message, scope, model, &mut steps, &mut mcp_replay)?;
            }
            MessageRole::Tool => {
                conversation_started = true;
                for part in message.content() {
                    let ContentPart::ToolResult(result) = part.content() else {
                        return Err(Error::new(
                            ErrorKind::InvalidInput,
                            "Gemini tool messages may contain tool results only",
                        ));
                    };
                    steps.push(encode_tool_result(result)?);
                }
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "Gemini Interactions does not support this message role",
                ));
            }
        }
    }
    let system = (!system.is_empty()).then(|| system.join("\n\n"));
    Ok((system, steps))
}

fn encode_assistant_message<'message>(
    message: &'message Message,
    scope: &ProviderScope,
    model: &ModelId,
    steps: &mut Vec<Value>,
    mcp_replay: &mut McpReplay<'message>,
) -> Result<(), Error> {
    let mut suppressed = BTreeSet::new();
    for (opaque_index, part) in message.content().iter().enumerate() {
        let ContentPart::ProviderOpaque(opaque) = part.content() else {
            continue;
        };
        validate_replay_item(opaque, scope, model)?;
        if opaque.kind() == INTERACTIONS_CONTENT_KIND {
            continue;
        }
        match step_type(opaque.data())? {
            "thought" => {
                let expected = thought_text(opaque.data())?;
                if let Some((index, _)) = message
                    .content()
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| *index != opaque_index && !suppressed.contains(index))
                    .find(|(_, candidate)| {
                        matches!(
                            candidate.content(),
                            ContentPart::Reasoning { text } if text == &expected
                        )
                    })
                {
                    suppressed.insert(index);
                }
            }
            "function_call" => {
                let native = function_call_fields(opaque.data())?;
                if let Some((index, call)) = message
                    .content()
                    .iter()
                    .enumerate()
                    .filter_map(|(index, candidate)| match candidate.content() {
                        ContentPart::ToolCall(call) if call.id() == native.id => {
                            Some((index, call))
                        }
                        _ => None,
                    })
                    .next()
                {
                    if call.name() != native.name || call.arguments() != native.arguments {
                        return Err(Error::new(
                            ErrorKind::InvalidInput,
                            "Gemini native function-call replay disagrees with its portable sibling",
                        ));
                    }
                    suppressed.insert(index);
                }
            }
            _ => {}
        }
    }

    let mut pending_model_output = Vec::new();
    let flush_model_output = |pending: &mut Vec<Value>, steps: &mut Vec<Value>| {
        if !pending.is_empty() {
            steps.push(json!({"type": "model_output", "content": std::mem::take(pending)}));
        }
    };
    for (index, part) in message.content().iter().enumerate() {
        if suppressed.contains(&index) {
            continue;
        }
        match part.content() {
            ContentPart::Text { text } => {
                pending_model_output.push(json!({"type": "text", "text": text}));
            }
            ContentPart::Media(media) => pending_model_output.push(encode_media(media)?),
            ContentPart::Reasoning { text } => {
                flush_model_output(&mut pending_model_output, steps);
                steps.push(json!({
                    "type": "thought",
                    "summary": [{"type": "text", "text": text}],
                }));
            }
            ContentPart::ToolCall(call) => {
                flush_model_output(&mut pending_model_output, steps);
                steps.push(json!({
                    "type": "function_call",
                    "id": call.id(),
                    "name": call.name(),
                    "arguments": call.arguments(),
                }));
            }
            ContentPart::ProviderOpaque(opaque) => {
                if opaque.kind() == INTERACTIONS_CONTENT_KIND {
                    pending_model_output.push(opaque.data().clone());
                } else {
                    flush_model_output(&mut pending_model_output, steps);
                    steps.push(mcp_replay.encode_step(opaque)?);
                }
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "Gemini assistant history contains an unsupported content part",
                ));
            }
        }
    }
    flush_model_output(&mut pending_model_output, steps);
    Ok(())
}

struct McpReplay<'message> {
    calls: BTreeMap<&'message str, &'message Value>,
    remaining_bytes: usize,
}

impl<'message> McpReplay<'message> {
    fn new(messages: &[Message]) -> Self {
        let replay_bytes: usize = messages
            .iter()
            .flat_map(Message::content)
            .filter_map(|part| match part.content() {
                ContentPart::ProviderOpaque(item) => Some(item.encoded_json_bytes()),
                _ => None,
            })
            .sum();
        Self {
            calls: BTreeMap::new(),
            remaining_bytes: DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT.saturating_sub(replay_bytes),
        }
    }

    fn encode_step(&mut self, item: &'message OpaqueProviderItem) -> Result<Value, Error> {
        let step = item.data();
        match step["type"].as_str() {
            Some("mcp_server_tool_call") => {
                mcp_server_name(step)?;
                if let Some(id) = step["id"].as_str().filter(|id| !id.is_empty())
                    && self
                        .calls
                        .insert(id, step)
                        .is_some_and(|prior| prior != step)
                {
                    return Err(Error::invalid_input(
                        "Gemini MCP replay contains conflicting calls with the same ID",
                    ));
                }
            }
            Some("mcp_server_tool_result") => {
                if mcp_server_name(step)?.is_none()
                    && let Some(call_id) = step["call_id"].as_str()
                    && let Some(&call) = self.calls.get(call_id)
                    && let Some(name) = mcp_server_name(call)?
                {
                    return self.backfill_server_name(item, name);
                }
            }
            _ => {}
        }
        Ok(step.clone())
    }

    fn backfill_server_name(
        &mut self,
        item: &OpaqueProviderItem,
        name: &str,
    ) -> Result<Value, Error> {
        let encoded_name = serde_json::to_string(name).map_err(|source| {
            Error::new(
                ErrorKind::Internal,
                "Gemini MCP server name could not be encoded",
            )
            .with_source(source)
        })?;
        let added_bytes = match item.data().get("server_name") {
            None => encoded_name.len() + r#","server_name":"#.len(),
            Some(Value::Null) => encoded_name.len().saturating_sub("null".len()),
            Some(_) => encoded_name.len() - r#""""#.len(),
        };
        if added_bytes > self.remaining_bytes
            || item.encoded_json_bytes() + added_bytes > DEFAULT_OPAQUE_ITEM_LIMIT
        {
            return Err(Error::invalid_input(
                "Gemini MCP server-name backfill exceeded the opaque replay budget",
            ));
        }
        self.remaining_bytes -= added_bytes;
        let mut step = item.data().clone();
        step["server_name"] = Value::String(name.to_owned());
        Ok(step)
    }
}

fn mcp_server_name(step: &Value) -> Result<Option<&str>, Error> {
    match step.get("server_name") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) if name.is_empty() => Ok(None),
        Some(Value::String(name)) if valid_bounded_text(name, MAX_MCP_SERVER_NAME_BYTES) => {
            Ok(Some(name))
        }
        _ => Err(Error::invalid_input(
            "Gemini MCP server_name must be a bounded string without control characters",
        )),
    }
}

fn validate_replay_item(
    item: &OpaqueProviderItem,
    scope: &ProviderScope,
    model: &ModelId,
) -> Result<(), Error> {
    if !matches!(
        item.kind(),
        INTERACTIONS_STEP_KIND | INTERACTIONS_CONTENT_KIND
    ) || !item.provenance().matches_replay_target(scope)
        || item.provenance().model() != model
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini provider-native replay item does not match the target scope and model",
        ));
    }
    Ok(())
}

fn decode_video_processing(
    annotations: &siumai_core::ContentAnnotations,
) -> Result<Option<InteractionVideoProcessing>, Error> {
    annotations
        .decode::<InteractionVideoProcessing>()
        .map_err(|source| {
            Error::new(
                ErrorKind::InvalidInput,
                "Gemini Interactions video processing annotation is invalid",
            )
            .with_source(source)
        })
}

fn encode_media(media: &MediaPart) -> Result<Value, Error> {
    encode_media_with_processing(media, None)
}

fn encode_media_with_processing(
    media: &MediaPart,
    processing: Option<InteractionVideoProcessing>,
) -> Result<Value, Error> {
    let top_level = media.media_type.split('/').next().unwrap_or_default();
    let kind = match (top_level, media.media_type.as_str()) {
        ("image", _) => "image",
        ("audio", _) => "audio",
        ("video", _) => "video",
        (_, "application/pdf" | "text/csv") => "document",
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "stable Gemini Interactions cannot encode this portable media type",
            ));
        }
    };
    if processing.is_some() && kind != "video" {
        return Err(Error::invalid_input(
            "Gemini Interactions video processing annotation requires a video media part",
        ));
    }
    let mut value = Map::new();
    value.insert("type".to_string(), Value::String(kind.to_string()));
    value.insert(
        "mime_type".to_string(),
        Value::String(media.media_type.clone()),
    );
    match &media.data {
        MediaData::Bytes(bytes) => {
            if bytes.is_empty() || bytes.len() > MAX_MEDIA_BYTES {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "Gemini media input violates the protocol byte limit",
                ));
            }
            value.insert(
                "data".to_string(),
                Value::String(base64::engine::general_purpose::STANDARD.encode(bytes)),
            );
        }
        MediaData::Url(uri) => {
            if !valid_bounded_text(uri, MAX_METADATA_TEXT_BYTES * 4) {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "Gemini media URI is invalid or too large",
                ));
            }
            value.insert("uri".to_string(), Value::String(uri.clone()));
        }
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini Interactions does not support this portable media carrier",
            ));
        }
    }
    if let Some(processing) = processing {
        value.insert("processing".to_string(), json!(processing.processing));
    }
    Ok(Value::Object(value))
}

fn encode_tool_result(result: &ToolResult) -> Result<Value, Error> {
    let (is_error, value) = match &result.outcome {
        ToolOutcome::Success { value } => (false, supported_tool_result(value)?),
        ToolOutcome::Denied { reason } => (true, Value::String(reason.clone())),
        ToolOutcome::ExecutionFailed { message, .. } => (true, Value::String(message.clone())),
        ToolOutcome::Cancelled { reason } => (true, Value::String(reason.clone())),
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini Interactions cannot encode this portable tool outcome",
            ));
        }
    };
    Ok(json!({
        "type": "function_result",
        "call_id": result.call_id,
        "name": result.name,
        "is_error": is_error,
        "result": value,
    }))
}

fn supported_tool_result(value: &Value) -> Result<Value, Error> {
    match value {
        Value::Object(_) | Value::String(_) => Ok(value.clone()),
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "Gemini Interactions tool results preserve only JSON objects or strings",
        )),
    }
}

pub(crate) fn project_step(
    step: &Value,
    scope: &ProviderScope,
    model: &ModelId,
    content: &mut Vec<ContentPart>,
    warnings: &mut Vec<Warning>,
) -> Result<(), Error> {
    match step_type(step)? {
        "model_output" => project_model_output(step, scope, model, content, warnings),
        "thought" => {
            let text = thought_text(step)?;
            if !text.is_empty() {
                content.push(ContentPart::Reasoning { text });
            }
            content.push(ContentPart::ProviderOpaque(opaque_step(
                step, scope, model,
            )?));
            Ok(())
        }
        "function_call" => {
            let fields = function_call_fields(step)?;
            if !fields.arguments.is_object() {
                return Err(Error::protocol_violation(
                    "Gemini function-call arguments must be a JSON object",
                ));
            }
            let call = ToolCall::local(fields.id, fields.name, fields.arguments.clone()).map_err(
                |source| {
                    Error::protocol_violation(
                        "Gemini returned an invalid caller-executed function call",
                    )
                    .with_source(source)
                },
            )?;
            content.push(ContentPart::ToolCall(call));
            content.push(ContentPart::ProviderOpaque(opaque_step(
                step, scope, model,
            )?));
            Ok(())
        }
        _ => {
            content.push(ContentPart::ProviderOpaque(opaque_step(
                step, scope, model,
            )?));
            Ok(())
        }
    }
}

fn project_model_output(
    step: &Value,
    scope: &ProviderScope,
    model: &ModelId,
    content: &mut Vec<ContentPart>,
    warnings: &mut Vec<Warning>,
) -> Result<(), Error> {
    let blocks = step
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::protocol_violation("Gemini model output omitted its content"))?;
    if blocks.len() > MAX_CONTENT_PARTS_PER_STEP {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini model output exceeded the content-part limit",
        ));
    }
    let mut annotation_count = 0;
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let text = block.get("text").and_then(Value::as_str).ok_or_else(|| {
                    Error::protocol_violation("Gemini text output omitted its text")
                })?;
                if !text.is_empty() {
                    content.push(ContentPart::text(text));
                }
                if let Some(annotations) = block.get("annotations") {
                    let annotations = annotations.as_array().ok_or_else(|| {
                        Error::protocol_violation("Gemini text annotations were not an array")
                    })?;
                    annotation_count += annotations.len();
                    if annotation_count > MAX_CONTENT_PARTS_PER_STEP {
                        return Err(Error::new(
                            ErrorKind::ResponseLimit,
                            "Gemini text annotations exceeded the content-part limit",
                        ));
                    }
                    for annotation in annotations {
                        if let Some(citation) = project_inline_citation(annotation, text)? {
                            content.push(ContentPart::Citation(citation));
                        }
                    }
                }
            }
            Some("image" | "audio" | "document") => {
                content.push(ContentPart::Media(decode_media(block)?));
            }
            Some(_) | None => {
                content.push(ContentPart::ProviderOpaque(opaque_content(
                    block, scope, model,
                )?));
                warnings.push(Warning::new(
                    WarningKind::UnsupportedOption,
                    "Gemini returned a non-portable model-output content block retained as provider-native replay data",
                ));
            }
        }
    }
    Ok(())
}

fn project_inline_citation(annotation: &Value, text: &str) -> Result<Option<Citation>, Error> {
    let kind = match annotation.get("type").and_then(Value::as_str) {
        Some(kind @ ("url_citation" | "place_citation")) => kind,
        _ => return Ok(None),
    };
    let url = annotation.get("url").or_else(|| annotation.get("maps_uri"));
    let url = match url {
        Some(Value::String(url)) if valid_http_url(url) => Some(url.clone()),
        None | Some(Value::Null) if kind == "place_citation" => None,
        _ => {
            return Err(Error::protocol_violation(
                "Gemini text citation has an invalid URL",
            ));
        }
    };
    let title = annotation
        .get("title")
        .or_else(|| annotation.get("place_name"))
        .or_else(|| annotation.get("name"))
        .and_then(Value::as_str)
        .filter(|title| valid_bounded_text(title, MAX_CITATION_TEXT_BYTES))
        .map(str::to_owned);
    let offset = |field, alias| match annotation.get(field).or_else(|| annotation.get(alias)) {
        None | Some(Value::Null) => Ok(None),
        Some(offset) => offset
            .as_u64()
            .filter(|&offset| offset <= text.len() as u64)
            .map(Some)
            .ok_or_else(|| Error::protocol_violation("Gemini citation text offset is invalid")),
    };
    let start = offset("start_index", "start")?;
    let end = offset("end_index", "end")?;
    if start.zip(end).is_some_and(|(start, end)| start > end) {
        return Err(Error::protocol_violation(
            "Gemini citation text offsets are reversed",
        ));
    }
    let mut metadata = Map::new();
    metadata.insert("type".into(), Value::String(kind.to_owned()));
    let place_id = annotation
        .get("place_id")
        .and_then(Value::as_str)
        .filter(|id| valid_bounded_text(id, MAX_CITATION_TEXT_BYTES));
    if let Some(id) = place_id {
        metadata.insert("place_id".into(), Value::String(id.to_owned()));
    }
    Ok(Some(Citation {
        source_id: place_id.or(url.as_deref()).unwrap_or(kind).to_owned(),
        title,
        url,
        start,
        end,
        provider: BTreeMap::from([(
            "google.interactions.annotation".into(),
            Value::Object(metadata),
        )]),
    }))
}

fn valid_http_url(value: &str) -> bool {
    if !valid_bounded_text(value, MAX_CITATION_URL_BYTES)
        || value.chars().any(char::is_whitespace)
        || value.contains('\\')
    {
        return false;
    }
    let Some((scheme, rest)) = value.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("https") && !scheme.eq_ignore_ascii_case("http") {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let (host, port) = if let Some(ip) = authority.strip_prefix('[') {
        let Some((ip, tail)) = ip.split_once(']') else {
            return false;
        };
        if ip.parse::<std::net::Ipv6Addr>().is_err() {
            return false;
        }
        match tail {
            "" => (ip, None),
            tail => match tail.strip_prefix(':') {
                Some(port) => (ip, Some(port)),
                None => return false,
            },
        }
    } else {
        let (host, port) = authority
            .split_once(':')
            .map_or((authority, None), |(host, port)| (host, Some(port)));
        if !host.trim_end_matches('.').split('.').all(|label| {
            !label.is_empty()
                && label
                    .chars()
                    .all(|character| character.is_alphanumeric() || character == '-')
        }) {
            return false;
        }
        (host, port)
    };
    !host.is_empty()
        && port.is_none_or(|port| {
            !port.is_empty()
                && port.bytes().all(|byte| byte.is_ascii_digit())
                && port.parse::<u16>().is_ok()
        })
}

fn decode_media(block: &Value) -> Result<MediaPart, Error> {
    let media_type = block
        .get("mime_type")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::protocol_violation("Gemini media output omitted its MIME type"))?;
    if !valid_bounded_text(media_type, 256) || !media_type.contains('/') {
        return Err(Error::protocol_violation(
            "Gemini returned an invalid media MIME type",
        ));
    }
    let data = match (
        block.get("data").and_then(Value::as_str),
        block.get("uri").and_then(Value::as_str),
    ) {
        (Some(encoded), _) => {
            if encoded.len() > MAX_MEDIA_ENCODED_BYTES {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Gemini inline media exceeded the encoded media limit",
                ));
            }
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|source| {
                    Error::protocol_violation("Gemini returned invalid base64 media")
                        .with_source(source)
                })?;
            if decoded.is_empty() || decoded.len() > MAX_MEDIA_BYTES {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Gemini inline media violated the decoded media limit",
                ));
            }
            MediaData::Bytes(decoded.into())
        }
        (None, Some(uri)) if valid_bounded_text(uri, MAX_METADATA_TEXT_BYTES * 4) => {
            MediaData::Url(uri.to_string())
        }
        _ => {
            return Err(Error::protocol_violation(
                "Gemini media output omitted valid data or URI",
            ));
        }
    };
    Ok(MediaPart {
        media_type: media_type.to_string(),
        data,
        name: None,
    })
}

pub(crate) fn opaque_step(
    step: &Value,
    scope: &ProviderScope,
    model: &ModelId,
) -> Result<OpaqueProviderItem, Error> {
    let provenance = ProviderProvenance::from_scope(scope, model.clone()).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "Gemini Interactions replay requires an explicit replay domain",
        )
        .with_source(source)
    })?;
    let mut builder = OpaqueProviderItem::builder(provenance, INTERACTIONS_STEP_KIND, step.clone());
    if let Some(id) = step
        .get("id")
        .or_else(|| step.get("call_id"))
        .and_then(Value::as_str)
    {
        builder = builder.item_id(id);
        if step.get("type").and_then(Value::as_str) == Some("function_call") {
            let relation = ProviderItemRelation::call(id).map_err(|source| {
                Error::protocol_violation("Gemini function-call relation is invalid")
                    .with_source(source)
            })?;
            builder = builder.relations([relation]);
        }
    }
    builder.build().map_err(|source| {
        Error::new(
            ErrorKind::ResponseLimit,
            "Gemini Interactions step exceeded the opaque replay limit",
        )
        .with_source(source)
    })
}

fn opaque_content(
    block: &Value,
    scope: &ProviderScope,
    model: &ModelId,
) -> Result<OpaqueProviderItem, Error> {
    let provenance = ProviderProvenance::from_scope(scope, model.clone()).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "Gemini Interactions replay requires an explicit replay domain",
        )
        .with_source(source)
    })?;
    OpaqueProviderItem::builder(provenance, INTERACTIONS_CONTENT_KIND, block.clone())
        .build()
        .map_err(|source| {
            Error::new(
                ErrorKind::ResponseLimit,
                "Gemini Interactions content exceeded the opaque replay limit",
            )
            .with_source(source)
        })
}

pub(crate) fn step_type(step: &Value) -> Result<&str, Error> {
    step.get("type")
        .and_then(Value::as_str)
        .filter(|value| valid_bounded_text(value, 128))
        .ok_or_else(|| Error::protocol_violation("Gemini Interactions step has an invalid type"))
}

pub(crate) fn thought_text(step: &Value) -> Result<String, Error> {
    let Some(summary) = step.get("summary") else {
        return Ok(String::new());
    };
    let summary = summary
        .as_array()
        .ok_or_else(|| Error::protocol_violation("Gemini thought summary must be an array"))?;
    if summary.len() > MAX_CONTENT_PARTS_PER_STEP {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini thought summary exceeded the content-part limit",
        ));
    }
    let mut texts = Vec::new();
    for item in summary {
        if item.get("type").and_then(Value::as_str) == Some("text") {
            let text = item.get("text").and_then(Value::as_str).ok_or_else(|| {
                Error::protocol_violation("Gemini thought text omitted its value")
            })?;
            texts.push(text);
        }
    }
    Ok(texts.join("\n"))
}

pub(crate) struct FunctionCallFields<'a> {
    pub(crate) id: &'a str,
    pub(crate) name: &'a str,
    pub(crate) arguments: &'a Value,
}

pub(crate) fn function_call_fields(step: &Value) -> Result<FunctionCallFields<'_>, Error> {
    let id = step
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::protocol_violation("Gemini function call omitted its ID"))?;
    let name = step
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::protocol_violation("Gemini function call omitted its name"))?;
    let arguments = step
        .get("arguments")
        .ok_or_else(|| Error::protocol_violation("Gemini function call omitted its arguments"))?;
    Ok(FunctionCallFields {
        id,
        name,
        arguments,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InteractionTerminal {
    Success(LanguageTermination),
    Failed,
    Cancelled,
}

pub(crate) fn terminal_mapping(
    status: InteractionStatus,
    steps: &[Value],
) -> Result<InteractionTerminal, Error> {
    let has_function_call = steps
        .iter()
        .any(|step| step.get("type").and_then(Value::as_str) == Some("function_call"));
    match status {
        InteractionStatus::Completed => Ok(InteractionTerminal::Success(
            LanguageTermination::Completed(if has_function_call {
                LanguageCompletionReason::ToolCalls
            } else {
                LanguageCompletionReason::Stop
            }),
        )),
        InteractionStatus::RequiresAction if has_function_call => Ok(InteractionTerminal::Success(
            LanguageTermination::Completed(LanguageCompletionReason::ToolCalls),
        )),
        InteractionStatus::RequiresAction => Err(Error::protocol_violation(
            "Gemini requires_action response omitted a caller-executed function call",
        )),
        InteractionStatus::Incomplete => Ok(InteractionTerminal::Success(
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(
                "provider_incomplete".to_string(),
            )),
        )),
        InteractionStatus::Failed => Ok(InteractionTerminal::Failed),
        InteractionStatus::Cancelled => Ok(InteractionTerminal::Cancelled),
        InteractionStatus::InProgress => Err(Error::protocol_violation(
            "Gemini returned a non-terminal interaction to a terminal call",
        )),
    }
}

pub(crate) fn decode_usage(wire: Option<InteractionUsageWire>) -> Result<Usage, Error> {
    let Some(wire) = wire else {
        return Ok(Usage::default());
    };
    let mut usage = wire.aggregate_usage();
    for (name, values) in [
        (
            "google.input_tokens_by_modality",
            wire.input_tokens_by_modality,
        ),
        (
            "google.output_tokens_by_modality",
            wire.output_tokens_by_modality,
        ),
        (
            "google.cached_tokens_by_modality",
            wire.cached_tokens_by_modality,
        ),
        (
            "google.tool_use_tokens_by_modality",
            wire.tool_use_tokens_by_modality,
        ),
    ] {
        if let Some(values) = values {
            if values.len() > MAX_MODALITY_ENTRIES
                || values.iter().any(|entry| {
                    !valid_bounded_text(&entry.modality, MAX_MODALITY_BYTES)
                        || !entry.modality.is_ascii()
                })
            {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Gemini usage modalities exceeded the protocol limit",
                ));
            }
            usage = usage.with_provider_value(
                name,
                serde_json::to_value(values).map_err(|source| {
                    Error::new(
                        ErrorKind::Internal,
                        "Gemini usage modalities could not be retained",
                    )
                    .with_source(source)
                })?,
            );
        }
    }
    Ok(usage)
}

fn checked_optional_text(
    value: Option<String>,
    maximum: usize,
    field: &'static str,
) -> Result<Option<String>, Error> {
    value
        .map(|value| {
            if valid_bounded_text(&value, maximum) {
                Ok(value)
            } else {
                let _ = field;
                Err(Error::protocol_violation(
                    "Gemini returned invalid bounded response metadata",
                ))
            }
        })
        .transpose()
}

pub(crate) fn valid_bounded_text(value: &str, maximum: usize) -> bool {
    !value.trim().is_empty() && value.len() <= maximum && !value.chars().any(char::is_control)
}

/// Validate an interaction identifier before using it in a resource path.
pub fn valid_interaction_id(value: &str) -> bool {
    valid_bounded_text(value, MAX_RESPONSE_ID_BYTES) && !matches!(value, "." | "..")
}

/// Lifecycle status returned by the Gemini Interactions API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InteractionStatus {
    InProgress,
    RequiresAction,
    Completed,
    Failed,
    Cancelled,
    Incomplete,
}

impl InteractionStatus {
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Cancelled | Self::Incomplete
        )
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::RequiresAction => "requires_action",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Incomplete => "incomplete",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct InteractionWire {
    #[serde(default)]
    pub(crate) id: Option<String>,
    pub(crate) status: InteractionStatus,
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) steps: Vec<Value>,
    #[serde(default)]
    pub(crate) usage: Option<InteractionUsageWire>,
    #[serde(default)]
    pub(crate) service_tier: Option<String>,
    #[serde(default)]
    pub(crate) created: Option<String>,
    #[serde(default)]
    pub(crate) updated: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct InteractionUsageWire {
    #[serde(default)]
    pub(crate) total_input_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) total_output_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) total_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) total_thought_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) total_cached_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) total_tool_use_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) input_tokens_by_modality: Option<Vec<ModalityTokensWire>>,
    #[serde(default)]
    pub(crate) output_tokens_by_modality: Option<Vec<ModalityTokensWire>>,
    #[serde(default)]
    pub(crate) cached_tokens_by_modality: Option<Vec<ModalityTokensWire>>,
    #[serde(default)]
    pub(crate) tool_use_tokens_by_modality: Option<Vec<ModalityTokensWire>>,
}

impl InteractionUsageWire {
    pub(super) fn aggregate_usage(&self) -> Usage {
        let text_output = match &self.output_tokens_by_modality {
            Some(details) => sum_modality(details, "text"),
            None => self.total_output_tokens,
        };
        Usage::default()
            .with_input_tokens(self.total_input_tokens)
            .with_no_cache_input_tokens(
                self.total_input_tokens
                    .zip(self.total_cached_tokens)
                    .and_then(|(input, cached)| input.checked_sub(cached)),
            )
            .with_output_tokens(self.total_output_tokens)
            // Interactions reports output and thought tokens as separate counts.
            .with_text_output_tokens(text_output)
            .with_total_tokens(self.total_tokens)
            .with_reasoning_tokens(self.total_thought_tokens)
            .with_cache_read_tokens(self.total_cached_tokens)
            .with_orchestration_tokens(self.total_tool_use_tokens)
            .with_audio_output_tokens(
                self.output_tokens_by_modality
                    .as_deref()
                    .and_then(|details| sum_modality(details, "audio")),
            )
    }
}

fn sum_modality(details: &[ModalityTokensWire], modality: &str) -> Option<u64> {
    details
        .iter()
        .filter(|entry| entry.modality.eq_ignore_ascii_case(modality))
        .try_fold(None::<u64>, |total, entry| {
            total.unwrap_or(0).checked_add(entry.tokens).map(Some)
        })
        .flatten()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ModalityTokensWire {
    pub(crate) modality: String,
    pub(crate) tokens: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{
        ApiModeId, PartialLanguageOutputBudget, PlatformId, ProtocolId, ProviderId, ReplayDomain,
        ReplayDomainId, ToolSpec, UsageValue,
    };

    fn scope() -> ProviderScope {
        ProviderScope::new(ProviderId::new("google").unwrap())
            .with_platform(PlatformId::new("gemini-api").unwrap())
            .with_protocol(ProtocolId::new("gemini-interactions").unwrap())
            .with_api_mode(ApiModeId::new("interactions").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("google-gemini-api").unwrap(),
            ))
    }

    #[test]
    fn failed_response_keeps_evidence_beyond_partial_output_limits() {
        let scope = scope();
        let model = ModelId::new("future-model").unwrap();
        let budget = PartialLanguageOutputBudget::default();
        let long_text = "é".repeat(budget.max_item_bytes() / 2 + 1);
        let cases = [
            vec![json!({"type":"text", "text":"first"}); budget.max_items() + 1],
            vec![json!({"type":"text", "text":long_text})],
        ];
        for content in cases {
            for tokens in [None, Some(0), Some(7)] {
                let body = json!({
                    "status":"failed",
                    "steps":[{"type":"model_output", "content":content}],
                    "usage":{"total_tokens":tokens},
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
                if content.len() > 1 {
                    assert_eq!(partial.content().len(), budget.max_items());
                } else {
                    let text = partial.output_text().unwrap();
                    assert!(!text.is_empty() && text.len() < long_text.len());
                    assert!(long_text.starts_with(&text));
                }
            }
        }
    }

    fn native_history(steps: impl IntoIterator<Item = Value>) -> Message {
        let scope = scope();
        let model = ModelId::new("future-model").unwrap();
        Message::assistant_parts(
            steps.into_iter().map(|step| {
                ContentPart::ProviderOpaque(opaque_step(&step, &scope, &model).unwrap())
            }),
        )
        .unwrap()
    }

    fn encode_history(request: &LanguageRequest) -> Result<Value, Error> {
        encode_language_request(
            request,
            &ModelId::new("future-model").unwrap(),
            &scope(),
            &InteractionLanguageConfig::default(),
            false,
        )
    }

    #[test]
    fn mcp_replay_only_backfills_from_prior_calls_in_message_order() {
        let call = json!({"type":"mcp_server_tool_call", "id":"call-1", "server_name":"tickets"});
        let result = json!({"type":"mcp_server_tool_result", "call_id":"call-1", "result":"ok"});
        let result_with = |name| {
            let mut step = result.clone();
            step["server_name"] = name;
            step
        };
        let request = LanguageRequest::new(vec![
            native_history([result.clone(), call.clone()]),
            Message::user("continue"),
            native_history([
                result.clone(),
                result_with(Value::Null),
                result_with(json!("")),
                result_with(json!("explicit-server")),
            ]),
        ]);
        let filled = result_with(json!("tickets"));
        let replay = encode_history(&request).unwrap();
        assert_eq!(
            replay["input"],
            json!([
                result, call, {"type":"user_input", "content":[{"type":"text", "text":"continue"}]},
                filled, filled, filled, result_with(json!("explicit-server")),
            ])
        );
    }

    #[test]
    fn mcp_replay_rejects_conflicting_call_ids_across_messages() {
        let request = LanguageRequest::new(vec![
            native_history([
                json!({"type":"mcp_server_tool_call", "id":"call-1", "server_name":"first"}),
            ]),
            native_history([
                json!({"type":"mcp_server_tool_call", "id":"call-1", "server_name":"second"}),
            ]),
            native_history([
                json!({"type":"mcp_server_tool_result", "call_id":"call-1", "result":"ok"}),
            ]),
        ]);
        let error = encode_history(&request).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.message().contains("conflicting calls"));
    }

    #[test]
    fn mcp_replay_rejects_invalid_server_names_before_backfilling() {
        for invalid in [
            json!("s".repeat(900 * 1024)),
            json!("server\nname"),
            json!(42),
        ] {
            let request = LanguageRequest::new(vec![native_history([
                json!({"type":"mcp_server_tool_call", "id":"call-1", "server_name":invalid}),
                json!({"type":"mcp_server_tool_result", "call_id":"call-1", "result":"ok"}),
            ])]);
            let error = encode_history(&request).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert!(error.message().contains("server_name"));
        }
    }

    #[test]
    fn mcp_replay_charges_backfill_to_item_and_collection_budgets() {
        let scope = scope();
        let model = ModelId::new("future-model").unwrap();
        let server_name = "s".repeat(MAX_MCP_SERVER_NAME_BYTES);
        let call = json!({"type":"mcp_server_tool_call", "id":"call-1", "server_name":server_name});
        let empty = json!({"type":"mcp_server_tool_result", "call_id":"call-1", "result":""});
        let base_bytes = opaque_step(&empty, &scope, &model)
            .unwrap()
            .encoded_json_bytes();
        let mut filled = empty.clone();
        filled["server_name"] = json!(server_name);
        let added_bytes = opaque_step(&filled, &scope, &model)
            .unwrap()
            .encoded_json_bytes()
            - base_bytes;
        for (result_bytes, copies) in [
            (DEFAULT_OPAQUE_ITEM_LIMIT, 1),
            (
                DEFAULT_OPAQUE_ITEM_LIMIT - added_bytes,
                DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT / DEFAULT_OPAQUE_ITEM_LIMIT,
            ),
        ] {
            let mut result = empty.clone();
            result["result"] = json!("x".repeat(result_bytes - base_bytes));
            let request = LanguageRequest::new(vec![native_history(
                std::iter::once(call.clone()).chain(std::iter::repeat_n(result, copies)),
            )]);
            request.validate().unwrap();
            let error = encode_history(&request).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert!(
                error
                    .message()
                    .contains("backfill exceeded the opaque replay budget")
            );
        }
    }

    #[test]
    fn request_uses_current_response_format_and_canonical_tool_arguments() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let tool = ToolSpec::new(
            "lookup",
            Some("Lookup a value".to_string()),
            json!({"type": "object", "properties": {"key": {"type": "string"}}}),
        )
        .unwrap();
        let mut request = LanguageRequest::new(vec![Message::user("lookup x")]);
        request.tools.push(tool);
        request.structured_output = Some(siumai_core::StructuredOutputSpec {
            name: "answer".to_string(),
            description: None,
            schema: json!({"type": "object"}),
            strict: true,
        });

        let body = encode_language_request(
            &request,
            &model,
            &scope(),
            &InteractionLanguageConfig::default(),
            false,
        )
        .unwrap();
        let value = body;

        assert_eq!(value["store"], false);
        assert_eq!(value["response_format"]["type"], "text");
        assert_eq!(value["response_format"]["mime_type"], "application/json");
        assert!(value.get("outputs").is_none());
        assert!(value.get("response_mime_type").is_none());
        assert!(value.get("response_modalities").is_none());
    }

    #[test]
    fn lossy_request_semantics_fail_before_wire_encoding() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let config = InteractionLanguageConfig::default();

        let developer = LanguageRequest::new(vec![Message::developer("policy")]);
        assert!(matches!(
            encode_language_request(&developer, &model, &scope(), &config, false),
            Err(error) if error.kind() == ErrorKind::Unsupported
        ));

        let late_system =
            LanguageRequest::new(vec![Message::user("hello"), Message::system("late policy")]);
        assert!(matches!(
            encode_language_request(&late_system, &model, &scope(), &config, false),
            Err(error) if error.kind() == ErrorKind::Unsupported
        ));

        let mut non_strict = LanguageRequest::new(vec![Message::user("json")]);
        non_strict.structured_output = Some(siumai_core::StructuredOutputSpec {
            name: "answer".to_string(),
            description: None,
            schema: json!({"type": "object"}),
            strict: false,
        });
        assert!(matches!(
            encode_language_request(&non_strict, &model, &scope(), &config, false),
            Err(error) if error.kind() == ErrorKind::Unsupported
        ));

        let scalar_result = LanguageRequest::new(vec![Message::tool_result(ToolResult {
            call_id: "call-1".to_string(),
            name: "lookup".to_string(),
            outcome: ToolOutcome::Success { value: json!(42) },
        })]);
        assert!(matches!(
            encode_language_request(&scalar_result, &model, &scope(), &config, false),
            Err(error) if error.kind() == ErrorKind::Unsupported
        ));
    }

    #[test]
    fn derived_usage_preserves_zero_and_unknown_counts() {
        for (wire, no_cache, output) in [
            (
                json!({"total_input_tokens": 4, "total_cached_tokens": 4, "total_output_tokens": 0}),
                UsageValue::Known(0),
                UsageValue::Known(0),
            ),
            (
                json!({"total_input_tokens": 4, "total_output_tokens": 2}),
                UsageValue::Unknown,
                UsageValue::Known(2),
            ),
            (
                json!({"total_input_tokens": 4, "total_cached_tokens": 5, "total_thought_tokens": 1}),
                UsageValue::Unknown,
                UsageValue::Unknown,
            ),
        ] {
            let usage = decode_usage(Some(serde_json::from_value(wire).unwrap())).unwrap();
            assert_eq!(usage.no_cache_input_tokens(), no_cache);
            assert_eq!(usage.text_output_tokens(), output);
        }
    }

    #[test]
    fn output_modalities_keep_text_and_audio_separate_from_the_total() {
        for (details, expected_text) in [
            (
                json!([{"modality":"text","tokens":0}, {"modality":"text","tokens":2}]),
                Some(2),
            ),
            (json!([{"modality":"text","tokens":0}]), Some(0)),
            (json!([]), None),
        ] {
            let mut details = details.as_array().unwrap().clone();
            details.push(json!({"modality":"Audio","tokens":4}));
            details.push(json!({"modality":"image","tokens":3}));
            let wire = json!({"total_output_tokens":9,"total_thought_tokens":1,"output_tokens_by_modality":details});
            let usage = decode_usage(Some(serde_json::from_value(wire).unwrap())).unwrap();
            assert_eq!(usage.output_tokens_opt(), Some(9));
            assert_eq!(usage.text_output_tokens().value(), expected_text);
            assert_eq!(usage.audio_output_tokens.value(), Some(4));
            assert_eq!(usage.reasoning_tokens_opt(), Some(1));
        }
    }

    #[test]
    fn native_resource_preserves_every_documented_status() {
        for (status, terminal) in [
            (InteractionStatus::InProgress, false),
            (InteractionStatus::RequiresAction, false),
            (InteractionStatus::Completed, true),
            (InteractionStatus::Incomplete, true),
            (InteractionStatus::Failed, true),
            (InteractionStatus::Cancelled, true),
        ] {
            let body = serde_json::json!({"id": "stored-id", "status": status.as_str()});
            let encoded = body.to_string();
            assert_eq!(
                decode_interaction_resource(encoded.as_bytes()).unwrap(),
                body
            );
            let decoded = decode_language_response(
                encoded.as_bytes(),
                &scope(),
                &ModelId::new("future-model").unwrap(),
            )
            .unwrap();
            assert_eq!(decoded.id(), Some("stored-id"));
            assert_eq!(decoded.status(), status);
            assert_eq!(decoded.is_terminal(), terminal);
        }
    }

    #[test]
    fn direct_store_false_response_can_omit_interaction_id_and_model() {
        let model = ModelId::new("gemini-3.5-flash-lite").unwrap();
        let decoded = decode_language_response(
            br#"{"object":"interaction", "status":"completed", "steps":[{"type":"model_output", "content":[{"type":"text", "text":"1 2 3"}]}]}"#,
            &scope(),
            &model,
        ).unwrap();
        let response = decoded.portable().unwrap();
        assert_eq!(response.id(), None);
        assert_eq!(response.model(), Some(&model));
        assert_eq!(response.output_text().as_deref(), Some("1 2 3"));
    }

    #[test]
    fn direct_response_preserves_thought_and_function_replay() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let body = serde_json::to_vec(&json!({
            "id": "interaction-1",
            "status": "requires_action",
            "model": model.as_str(),
            "usage": {
                "total_input_tokens": 5,
                "total_cached_tokens": 3,
                "total_output_tokens": 2,
                "total_thought_tokens": 1,
                "total_tokens": 8
            },
            "steps": [
                {
                    "type": "thought",
                    "signature": "signed",
                    "summary": [{"type": "text", "text": "reason"}]
                },
                {
                    "type": "function_call",
                    "id": "call/1",
                    "name": "lookup",
                    "arguments": {"key": "x"}
                }
            ]
        }))
        .unwrap();

        let decoded = decode_language_response(&body, &scope(), &model).unwrap();
        let response = decoded.portable().unwrap();

        assert_eq!(
            response.termination(),
            &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
        );
        assert_eq!(response.content().len(), 4);
        assert!(matches!(
            &response.content()[0],
            ContentPart::Reasoning { text } if text == "reason"
        ));
        assert!(matches!(
            &response.content()[2],
            ContentPart::ToolCall(call) if call.arguments() == &json!({"key": "x"})
        ));
        assert_eq!(response.usage().input_tokens, UsageValue::Known(5));
        assert_eq!(
            response.usage().no_cache_input_tokens(),
            UsageValue::Known(2)
        );
        assert_eq!(response.usage().text_output_tokens(), UsageValue::Known(2));
        assert_eq!(response.usage().reasoning_tokens, UsageValue::Known(1));

        let history = response.project_assistant_history().into_message().unwrap();
        let replay = encode_language_request(
            &LanguageRequest::new(vec![history, Message::user("continue")]),
            &model,
            &scope(),
            &InteractionLanguageConfig::default(),
            false,
        )
        .unwrap();
        let thought_steps: Vec<_> = replay["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|step| step["type"] == "thought")
            .collect();
        assert_eq!(thought_steps.len(), 1);
        assert_eq!(thought_steps[0]["signature"], "signed");
    }

    #[test]
    fn unknown_output_content_remains_replayable() {
        let model = ModelId::new("gemini-3.6-flash").unwrap();
        let body = serde_json::to_vec(&json!({
            "id": "interaction-opaque",
            "status": "completed",
            "model": model.as_str(),
            "steps": [{
                "type": "model_output",
                "content": [
                    {"type": "text", "text": "answer"},
                    {"type": "future_content", "value": {"id": "native-1"}}
                ]
            }]
        }))
        .unwrap();
        let response = decode_language_response(&body, &scope(), &model)
            .unwrap()
            .into_result()
            .unwrap();
        assert!(response.content().iter().any(|part| matches!(
            part,
            ContentPart::ProviderOpaque(item) if item.kind() == INTERACTIONS_CONTENT_KIND
        )));

        let history = response.project_assistant_history().into_message().unwrap();
        let replay = LanguageRequest::new(vec![history, Message::user("continue")]);
        let encoded = encode_language_request(
            &replay,
            &model,
            &scope(),
            &InteractionLanguageConfig::default(),
            false,
        )
        .unwrap();
        assert_eq!(encoded["input"][0]["content"][1]["type"], "future_content");
    }
}

#[cfg(test)]
mod citation_tests {
    use super::*;

    #[test]
    fn inline_citations_bound_metadata_and_check_urls_and_offsets() {
        let mut annotation = json!({
            "type":"place_citation", "url":"https://maps.example.com/museum",
            "title":"é".repeat(MAX_CITATION_TEXT_BYTES), "place_id":"x".repeat(MAX_CITATION_TEXT_BYTES + 1),
            "start_index":0, "end_index":2, "extra": {"unbounded":"x".repeat(MAX_CITATION_TEXT_BYTES)}
        });
        let citation = project_inline_citation(&annotation, "é").unwrap().unwrap();
        assert_eq!((citation.start, citation.end), (Some(0), Some(2)));
        assert!(citation.title.is_none());
        assert_eq!(
            citation.provider["google.interactions.annotation"],
            json!({"type":"place_citation"})
        );
        for url in [
            "javascript:alert(1)",
            "https:///missing-host",
            "https://example.com:abc",
            "https://user@example.com",
            "https://white space.example",
            "https://",
        ] {
            annotation["url"] = json!(url);
            assert_eq!(
                project_inline_citation(&annotation, "é")
                    .unwrap_err()
                    .kind(),
                ErrorKind::ProtocolViolation
            );
        }
        annotation["url"] = json!("http://[::1]:8080/museum");
        assert!(project_inline_citation(&annotation, "é").is_ok());
        annotation["start_index"] = json!(2);
        annotation["end_index"] = json!(0);
        assert_eq!(
            project_inline_citation(&annotation, "é")
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );
    }
}
