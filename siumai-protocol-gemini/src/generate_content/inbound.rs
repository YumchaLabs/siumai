use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentPart, Error, ErrorKind, GenerationConfig, LanguageRequest, Message, MessageRole,
    ModelId, ReasoningEffort, StructuredOutputSpec, ToolCall, ToolChoice, ToolOutcome, ToolResult,
    ToolSpec,
};

use super::controls::{
    GenerateContentHostedTool, GenerateContentMediaResolution, GenerateContentSafetySetting,
    valid_developer_cached_content_name, valid_vertex_cached_content_name, validate_hosted_tools,
    validate_safety_settings,
};
use super::language::{
    ContentWire, GenerateContentThinkingConfig, GenerateContentThinkingLevel, MAX_CONTENTS,
    MAX_PARTS_PER_CONTENT, MAX_REQUEST_BODY_BYTES, MAX_STOP_SEQUENCES, decode_media,
};

/// Maximum size of an inbound Generate Content JSON body, in bytes.
pub const MAX_INBOUND_REQUEST_BYTES: usize = MAX_REQUEST_BODY_BYTES;
const MAX_INBOUND_PARTS: usize = 4096;
const MAX_INBOUND_TOOLS: usize = 128;

/// Portable Generate Content request and its Gemini-specific controls.
///
/// `model` and `stream` are supplied by the caller's route. Native thinking
/// controls retain the exact level or budget alongside the portable reasoning
/// effort. Use just one representation when forwarding to Gemini. A zero budget
/// maps to `ReasoningEffort::None`, a positive budget maps to `Medium`, and `-1`
/// leaves the portable effort unset.
#[non_exhaustive]
pub struct DecodedGenerateContentRequest {
    pub model: ModelId,
    pub request: LanguageRequest,
    pub stream: bool,
    pub top_k: Option<u32>,
    pub thinking: Option<GenerateContentThinkingConfig>,
    pub safety_settings: Vec<GenerateContentSafetySetting>,
    pub media_resolution: Option<GenerateContentMediaResolution>,
    pub cached_content: Option<String>,
    pub hosted_tools: Vec<GenerateContentHostedTool>,
}

impl fmt::Debug for DecodedGenerateContentRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecodedGenerateContentRequest")
            .field("stream", &self.stream)
            .field("message_count", &self.request.messages.len())
            .field("tool_count", &self.request.tools.len())
            .field("hosted_tool_count", &self.hosted_tools.len())
            .finish_non_exhaustive()
    }
}

/// Decode a Generate Content request using the model and streaming mode from its route.
///
/// This projects the supported request fields into one portable candidate.
/// ProtoJSON aliases use camelCase precedence, and arguments, results, schemas,
/// and labels retain their original keys. The serde_json parser bounds nesting.
/// See the [Gemini v1 discovery document](https://generativelanguage.googleapis.com/$discovery/rest?version=v1)
/// and [ProtoJSON guide](https://protobuf.dev/programming-guides/json/), checked on 2026-12-07.
pub fn decode_generate_content_request(
    body: &[u8],
    model: &str,
    stream: bool,
) -> Result<DecodedGenerateContentRequest, Error> {
    if body.len() > MAX_INBOUND_REQUEST_BYTES {
        return Err(limit("Gemini request exceeded the inbound body limit"));
    }
    let model = ModelId::new(model).map_err(|source| {
        Error::invalid_input("Gemini request model is invalid").with_source(source)
    })?;
    let mut value = serde_json::from_slice(body).map_err(|source| {
        Error::invalid_input("Gemini request body is not valid bounded JSON").with_source(source)
    })?;
    normalize_proto_keys(&mut value);
    let wire: RequestWire = decode_value(value, "Gemini request body is malformed")?;

    let messages = decode_messages(wire.system_instruction, wire.contents)?;
    let (mut tools, hosted_tools) = decode_tools(wire.tools)?;
    let tool_choice = wire
        .tool_config
        .and_then(|config| config.function_calling_config)
        .map(|config| config.into_choice(&mut tools))
        .transpose()?;
    let mut generation = wire.generation_config.unwrap_or_default();
    let thinking = generation
        .thinking_config
        .map(ThinkingWire::into_config)
        .transpose()?;
    let portable_generation = generation.portable(thinking.as_ref())?;
    let top_k = generation.top_k;
    let media_resolution = generation.media_resolution;
    let mut request = LanguageRequest::new(messages)
        .with_generation(portable_generation)
        .with_tools(tools);
    request.tool_choice = tool_choice;
    request.structured_output = generation.structured_output();
    request.validate().map_err(|source| {
        Error::invalid_input("Gemini request violates the language request contract")
            .with_source(source)
    })?;

    validate_safety_settings(&wire.safety_settings)?;
    if wire.cached_content.as_deref().is_some_and(|name| {
        !valid_developer_cached_content_name(name) && !valid_vertex_cached_content_name(name)
    }) {
        return Err(Error::invalid_input(
            "Gemini cached content reference is invalid",
        ));
    }
    Ok(DecodedGenerateContentRequest {
        model,
        request,
        stream,
        top_k,
        thinking,
        safety_settings: wire.safety_settings,
        media_resolution,
        cached_content: wire.cached_content,
        hosted_tools,
    })
}

fn normalize_proto_keys(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            for (key, mut value) in std::mem::take(fields) {
                let normalized = key.split_once('_').map(|(first, rest)| {
                    let mut normalized = String::with_capacity(key.len());
                    normalized.push_str(first);
                    for segment in rest.split('_') {
                        let mut chars = segment.chars();
                        if let Some(initial) = chars.next() {
                            normalized.extend(initial.to_uppercase());
                            normalized.push_str(chars.as_str());
                        }
                    }
                    normalized
                });
                if normalized
                    .as_ref()
                    .is_some_and(|key| fields.contains_key(key))
                {
                    continue;
                }
                let key = normalized.unwrap_or(key);
                if !matches!(
                    key.as_str(),
                    "args"
                        | "response"
                        | "parameters"
                        | "parametersJsonSchema"
                        | "responseSchema"
                        | "responseJsonSchema"
                        | "schema"
                        | "labels"
                ) {
                    normalize_proto_keys(&mut value);
                }
                fields.insert(key, value);
            }
        }
        Value::Array(values) => values.iter_mut().for_each(normalize_proto_keys),
        _ => {}
    }
}

fn decode_messages(
    system: Option<SystemInstructionWire>,
    contents: Vec<ContentWire>,
) -> Result<Vec<Message>, Error> {
    if contents.is_empty() {
        return Err(Error::invalid_input(
            "Gemini request requires conversation content",
        ));
    }
    let system_part_count = match &system {
        Some(SystemInstructionWire::Content(content)) => content.parts.len(),
        Some(SystemInstructionWire::Text(_)) => 1,
        None => 0,
    };
    if contents.len() > MAX_CONTENTS
        || system_part_count > MAX_PARTS_PER_CONTENT
        || contents
            .iter()
            .any(|content| content.parts.len() > MAX_PARTS_PER_CONTENT)
        || system_part_count
            + contents
                .iter()
                .map(|content| content.parts.len())
                .sum::<usize>()
            > MAX_INBOUND_PARTS
    {
        return Err(limit(
            "Gemini request exceeded the inbound content or part limit",
        ));
    }

    let mut messages = Vec::with_capacity(contents.len() + usize::from(system.is_some()));
    match system {
        Some(SystemInstructionWire::Text(text)) => messages.push(Message::system(text)),
        Some(SystemInstructionWire::Content(content)) => {
            let parts = content
                .parts
                .into_iter()
                .map(|mut part| {
                    if payload_key(&part)? != "text"
                        || part.get("thought") == Some(&Value::Bool(true))
                    {
                        return Err(Error::invalid_input(
                            "Gemini system instruction requires text parts",
                        ));
                    }
                    let text: String = decode_value(
                        part["text"].take(),
                        "Gemini system instruction text is invalid",
                    )?;
                    Ok(ContentPart::text(text))
                })
                .collect::<Result<Vec<_>, Error>>()?;
            messages.push(Message::new(MessageRole::System, parts));
        }
        None => {}
    }

    let mut calls = CallHistory::new(&contents)?;
    for content in contents {
        let mut role = match content.role.as_deref() {
            None | Some("user") => MessageRole::User,
            Some("model" | "assistant") => MessageRole::Assistant,
            _ => {
                return Err(Error::invalid_input(
                    "Gemini request content role is invalid",
                ));
            }
        };
        if content.parts.is_empty() {
            return Err(Error::invalid_input(
                "Gemini request content requires parts",
            ));
        }
        let mut turn = None::<Message>;
        for part in content.parts {
            let part = decode_part(part, &mut calls)?;
            let part_role = match &part {
                ContentPart::ToolResult(_) => {
                    // Some clients retain the model role for a tool result and its trailing text.
                    role = MessageRole::User;
                    MessageRole::Tool
                }
                ContentPart::ToolCall(_) | ContentPart::Reasoning { .. } => MessageRole::Assistant,
                _ => role,
            };
            if turn
                .as_ref()
                .is_some_and(|message| message.role() != part_role)
            {
                messages.extend(turn.take());
            }
            turn.get_or_insert_with(|| Message::new(part_role, std::iter::empty::<ContentPart>()))
                .content_mut()
                .push(part.into());
        }
        messages.extend(turn);
    }
    Ok(messages)
}

fn payload_key(part: &Value) -> Result<&'static str, Error> {
    let mut keys = [
        "text",
        "inlineData",
        "fileData",
        "functionCall",
        "functionResponse",
    ]
    .into_iter()
    .filter(|key| part.get(*key).is_some_and(|value| !value.is_null()));
    match (keys.next(), keys.next()) {
        (Some(key), None) => Ok(key),
        _ => Err(Error::invalid_input(
            "Gemini request part requires one supported payload",
        )),
    }
}

fn decode_part(mut part: Value, calls: &mut CallHistory) -> Result<ContentPart, Error> {
    match payload_key(&part)? {
        "text" => {
            let text = decode_value(part["text"].take(), "Gemini request text part is invalid")?;
            match part.get("thought") {
                Some(Value::Bool(true)) => Ok(ContentPart::Reasoning { text }),
                None | Some(Value::Null | Value::Bool(false)) => Ok(ContentPart::Text { text }),
                _ => Err(Error::invalid_input(
                    "Gemini request thought flag is invalid",
                )),
            }
        }
        "inlineData" | "fileData" => {
            decode_media(&part)
                .map(ContentPart::Media)
                .map_err(|source| {
                    if source.kind() == ErrorKind::ResponseLimit {
                        limit("Gemini request media exceeded the inbound media limit")
                            .with_source(source)
                    } else {
                        Error::invalid_input("Gemini request media is invalid").with_source(source)
                    }
                })
        }
        "functionCall" => {
            let call = decode_value(
                part["functionCall"].take(),
                "Gemini request function call is malformed",
            )?;
            calls.record(call).map(ContentPart::ToolCall)
        }
        "functionResponse" => {
            let response = decode_value(
                part["functionResponse"].take(),
                "Gemini request function response is malformed",
            )?;
            calls.answer(response).map(ContentPart::ToolResult)
        }
        _ => Err(Error::invalid_input("Gemini request part is unsupported")),
    }
}

struct CallHistory {
    explicit_ids: HashSet<String>,
    pending_ids: HashMap<String, String>,
    pending_names: HashMap<String, VecDeque<String>>,
    next_id: usize,
}

impl CallHistory {
    fn new(contents: &[ContentWire]) -> Result<Self, Error> {
        let mut explicit_ids = HashSet::new();
        for id in contents
            .iter()
            .flat_map(|content| &content.parts)
            .filter_map(|part| part.get("functionCall")?.get("id")?.as_str())
        {
            if !explicit_ids.insert(id.to_owned()) {
                return Err(Error::invalid_input(
                    "Gemini request repeated a function call ID",
                ));
            }
        }
        Ok(Self {
            explicit_ids,
            pending_ids: HashMap::new(),
            pending_names: HashMap::new(),
            next_id: 0,
        })
    }

    fn record(&mut self, call: FunctionCallWire) -> Result<ToolCall, Error> {
        let id = call.id.unwrap_or_else(|| {
            loop {
                let id = format!("call_{}", self.next_id);
                self.next_id += 1;
                if !self.explicit_ids.contains(&id) {
                    break id;
                }
            }
        });
        let portable = ToolCall::local(id.clone(), &call.name, Value::Object(call.args)).map_err(
            |source| {
                Error::invalid_input("Gemini request function call is invalid").with_source(source)
            },
        )?;
        self.pending_ids.insert(id.clone(), call.name.clone());
        self.pending_names
            .entry(call.name)
            .or_default()
            .push_back(id);
        Ok(portable)
    }

    fn answer(&mut self, result: FunctionResponseWire) -> Result<ToolResult, Error> {
        let unmatched =
            || Error::invalid_input("Gemini function response has no matching unanswered call");
        let id = match result.id {
            Some(id) => id,
            None => self
                .pending_names
                .get_mut(&result.name)
                .and_then(|pending| {
                    std::iter::from_fn(|| pending.pop_front())
                        .find(|id| self.pending_ids.contains_key(id))
                })
                .ok_or_else(unmatched)?,
        };
        if self.pending_ids.remove(&id).as_deref() != Some(result.name.as_str()) {
            return Err(unmatched());
        }
        Ok(ToolResult {
            call_id: id,
            name: result.name,
            outcome: ToolOutcome::Success {
                value: Value::Object(result.response),
            },
        })
    }
}

fn decode_tools(
    groups: Vec<ToolWire>,
) -> Result<(Vec<ToolSpec>, Vec<GenerateContentHostedTool>), Error> {
    if groups.len() > MAX_INBOUND_TOOLS
        || groups
            .iter()
            .map(|group| group.function_declarations.len() + group.hosted.len())
            .sum::<usize>()
            > MAX_INBOUND_TOOLS
    {
        return Err(limit("Gemini request exceeded the inbound tool limit"));
    }
    let mut tools = Vec::new();
    let mut hosted_tools = Vec::new();
    for group in groups {
        for declaration in group.function_declarations {
            let schema = declaration
                .parameters_json_schema
                .or(declaration.parameters)
                .unwrap_or_else(|| json!({"type": "object"}));
            tools.push(
                ToolSpec::new(declaration.name, declaration.description, schema).map_err(
                    |source| {
                        Error::invalid_input("Gemini function declaration is invalid")
                            .with_source(source)
                    },
                )?,
            );
        }
        for (name, config) in group.hosted {
            hosted_tools.push(decode_value(
                Value::Object(Map::from_iter([(name, config)])),
                "Gemini hosted tool is unsupported or malformed",
            )?);
        }
    }
    validate_hosted_tools(&hosted_tools)?;
    Ok((tools, hosted_tools))
}

fn decode_value<T: DeserializeOwned>(value: Value, message: &'static str) -> Result<T, Error> {
    serde_json::from_value(value)
        .map_err(|source| Error::invalid_input(message).with_source(source))
}

fn limit(message: &'static str) -> Error {
    Error::new(ErrorKind::LimitExceeded, message)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RequestWire {
    contents: Vec<ContentWire>,
    system_instruction: Option<SystemInstructionWire>,
    generation_config: Option<GenerationWire>,
    tool_config: Option<ToolConfigWire>,
    cached_content: Option<String>,
    #[serde(default)]
    tools: Vec<ToolWire>,
    #[serde(default)]
    safety_settings: Vec<GenerateContentSafetySetting>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SystemInstructionWire {
    Text(String),
    Content(ContentWire),
}

#[derive(Deserialize)]
struct FunctionCallWire {
    id: Option<String>,
    name: String,
    #[serde(default)]
    args: Map<String, Value>,
}

#[derive(Deserialize)]
struct FunctionResponseWire {
    id: Option<String>,
    name: String,
    response: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolWire {
    #[serde(default)]
    function_declarations: Vec<FunctionDeclarationWire>,
    #[serde(flatten)]
    hosted: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FunctionDeclarationWire {
    name: String,
    description: Option<String>,
    parameters_json_schema: Option<Value>,
    parameters: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolConfigWire {
    function_calling_config: Option<FunctionCallingWire>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FunctionCallingWire {
    #[serde(default)]
    mode: FunctionCallingMode,
    #[serde(default)]
    allowed_function_names: Vec<String>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum FunctionCallingMode {
    #[default]
    #[serde(alias = "MODE_UNSPECIFIED")]
    Auto,
    None,
    Any,
    Validated,
}

impl FunctionCallingWire {
    fn into_choice(self, tools: &mut Vec<ToolSpec>) -> Result<ToolChoice, Error> {
        let mut allowed = self.allowed_function_names;
        if matches!(
            self.mode,
            FunctionCallingMode::Any | FunctionCallingMode::Validated
        ) && !allowed.is_empty()
        {
            if allowed.len() > MAX_INBOUND_TOOLS {
                return Err(limit(
                    "Gemini function allowlist exceeded the inbound tool limit",
                ));
            }
            let allowed_names: HashSet<_> = allowed.iter().map(String::as_str).collect();
            tools.retain(|tool| allowed_names.contains(tool.name()));
            if tools.len() != allowed_names.len() {
                return Err(Error::invalid_input(
                    "Gemini function allowlist refers to an undefined or duplicate declaration",
                ));
            }
        }
        Ok(match self.mode {
            FunctionCallingMode::Auto | FunctionCallingMode::Validated => ToolChoice::Auto,
            FunctionCallingMode::None => ToolChoice::None,
            FunctionCallingMode::Any if allowed.len() == 1 => ToolChoice::Named {
                name: allowed.swap_remove(0),
            },
            FunctionCallingMode::Any => ToolChoice::Required,
        })
    }
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenerationWire {
    max_output_tokens: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<u32>,
    seed: Option<u64>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    candidate_count: Option<u32>,
    response_mime_type: Option<String>,
    response_json_schema: Option<Value>,
    response_schema: Option<Value>,
    response_format: Option<ResponseFormatWire>,
    thinking_config: Option<ThinkingWire>,
    media_resolution: Option<GenerateContentMediaResolution>,
}

impl GenerationWire {
    fn portable(
        &mut self,
        thinking: Option<&GenerateContentThinkingConfig>,
    ) -> Result<GenerationConfig, Error> {
        if self.candidate_count.is_some_and(|count| count > 1) {
            return Err(Error::unsupported(
                "Gemini inbound requests support one candidate",
            ));
        }
        if self
            .max_output_tokens
            .is_some_and(|count| count > i32::MAX as u64)
            || self.seed.is_some_and(|seed| seed > i32::MAX as u64)
            || self.top_k.is_some_and(|count| count > i32::MAX as u32)
            || self
                .temperature
                .is_some_and(|temperature| temperature > 2.0)
            || self.stop_sequences.len() > MAX_STOP_SEQUENCES
        {
            return Err(Error::invalid_input(
                "Gemini generation controls exceed their wire range",
            ));
        }
        Ok(GenerationConfig {
            max_output_tokens: self.max_output_tokens,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: self.seed,
            stop_sequences: std::mem::take(&mut self.stop_sequences),
            reasoning: thinking.and_then(portable_reasoning),
        })
    }

    fn structured_output(self) -> Option<StructuredOutputSpec> {
        let (mime, schema) = match self.response_format.and_then(|format| format.text) {
            Some(text) => (text.mime_type, text.schema),
            None => (
                self.response_mime_type,
                self.response_json_schema.or(self.response_schema),
            ),
        };
        matches!(
            mime.as_deref(),
            Some("application/json" | "APPLICATION_JSON")
        )
        .then(|| StructuredOutputSpec {
            name: "response".into(),
            description: None,
            schema: schema.unwrap_or(Value::Bool(true)),
            strict: true,
        })
    }
}

#[derive(Deserialize)]
struct ResponseFormatWire {
    text: Option<TextFormatWire>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TextFormatWire {
    mime_type: Option<String>,
    schema: Option<Value>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ThinkingWire {
    include_thoughts: Option<bool>,
    thinking_budget: Option<i32>,
    thinking_level: Option<GenerateContentThinkingLevel>,
}

impl ThinkingWire {
    fn into_config(self) -> Result<GenerateContentThinkingConfig, Error> {
        let mut thinking = GenerateContentThinkingConfig::new();
        if let Some(include) = self.include_thoughts {
            thinking = thinking.with_include_thoughts(include);
        }
        if let Some(budget) = self.thinking_budget {
            thinking = thinking.with_budget(budget);
        }
        if let Some(level) = self.thinking_level {
            thinking = thinking.with_level(level);
        }
        thinking.validate().map_err(|source| {
            Error::invalid_input("Gemini thinking configuration is invalid").with_source(source)
        })?;
        Ok(thinking)
    }
}

fn portable_reasoning(thinking: &GenerateContentThinkingConfig) -> Option<ReasoningEffort> {
    use GenerateContentThinkingLevel::{High, Low, Medium, Minimal, XHigh};
    match (thinking.level(), thinking.budget()) {
        (Some(Minimal), _) => Some(ReasoningEffort::Minimal),
        (Some(Low), _) => Some(ReasoningEffort::Low),
        (Some(Medium), _) => Some(ReasoningEffort::Medium),
        (Some(High), _) => Some(ReasoningEffort::High),
        (Some(XHigh), _) => Some(ReasoningEffort::XHigh),
        (None, Some(0)) => Some(ReasoningEffort::None),
        (None, Some(budget)) if budget > 0 => Some(ReasoningEffort::Medium),
        (None, _) => None,
    }
}

#[cfg(test)]
#[path = "inbound_tests.rs"]
mod tests;
