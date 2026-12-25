use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::marker::PhantomData;

use serde::de::{self, DeserializeOwned, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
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
    GenerateContentServiceTier, GenerateContentThinkingConfig, GenerateContentThinkingLevel,
    MAX_CONTENTS, MAX_PARTS_PER_CONTENT, MAX_PROVIDER_METADATA_BYTES, MAX_REQUEST_BODY_BYTES,
    MAX_STOP_SEQUENCES, decode_media, valid_bounded_text,
};

/// Maximum size of an inbound Generate Content JSON body, in bytes.
pub const MAX_INBOUND_REQUEST_BYTES: usize = MAX_REQUEST_BODY_BYTES;
const MAX_INBOUND_PARTS: usize = 4096;
const MAX_INBOUND_TOOLS: usize = 128;
const ARRAY_LIMIT: &str = "Gemini request exceeded an inbound array limit";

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
    /// Explicit request logging override, including `Some(false)`.
    pub store: Option<bool>,
    pub service_tier: Option<GenerateContentServiceTier>,
    /// The explicit wire mode, including `Validated` when the portable choice is `Auto`.
    pub function_calling_mode: Option<GenerateContentFunctionCallingMode>,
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
/// Known ProtoJSON aliases use camelCase precedence, and arguments, results,
/// schemas, and labels retain their original keys. The parser bounds nesting
/// and the sizes of the content, part, and tool arrays. Inbound thought
/// signatures are rejected because this decoder cannot establish their provenance.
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
    let mut wire: RequestWire = serde_json::from_slice(body).map_err(|source| {
        if source.to_string().starts_with(ARRAY_LIMIT) {
            limit(ARRAY_LIMIT).with_source(source)
        } else {
            Error::invalid_input("Gemini request body is malformed").with_source(source)
        }
    })?;
    normalize_proto_fields(&mut wire.controls);
    let controls: RequestControls = decode_value(
        Value::Object(wire.controls),
        "Gemini request controls are malformed",
    )?;

    let system = wire
        .system_instruction
        .unwrap_or(wire.system_instruction_alias);
    let messages = decode_messages(system, wire.contents.0)?;
    let (mut tools, hosted_tools) = decode_tools(wire.tools.0)?;
    let function_calling = controls
        .tool_config
        .and_then(|config| config.function_calling_config);
    let function_calling_mode = function_calling.as_ref().and_then(|config| config.mode);
    let tool_choice = function_calling
        .map(|config| config.into_choice(&mut tools))
        .transpose()?;
    let mut generation = controls.generation_config.unwrap_or_default();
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

    validate_safety_settings(&controls.safety_settings)?;
    if controls.cached_content.as_deref().is_some_and(|name| {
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
        safety_settings: controls.safety_settings,
        media_resolution,
        cached_content: controls.cached_content,
        hosted_tools,
        store: controls.store,
        service_tier: controls.service_tier,
        function_calling_mode,
    })
}

fn normalize_proto_keys(value: &mut Value) {
    match value {
        Value::Object(fields) => normalize_proto_fields(fields),
        Value::Array(values) => values.iter_mut().for_each(normalize_proto_keys),
        _ => {}
    }
}

fn normalize_proto_fields(fields: &mut Map<String, Value>) {
    for (key, mut value) in std::mem::take(fields) {
        let key = if let Some(canonical) = proto_alias(&key) {
            if fields.contains_key(canonical) {
                continue;
            }
            canonical.to_owned()
        } else {
            key
        };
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

fn proto_alias(key: &str) -> Option<&'static str> {
    Some(match key {
        "generation_config" => "generationConfig",
        "tool_config" => "toolConfig",
        "cached_content" => "cachedContent",
        "safety_settings" => "safetySettings",
        "service_tier" => "serviceTier",
        "inline_data" => "inlineData",
        "file_data" => "fileData",
        "mime_type" => "mimeType",
        "file_uri" => "fileUri",
        "function_call" => "functionCall",
        "function_response" => "functionResponse",
        "thought_signature" => "thoughtSignature",
        "parameters_json_schema" => "parametersJsonSchema",
        "google_search" => "googleSearch",
        "search_types" => "searchTypes",
        "web_search" => "webSearch",
        "image_search" => "imageSearch",
        "blocking_confidence" => "blockingConfidence",
        "code_execution" => "codeExecution",
        "url_context" => "urlContext",
        "google_maps" => "googleMaps",
        "enable_widget" => "enableWidget",
        "function_calling_config" => "functionCallingConfig",
        "allowed_function_names" => "allowedFunctionNames",
        "max_output_tokens" => "maxOutputTokens",
        "top_p" => "topP",
        "top_k" => "topK",
        "stop_sequences" => "stopSequences",
        "candidate_count" => "candidateCount",
        "response_mime_type" => "responseMimeType",
        "response_json_schema" => "responseJsonSchema",
        "response_schema" => "responseSchema",
        "response_format" => "responseFormat",
        "thinking_config" => "thinkingConfig",
        "include_thoughts" => "includeThoughts",
        "thinking_budget" => "thinkingBudget",
        "thinking_level" => "thinkingLevel",
        "media_resolution" => "mediaResolution",
        _ => return None,
    })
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
        Some(SystemInstructionWire::Content(content)) => content.parts.0.len(),
        Some(SystemInstructionWire::Text(_)) => 1,
        None => 0,
    };
    if system_part_count
        + contents
            .iter()
            .map(|content| content.parts.0.len())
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
                .0
                .into_iter()
                .map(|AliasedValue(mut part)| {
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
        if content.parts.0.is_empty() {
            return Err(Error::invalid_input(
                "Gemini request content requires parts",
            ));
        }
        let mut turn = None::<Message>;
        for AliasedValue(part) in content.parts.0 {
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
    if let Some(signature) = part.get("thoughtSignature") {
        if !signature
            .as_str()
            .is_some_and(|text| valid_bounded_text(text, MAX_PROVIDER_METADATA_BYTES))
        {
            return Err(Error::invalid_input(
                "Gemini request thought signature is invalid",
            ));
        }
        return Err(Error::unsupported(
            "Gemini request thought signature requires trusted replay",
        ));
    }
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
            .flat_map(|content| &content.parts.0)
            .filter_map(|AliasedValue(part)| part.get("functionCall")?.get("id")?.as_str())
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
            Some(id) if self.explicit_ids.contains(&id) => id,
            Some(_) => return Err(unmatched()),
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
    let mut tools = Vec::new();
    let mut hosted_tools = Vec::new();
    for mut group in groups {
        normalize_proto_fields(&mut group.hosted);
        let declarations = group
            .function_declarations
            .or(group.function_declarations_alias)
            .unwrap_or_default()
            .0;
        if tools.len() + hosted_tools.len() + declarations.len() + group.hosted.len()
            > MAX_INBOUND_TOOLS
        {
            return Err(limit("Gemini request exceeded the inbound tool limit"));
        }
        for declaration in declarations {
            let declaration: FunctionDeclarationWire =
                decode_value(declaration.0, "Gemini function declaration is malformed")?;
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
    contents: BoundedSequence<ContentWire, MAX_CONTENTS>,
    // Distinguish explicit null from absence so the canonical spelling takes precedence.
    #[serde(default, deserialize_with = "present")]
    system_instruction: Option<Option<SystemInstructionWire>>,
    #[serde(rename = "system_instruction")]
    system_instruction_alias: Option<SystemInstructionWire>,
    #[serde(default)]
    tools: BoundedSequence<ToolWire, MAX_INBOUND_TOOLS>,
    #[serde(flatten)]
    controls: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RequestControls {
    generation_config: Option<GenerationWire>,
    tool_config: Option<ToolConfigWire>,
    cached_content: Option<String>,
    store: Option<bool>,
    service_tier: Option<GenerateContentServiceTier>,
    #[serde(default)]
    safety_settings: Vec<GenerateContentSafetySetting>,
}

#[derive(Deserialize)]
struct ContentWire {
    role: Option<String>,
    #[serde(default)]
    parts: BoundedSequence<AliasedValue, MAX_PARTS_PER_CONTENT>,
}

#[derive(Deserialize)]
#[serde(from = "Value")]
struct AliasedValue(Value);

impl From<Value> for AliasedValue {
    fn from(mut value: Value) -> Self {
        normalize_proto_keys(&mut value);
        Self(value)
    }
}

enum SystemInstructionWire {
    Text(String),
    Content(ContentWire),
}

impl<'de> Deserialize<'de> for SystemInstructionWire {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SystemVisitor;

        impl<'de> Visitor<'de> for SystemVisitor {
            type Value = SystemInstructionWire;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a Gemini system instruction string or object")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
                Ok(SystemInstructionWire::Text(text.to_owned()))
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                ContentWire::deserialize(de::value::MapAccessDeserializer::new(map))
                    .map(SystemInstructionWire::Content)
            }
        }

        deserializer.deserialize_any(SystemVisitor)
    }
}

fn present<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

struct BoundedSequence<T, const LIMIT: usize>(Vec<T>);

impl<T, const LIMIT: usize> Default for BoundedSequence<T, LIMIT> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<'de, T: Deserialize<'de>, const LIMIT: usize> Deserialize<'de> for BoundedSequence<T, LIMIT> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SequenceVisitor<T, const LIMIT: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const LIMIT: usize> Visitor<'de> for SequenceVisitor<T, LIMIT> {
            type Value = BoundedSequence<T, LIMIT>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a Gemini array of at most {LIMIT} elements")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while items.len() < LIMIT {
                    let Some(item) = sequence.next_element()? else {
                        return Ok(BoundedSequence(items));
                    };
                    items.push(item);
                }
                // Refuse the first excess element before reading its JSON subtree.
                sequence.next_element_seed(RejectExcessElement)?;
                Ok(BoundedSequence(items))
            }
        }

        deserializer.deserialize_seq(SequenceVisitor(PhantomData))
    }
}

struct RejectExcessElement;

impl<'de> DeserializeSeed<'de> for RejectExcessElement {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, _: D) -> Result<(), D::Error> {
        Err(de::Error::custom(ARRAY_LIMIT))
    }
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
    #[serde(default, deserialize_with = "present")]
    function_declarations: Option<BoundedSequence<AliasedValue, MAX_INBOUND_TOOLS>>,
    #[serde(
        rename = "function_declarations",
        default,
        deserialize_with = "present"
    )]
    function_declarations_alias: Option<BoundedSequence<AliasedValue, MAX_INBOUND_TOOLS>>,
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
    mode: Option<GenerateContentFunctionCallingMode>,
    #[serde(default)]
    allowed_function_names: Vec<String>,
}

/// Gemini Generate Content `functionCallingConfig.mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum GenerateContentFunctionCallingMode {
    #[serde(rename = "MODE_UNSPECIFIED")]
    Unspecified,
    Auto,
    None,
    Any,
    Validated,
}

impl FunctionCallingWire {
    fn into_choice(self, tools: &mut Vec<ToolSpec>) -> Result<ToolChoice, Error> {
        use GenerateContentFunctionCallingMode::{Any, Auto, None, Unspecified, Validated};
        let mode = self.mode.unwrap_or(Auto);
        let mut allowed = self.allowed_function_names;
        if matches!(mode, Any | Validated) && !allowed.is_empty() {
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
        Ok(match mode {
            Unspecified | Auto | Validated => ToolChoice::Auto,
            None => ToolChoice::None,
            Any if allowed.len() == 1 => ToolChoice::Named {
                name: allowed.swap_remove(0),
            },
            Any => ToolChoice::Required,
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
        let mut generation = GenerationConfig::default();
        generation.max_output_tokens = self.max_output_tokens;
        generation.temperature = self.temperature;
        generation.top_p = self.top_p;
        generation.seed = self.seed;
        generation.stop_sequences = std::mem::take(&mut self.stop_sequences);
        generation.reasoning = thinking.and_then(portable_reasoning);
        Ok(generation)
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
