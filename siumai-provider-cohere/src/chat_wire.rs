//! Encoding and decoding for Cohere's native Chat API (v2).

use std::collections::{BTreeMap, BTreeSet};

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    Citation, ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageRequest, LanguageResponse, LanguageTermination, MediaData,
    MediaPart, MessageRole, ModelId, PartialLanguageOutput, PartialLanguageOutputPart,
    ReasoningEffort, ToolCall, ToolChoice, ToolOutcome, ToolResultPart, Usage, UsageValue,
};

use super::chat_limits::{
    CitationBudget, JsonBudget, MAX_SCHEMA_DEPTH, validate_output_schema, validate_tool_plan,
};
use super::provider_options::{
    CohereChatOptions, CohereResponseFormat, CohereThinking, CohereToolPlan,
};
use siumai_compat_core::http::decode_json;

pub(super) fn encode_request(
    model: &ModelId,
    mut request: LanguageRequest,
    mut options: CohereChatOptions,
    stream: bool,
    tools_disabled: bool,
) -> Result<Value, Error> {
    if tools_disabled {
        request.tools.clear();
        request.tool_choice = None;
        options.strict_tools = None;
    }
    for message in &mut request.messages {
        if message.role() == MessageRole::Assistant {
            message
                .content_mut()
                .retain(|part| !matches!(part.content(), ContentPart::Citation(_)));
        }
    }
    request
        .validate()
        .map_err(|source| invalid("invalid Cohere Chat request").with_source(source))?;
    if request.messages.is_empty() {
        return Err(invalid("Cohere Chat requires at least one message"));
    }
    let generation = &request.generation;
    if generation
        .top_p
        .is_some_and(|p| !(0.01..=0.99).contains(&p))
    {
        return Err(invalid("Cohere Chat p must be between 0.01 and 0.99"));
    }
    if generation.max_output_tokens == Some(0) || generation.stop_sequences.len() > 5 {
        return Err(invalid(
            "Cohere Chat requires positive max_tokens and at most five stop sequences",
        ));
    }
    let messages = encode_messages(&request)?;
    let mut body = json!({ "model": model.as_str(), "messages": messages, "stream": stream });
    let has_tools = !request.tools.is_empty();
    let has_documents = options
        .documents
        .as_ref()
        .is_some_and(|documents| !documents.is_empty());
    if has_tools {
        if options.strict_tools == Some(true) {
            validate_strict_tools(&request)?;
        }
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                if tool
                    .annotations()
                    .namespaces()
                    .any(|ns| ns.as_str() == "cohere")
                {
                    return Err(unsupported("Cohere Chat does not support tool annotations"));
                }
                if !tool.input_schema().is_object() {
                    return Err(invalid(
                        "Cohere Chat tool parameters must be a JSON Schema object",
                    ));
                }
                let mut function = json!({"name": tool.name(), "parameters": tool.input_schema()});
                if let Some(description) = tool.description() {
                    function["description"] = json!(description);
                }
                Ok(json!({"type": "function", "function": function}))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        body["tools"] = json!(tools);
    }
    match request.tool_choice {
        None | Some(ToolChoice::Auto) => {}
        Some(ToolChoice::None) if has_tools => body["tool_choice"] = json!("NONE"),
        Some(ToolChoice::None) => {}
        Some(ToolChoice::Required) if has_tools => body["tool_choice"] = json!("REQUIRED"),
        Some(ToolChoice::Required) => {
            return Err(invalid(
                "Cohere Chat requires tools for REQUIRED tool choice",
            ));
        }
        _ => {
            return Err(unsupported(
                "Cohere Chat does not support named tool choice",
            ));
        }
    }
    if options.strict_tools == Some(true) && !has_tools {
        return Err(invalid(
            "Cohere Chat strict_tools requires tool declarations",
        ));
    }
    if let Some(output) = request.structured_output.take() {
        if output.schema.get("type").and_then(Value::as_str) != Some("object") {
            return Err(unsupported(
                "Cohere Chat structured output requires an object schema",
            ));
        }
        validate_output_schema(&output.schema).map_err(invalid)?;
        let format = CohereResponseFormat::JsonObject {
            json_schema: Some(output.schema),
        };
        if options
            .response_format
            .as_ref()
            .is_some_and(|typed| typed != &format)
        {
            return Err(invalid(
                "Cohere Chat response format conflicts with structured output",
            ));
        }
        options.response_format = Some(format);
    }
    if (has_tools || has_documents)
        && (options.response_format.is_some() || options.safety_mode.is_some())
    {
        return Err(unsupported(
            "Cohere Chat response format and safety mode cannot be combined with tools or documents",
        ));
    }
    let thinking = resolve_thinking(generation.reasoning, options.thinking)?;
    let k = resolve_k(generation.top_k, options.k)?;
    let frequency_penalty = resolve_unit_penalty(
        "frequency_penalty",
        generation.frequency_penalty,
        options.frequency_penalty,
    )?;
    let presence_penalty = resolve_unit_penalty(
        "presence_penalty",
        generation.presence_penalty,
        options.presence_penalty,
    )?;
    insert_optional(&mut body, "temperature", generation.temperature);
    insert_optional(&mut body, "p", generation.top_p);
    insert_optional(&mut body, "k", k);
    insert_optional(&mut body, "max_tokens", generation.max_output_tokens);
    insert_optional(&mut body, "seed", generation.seed);
    if !generation.stop_sequences.is_empty() {
        body["stop_sequences"] = json!(generation.stop_sequences);
    }
    insert_optional(&mut body, "frequency_penalty", frequency_penalty);
    insert_optional(&mut body, "presence_penalty", presence_penalty);
    insert_optional(&mut body, "thinking", thinking);
    insert_optional(&mut body, "safety_mode", options.safety_mode);
    insert_optional(&mut body, "citation_options", options.citation_options);
    if let Some(format) = options.response_format {
        body["response_format"] = match format {
            CohereResponseFormat::Text => json!({"type": "text"}),
            CohereResponseFormat::JsonObject { json_schema } => {
                let mut format = json!({"type": "json_object"});
                if let Some(schema) = json_schema {
                    format["json_schema"] = schema;
                }
                format
            }
        };
    }
    if has_documents {
        insert_optional(&mut body, "documents", options.documents);
    }
    if has_tools {
        insert_optional(&mut body, "strict_tools", options.strict_tools);
    }
    insert_optional(&mut body, "logprobs", options.logprobs);
    insert_optional(&mut body, "priority", options.priority);
    Ok(body)
}

fn validate_strict_tools(request: &LanguageRequest) -> Result<(), Error> {
    let mut fields = 0;
    for tool in &request.tools {
        let schema = tool.input_schema();
        if schema.get("type").and_then(Value::as_str) != Some("object")
            || schema
                .get("required")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
        {
            return Err(invalid(
                "Cohere strict_tools requires an object schema with a required parameter for each tool",
            ));
        }
        count_strict_fields(schema, MAX_SCHEMA_DEPTH, &mut fields)?;
        JsonBudget::new(usize::MAX)
            .charge_value(schema, MAX_SCHEMA_DEPTH)
            .map_err(invalid)?;
    }
    Ok(())
}

fn count_strict_fields(schema: &Value, depth: usize, fields: &mut usize) -> Result<(), Error> {
    let child_depth = depth
        .checked_sub(1)
        .ok_or_else(|| invalid("Cohere strict_tools schema exceeds its nesting limit"))?;
    let Some(schema) = schema.as_object() else {
        return Ok(());
    };
    for (keyword, value) in schema {
        match keyword.as_str() {
            "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas"
            | "dependencies" => {
                if let Some(schemas) = value.as_object() {
                    if keyword == "properties" {
                        *fields = fields.saturating_add(schemas.len());
                        if *fields > 200 {
                            return Err(invalid(
                                "Cohere strict_tools allows at most 200 fields across all tools",
                            ));
                        }
                    }
                    for child in schemas.values() {
                        count_strict_fields(child, child_depth, fields)?;
                    }
                }
            }
            "allOf" | "anyOf" | "oneOf" | "prefixItems" | "items" if value.is_array() => {
                for child in value.as_array().into_iter().flatten() {
                    count_strict_fields(child, child_depth, fields)?;
                }
            }
            "items"
            | "additionalItems"
            | "additionalProperties"
            | "unevaluatedItems"
            | "unevaluatedProperties"
            | "contains"
            | "propertyNames"
            | "not"
            | "if"
            | "then"
            | "else"
            | "contentSchema" => count_strict_fields(value, child_depth, fields)?,
            _ => {}
        }
    }
    Ok(())
}

fn insert_optional<T: serde::Serialize>(body: &mut Value, field: &str, value: Option<T>) {
    if let Some(value) = value {
        body[field] = json!(value);
    }
}

fn resolve_k(portable: Option<u32>, typed: Option<u32>) -> Result<Option<u32>, Error> {
    if portable.is_some_and(|value| value > 500) {
        return Err(invalid("Cohere Chat k must be between 0 and 500"));
    }
    if let (Some(portable), Some(typed)) = (portable, typed)
        && portable != typed
    {
        return Err(invalid("Cohere Chat k conflicts with portable top_k"));
    }
    Ok(typed.or(portable))
}

fn resolve_unit_penalty(
    name: &'static str,
    portable: Option<f64>,
    typed: Option<f64>,
) -> Result<Option<f64>, Error> {
    if portable.is_some_and(|value| !(0.0..=1.0).contains(&value)) {
        return Err(invalid(if name == "frequency_penalty" {
            "Cohere Chat frequency_penalty must be between 0 and 1"
        } else {
            "Cohere Chat presence_penalty must be between 0 and 1"
        }));
    }
    if let (Some(portable), Some(typed)) = (portable, typed)
        && portable != typed
    {
        return Err(invalid(if name == "frequency_penalty" {
            "Cohere Chat frequency_penalty conflicts with portable frequency_penalty"
        } else {
            "Cohere Chat presence_penalty conflicts with portable presence_penalty"
        }));
    }
    Ok(typed.or(portable))
}

fn resolve_thinking(
    reasoning: Option<ReasoningEffort>,
    typed: Option<CohereThinking>,
) -> Result<Option<CohereThinking>, Error> {
    let Some(reasoning) = reasoning else {
        return Ok(typed);
    };
    let enable = reasoning != ReasoningEffort::None;
    if let Some(typed) = typed {
        if enable != matches!(typed, CohereThinking::Enabled { .. }) {
            return Err(invalid(
                "Cohere thinking conflicts with portable reasoning effort",
            ));
        }
        return Ok(Some(typed));
    }
    Ok(Some(if enable {
        CohereThinking::Enabled { token_budget: None }
    } else {
        CohereThinking::Disabled
    }))
}

fn encode_messages(request: &LanguageRequest) -> Result<Vec<Value>, Error> {
    let mut messages = Vec::new();
    for message in &request.messages {
        let plan = message
            .annotations()
            .decode::<CohereToolPlan>()
            .map_err(|source| invalid("invalid Cohere assistant annotation").with_source(source))?;
        if plan.is_some() && message.role() != MessageRole::Assistant {
            return Err(invalid(
                "Cohere tool_plan is only valid on assistant messages",
            ));
        }
        let mut content = Vec::new();
        let mut calls = Vec::new();
        for part in message.content() {
            if part
                .annotations()
                .namespaces()
                .any(|ns| ns.as_str() == "cohere")
            {
                return Err(unsupported(
                    "Cohere Chat does not support content annotations",
                ));
            }
            match part.content() {
                ContentPart::Text { text } => content.push(json!({"type": "text", "text": text})),
                ContentPart::Reasoning { text } => {
                    content.push(json!({"type": "thinking", "thinking": text}))
                }
                ContentPart::Media(media)
                    if message.role() == MessageRole::User
                        && media.media_type.starts_with("image/") =>
                {
                    let url = encode_image_url(media)?;
                    content.push(json!({"type": "image_url", "image_url": {"url": url}}));
                }
                ContentPart::ToolCall(call) => {
                    validate_historical_tool_owner(call.owner())?;
                    let arguments =
                        serde_json::to_string(call.arguments()).map_err(json_encode_error)?;
                    calls.push(json!({"id": call.id(), "type": "function", "function": {"name": call.name(), "arguments": arguments}}));
                }
                ContentPart::ToolResult(result) => {
                    if result.call_id.trim().is_empty()
                        || result.call_id.len() > 512
                        || result.call_id.chars().any(char::is_control)
                    {
                        return Err(invalid("Cohere tool message requires a valid tool_call_id"));
                    }
                    let content = encode_tool_outcome(&result.outcome)?;
                    messages.push(
                        json!({"role": "tool", "tool_call_id": result.call_id, "content": content}),
                    );
                }
                _ => return Err(unsupported("Cohere Chat cannot encode this content part")),
            }
        }
        match message.role() {
            MessageRole::System | MessageRole::User => {
                if content.is_empty() {
                    return Err(invalid("Cohere system and user messages require content"));
                }
                let role = if message.role() == MessageRole::System {
                    "system"
                } else {
                    "user"
                };
                messages.push(json!({"role": role, "content": content}));
            }
            MessageRole::Assistant => {
                let mut assistant = json!({"role": "assistant"});
                if !content.is_empty() {
                    assistant["content"] = json!(content);
                }
                if !calls.is_empty() {
                    assistant["tool_calls"] = json!(calls);
                }
                if let Some(plan) = plan {
                    if assistant.get("tool_calls").is_none() {
                        return Err(invalid(
                            "Cohere tool_plan requires tool calls on the same assistant message",
                        ));
                    }
                    assistant["tool_plan"] = Value::String(plan.tool_plan);
                }
                messages.push(assistant);
            }
            MessageRole::Tool if message.content().is_empty() => {
                return Err(invalid("Cohere tool message requires a tool result"));
            }
            MessageRole::Tool => {}
            _ => return Err(unsupported("Cohere Chat cannot encode this message role")),
        }
    }
    Ok(messages)
}

pub(super) fn validate_historical_tool_owner(owner: &ExecutionOwner) -> Result<(), Error> {
    if !matches!(owner, ExecutionOwner::Local) {
        return Err(unsupported(
            "Cohere Chat can only replay local function calls",
        ));
    }
    Ok(())
}

const MAX_INLINE_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_TOOL_RESULT_PARTS: usize = 128;

fn valid_image_media_type(media_type: &str) -> Result<String, Error> {
    let essence = media_type.split(';').next().unwrap_or_default().trim();
    let Some(subtype) = essence
        .strip_prefix("image/")
        .or_else(|| essence.strip_prefix("IMAGE/"))
    else {
        return Err(invalid(
            "Cohere Chat image media type must start with image/",
        ));
    };
    let valid_subtype = !subtype.is_empty()
        && subtype.len() <= 127
        && subtype
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'+' | b'_'));
    if !valid_subtype {
        return Err(invalid(
            "Cohere Chat image media type has an invalid subtype",
        ));
    }
    Ok(format!("image/{}", subtype.to_ascii_lowercase()))
}

fn encode_image_url(media: &MediaPart) -> Result<String, Error> {
    match &media.data {
        MediaData::Url(url) => {
            if url.trim().is_empty() {
                return Err(invalid("Cohere Chat image URL must not be empty"));
            }
            Ok(url.clone())
        }
        MediaData::Bytes(bytes) => {
            if bytes.is_empty() {
                return Err(invalid("Cohere Chat image bytes must not be empty"));
            }
            if bytes.len() > MAX_INLINE_IMAGE_BYTES {
                return Err(invalid(
                    "Cohere Chat inline image bytes exceed the 20 MiB limit",
                ));
            }
            let essence = valid_image_media_type(&media.media_type)?;
            Ok(format!("data:{essence};base64,{}", STANDARD.encode(bytes)))
        }
        _ => Err(unsupported("Cohere Chat cannot encode this image source")),
    }
}

fn encode_tool_outcome(outcome: &ToolOutcome) -> Result<Value, Error> {
    match outcome {
        ToolOutcome::Success { value } => {
            let text = serde_json::to_string(value).map_err(json_encode_error)?;
            Ok(if value.is_object() {
                json!(text)
            } else {
                json!([{"type": "text", "text": text}])
            })
        }
        ToolOutcome::Parts { parts } => {
            if parts.is_empty() {
                return Err(invalid("Cohere tool result parts must not be empty"));
            }
            if parts.len() > MAX_TOOL_RESULT_PARTS {
                return Err(invalid(
                    "Cohere tool result parts exceed the maximum part limit",
                ));
            }
            let mut items = Vec::with_capacity(parts.len());
            for part in parts {
                items.push(match part {
                    ToolResultPart::Text { text } => json!({"type": "text", "text": text}),
                    ToolResultPart::Json { value } => {
                        if value.is_object() {
                            json!({"type": "document", "document": {"data": value}})
                        } else {
                            let text = serde_json::to_string(value).map_err(json_encode_error)?;
                            json!({"type": "text", "text": text})
                        }
                    }
                    ToolResultPart::Media(media)
                        if media
                            .media_type
                            .trim_start()
                            .to_ascii_lowercase()
                            .starts_with("image/") =>
                    {
                        let url = encode_image_url(media)?;
                        json!({"type": "image_url", "image_url": {"url": url}})
                    }
                    _ => {
                        return Err(unsupported(
                            "Cohere Chat tool result cannot encode this content part",
                        ));
                    }
                });
            }
            Ok(Value::Array(items))
        }
        other => {
            let text = serde_json::to_string(other).map_err(json_encode_error)?;
            Ok(json!(text))
        }
    }
}

#[derive(Deserialize)]
struct ChatResponse {
    id: String,
    finish_reason: String,
    message: AssistantMessage,
    usage: Option<Value>,
    logprobs: Option<Vec<WireLogprobs>>,
}

#[derive(Deserialize, Serialize)]
struct WireLogprobs {
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_ids: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<Vec<f64>>,
}

pub(super) struct ChatLogprobs {
    entries: Vec<Value>,
    budget: JsonBudget,
}

impl Default for ChatLogprobs {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            budget: JsonBudget::new(1024 * 1024),
        }
    }
}

impl ChatLogprobs {
    pub(super) fn push_wire(&mut self, wire: &Value) -> Result<(), Error> {
        let entry = WireLogprobs::deserialize(wire)
            .map_err(|_| protocol("Cohere Chat returned invalid token log probabilities"))?;
        self.push(entry)
    }

    fn push(&mut self, entry: WireLogprobs) -> Result<(), Error> {
        let entry = serde_json::to_value(entry)
            .map_err(|_| protocol("Cohere Chat token log probabilities could not be retained"))?;
        self.budget.charge_value(&entry, 4).map_err(|_| {
            Error::new(
                ErrorKind::ResponseLimit,
                "Cohere Chat token log probabilities exceed their byte limit",
            )
        })?;
        self.entries.push(entry);
        Ok(())
    }
}

#[derive(Deserialize)]
struct AssistantMessage {
    role: String,
    content: Option<Vec<ChatContent>>,
    tool_calls: Option<Vec<WireToolCall>>,
    tool_plan: Option<String>,
    citations: Option<Vec<WireCitation>>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum ChatContent {
    Text { text: String },
    Thinking { thinking: String },
}

impl From<ChatContent> for ContentPart {
    fn from(content: ChatContent) -> Self {
        match content {
            ChatContent::Text { text } => Self::Text { text },
            ChatContent::Thinking { thinking } => Self::Reasoning { text: thinking },
        }
    }
}

#[derive(Deserialize)]
pub(super) struct WireToolCall {
    pub(super) id: String,
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) function: WireFunction,
}

#[derive(Deserialize)]
pub(super) struct WireFunction {
    pub(super) name: String,
    #[serde(default)]
    pub(super) arguments: Option<String>,
}

impl WireToolCall {
    pub(super) fn validate_identity(&self) -> Result<(), Error> {
        if self.kind != "function" {
            return Err(protocol(
                "Cohere Chat returned an unsupported tool call type",
            ));
        }
        ToolCall::local(&self.id, &self.function.name, json!({})).map_err(|source| {
            protocol("Cohere Chat returned an invalid tool identity").with_source(source)
        })?;
        Ok(())
    }

    pub(super) fn into_call(self) -> Result<ToolCall, Error> {
        if self.kind != "function" {
            return Err(protocol(
                "Cohere Chat returned an unsupported tool call type",
            ));
        }
        let arguments = self
            .function
            .arguments
            .as_deref()
            .unwrap_or_default()
            .trim();
        if arguments.len() > siumai_core::DEFAULT_TOOL_INPUT_BYTE_LIMIT {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Cohere Chat tool input exceeds the configured contract limit",
            ));
        }
        // Cohere can omit the argument string or send `"null"` for parameterless calls.
        let arguments = if arguments.is_empty() {
            json!({})
        } else {
            let parsed: Value = decode_json(
                arguments.as_bytes(),
                "Cohere Chat returned invalid tool arguments",
            )?;
            if parsed.is_null() { json!({}) } else { parsed }
        };
        ToolCall::local(self.id, self.function.name, arguments).map_err(|source| {
            protocol("Cohere Chat returned an invalid tool call").with_source(source)
        })
    }
}

#[derive(Deserialize)]
pub(super) struct WireCitation {
    start: Option<u64>,
    end: Option<u64>,
    sources: Option<Vec<Value>>,
    text: Option<String>,
    content_index: Option<u64>,
    #[serde(rename = "type")]
    kind: Option<String>,
}

impl WireCitation {
    pub(super) fn into_citations(
        mut self,
        budget: &mut CitationBudget,
    ) -> Result<Vec<Citation>, Error> {
        let mut sources = self.sources.take().unwrap_or_default();
        budget.reserve_sources(sources.len().max(1))?;
        if sources.is_empty() {
            sources.push(Value::Null);
        }
        for (index, source) in sources.iter().enumerate() {
            let (id, title, url) = citation_source_fields(source);
            let text = if index == 0 {
                self.text.as_deref()
            } else {
                None
            };
            budget.reserve_bytes(source, [Some(id), title, url, text, self.kind.as_deref()])?;
        }
        Ok(sources
            .into_iter()
            .map(|source| {
                let (id, title, url) = citation_source_fields(&source);
                let source_id = id.to_owned();
                let title = title.map(str::to_owned);
                let url = url.map(str::to_owned);
                let metadata = Map::from_iter([
                    ("source".to_owned(), source),
                    (
                        "text".to_owned(),
                        self.text.take().map_or(Value::Null, Value::String),
                    ),
                    ("content_index".to_owned(), json!(self.content_index)),
                    ("type".to_owned(), json!(self.kind)),
                ]);
                Citation {
                    source_id,
                    title,
                    url,
                    start: self.start,
                    end: self.end,
                    provider: BTreeMap::from([("cohere".to_owned(), Value::Object(metadata))]),
                }
            })
            .collect())
    }
}

fn citation_source_fields(source: &Value) -> (&str, Option<&str>, Option<&str>) {
    let document = source.get("document").or_else(|| source.get("tool_output"));
    let title = document
        .and_then(|doc| doc.get("title"))
        .and_then(Value::as_str);
    let url = document
        .and_then(|doc| doc.get("url"))
        .and_then(Value::as_str);
    let id = source.get("id").and_then(Value::as_str).unwrap_or_default();
    (id, title, url)
}

pub(super) fn decode_response(body: &[u8], model: &ModelId) -> Result<LanguageResponse, Error> {
    let response: ChatResponse = decode_json(body, "Cohere returned an invalid Chat response")?;
    if response.message.role != "assistant" || response.id.is_empty() {
        return Err(protocol(
            "Cohere Chat returned an invalid assistant message or response ID",
        ));
    }
    if let Some(plan) = &response.message.tool_plan {
        validate_tool_plan(plan.len())
            .map_err(|reason| Error::new(ErrorKind::ResponseLimit, reason))?;
    }
    let usage = decode_usage(response.usage.as_ref());
    let mut content: Vec<ContentPart> = response
        .message
        .content
        .unwrap_or_default()
        .into_iter()
        .map(Into::into)
        .collect();
    let termination = match termination(&response.finish_reason) {
        Ok(termination) => termination,
        Err(error) => {
            let mut partial: Vec<_> = content
                .into_iter()
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(PartialLanguageOutputPart::Text { text }),
                    ContentPart::Reasoning { text } => {
                        Some(PartialLanguageOutputPart::Reasoning { text })
                    }
                    _ => None,
                })
                .collect();
            if let Some(text) = response.message.tool_plan {
                partial.push(PartialLanguageOutputPart::Reasoning { text });
            }
            return Err(match PartialLanguageOutput::new(partial, usage) {
                Ok(partial) => error.with_partial(partial),
                Err(_) => error,
            });
        }
    };
    let mut call_ids = BTreeSet::new();
    for call in response.message.tool_calls.unwrap_or_default() {
        let call = call.into_call()?;
        if !call_ids.insert(call.id().to_owned()) {
            return Err(protocol("Cohere Chat returned a duplicate tool call ID"));
        }
        content.push(ContentPart::ToolCall(call));
    }
    let mut citation_budget = CitationBudget::default();
    for citation in response.message.citations.unwrap_or_default() {
        content.extend(
            citation
                .into_citations(&mut citation_budget)?
                .into_iter()
                .map(ContentPart::Citation),
        );
    }
    let mut logprobs = ChatLogprobs::default();
    for entry in response.logprobs.into_iter().flatten() {
        logprobs.push(entry)?;
    }
    build_response(
        Some(response.id),
        model,
        termination,
        content,
        usage,
        response.message.tool_plan,
        logprobs,
    )
}

pub(super) fn build_response(
    id: Option<String>,
    model: &ModelId,
    termination: LanguageTermination,
    content: Vec<ContentPart>,
    usage: Usage,
    tool_plan: Option<String>,
    logprobs: ChatLogprobs,
) -> Result<LanguageResponse, Error> {
    let mut response = LanguageResponse::new(termination, content, usage)
        .map_err(|source| protocol("invalid canonical Cohere Chat response").with_source(source))?
        .with_model(model.clone());
    if let Some(id) = id {
        response = response.with_id(id);
    }
    let mut metadata = Map::new();
    if let Some(plan) = tool_plan {
        metadata.insert("tool_plan".to_string(), Value::String(plan));
    }
    if !logprobs.entries.is_empty() {
        metadata.insert("logprobs".to_string(), Value::Array(logprobs.entries));
    }
    if !metadata.is_empty() {
        response = response.with_provider_metadata(BTreeMap::from([(
            "cohere".to_owned(),
            Value::Object(metadata),
        )]));
    }
    Ok(response)
}

pub(super) fn termination(reason: &str) -> Result<LanguageTermination, Error> {
    match reason {
        "COMPLETE" | "STOP_SEQUENCE" => Ok(LanguageTermination::Completed(
            LanguageCompletionReason::Stop,
        )),
        "TOOL_CALL" => Ok(LanguageTermination::Completed(
            LanguageCompletionReason::ToolCalls,
        )),
        "MAX_TOKENS" => Ok(LanguageTermination::Incomplete(
            LanguageIncompleteReason::MaxOutputTokens,
        )),
        "ERROR" => Err(Error::new(
            ErrorKind::Provider,
            "Cohere Chat generation failed",
        )),
        "TIMEOUT" => Err(Error::new(
            ErrorKind::Timeout,
            "Cohere Chat generation timed out",
        )),
        other if other.trim().is_empty() => {
            Err(protocol("Cohere Chat returned an empty finish reason"))
        }
        other => Ok(LanguageTermination::Completed(
            LanguageCompletionReason::Other(other.to_owned()),
        )),
    }
}

pub(super) fn decode_usage(usage: Option<&Value>) -> Usage {
    let Some(usage) = usage else {
        return Usage::default();
    };
    let input = token_count(usage.pointer("/tokens/input_tokens"));
    let output = token_count(usage.pointer("/tokens/output_tokens"));
    let mut decoded = Usage::default()
        .with_input_tokens(input)
        .with_output_tokens(output)
        .with_total_tokens(input.checked_add(output))
        .with_cache_read_tokens(token_count(usage.get("cached_tokens")));
    if let Some(billed) = usage.get("billed_units").filter(|value| !value.is_null()) {
        decoded = decoded.with_provider_value("cohere_billed_units", billed.clone());
    }
    decoded
}

fn token_count(value: Option<&Value>) -> UsageValue {
    value
        .and_then(|value| {
            value.as_u64().or_else(|| {
                let count = value.as_f64()?;
                (count >= 0.0 && count < u64::MAX as f64 && count.fract() == 0.0)
                    .then_some(count as u64)
            })
        })
        .into()
}

fn json_encode_error(source: serde_json::Error) -> Error {
    invalid("Cohere Chat could not encode request JSON").with_source(source)
}

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

fn unsupported(message: &'static str) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

pub(super) fn protocol(message: &'static str) -> Error {
    Error::new(ErrorKind::Protocol, message)
}
