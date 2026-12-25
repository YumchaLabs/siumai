//! Inbound OpenAI Responses request projection.
//!
//! Request fields follow the [Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create)
//! (checked 2026-12-12).

use std::fmt;

use serde::de::{IgnoredAny, MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use siumai_core::{
    ContentPart, Error, GenerationConfig, LanguageRequest, Message, MessagePart, MessageRole,
    ModelId,
};

use super::content::ResponsesMessagePhase;
use crate::inbound::{
    ContentWire, MAX_CONTENT_PARTS, MAX_FUNCTION_TOOLS, MAX_INPUT_ITEMS, TextOrArray, ToolHistory,
    decode_body, deserialize_optional_array, file, function_tool, image, invalid, message_role,
    model, object, optional, optional_string, reasoning_effort, refusal_part, required_string,
    structured_output, text_output, tool_choice, unsupported, validate_request,
};

/// One decoded Responses request and its OpenAI-specific call controls.
///
/// A function result without a preceding call in `input` requires `previous_response_id`.
/// It retains its call ID and has an empty canonical name for the caller to resolve.
pub struct DecodedResponsesRequest {
    pub model: ModelId,
    pub request: LanguageRequest,
    pub stream: bool,
    pub previous_response_id: Option<String>,
    pub store: Option<bool>,
    pub service_tier: Option<String>,
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_retention: Option<String>,
    pub parallel_tool_calls: Option<bool>,
    pub reasoning_summary: Option<String>,
}

impl fmt::Debug for DecodedResponsesRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecodedResponsesRequest")
            .field("messages", &self.request.messages.len())
            .field("tools", &self.request.tools.len())
            .field("stream", &self.stream)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct RequestWire {
    model: String,
    input: Option<TextOrArray<InputItem, MAX_INPUT_ITEMS>>,
    instructions: Option<String>,
    stream: Option<bool>,
    previous_response_id: Option<String>,
    store: Option<bool>,
    service_tier: Option<String>,
    prompt_cache_key: Option<String>,
    prompt_cache_retention: Option<String>,
    parallel_tool_calls: Option<bool>,
    max_output_tokens: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    reasoning: Option<ReasoningWire>,
    text: Option<TextWire>,
    #[serde(
        default,
        deserialize_with = "deserialize_optional_array::<_, _, MAX_FUNCTION_TOOLS>"
    )]
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    background: Option<bool>,
    conversation: Option<Value>,
    prompt: Option<Value>,
    truncation: Option<String>,
}

#[derive(Deserialize)]
struct ReasoningWire {
    effort: Option<String>,
    summary: Option<String>,
    deadline: Option<IgnoredAny>,
    experimental: Option<IgnoredAny>,
}

#[derive(Deserialize)]
struct TextWire {
    format: Option<Value>,
}

struct InputItem(ItemWire);

impl<'de> Deserialize<'de> for InputItem {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ItemVisitor;

        impl<'de> Visitor<'de> for ItemVisitor {
            type Value = InputItem;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an OpenAI Responses input item object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                ItemWire::deserialize(MapAccessDeserializer::new(map)).map(InputItem)
            }
        }

        deserializer.deserialize_map(ItemVisitor)
    }
}

#[derive(Deserialize)]
struct ItemWire {
    #[serde(default, rename = "type")]
    kind: ItemKind,
    role: Option<String>,
    content: Option<ContentWire>,
    phase: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    arguments: Option<String>,
    status: Option<String>,
    namespace: Option<IgnoredAny>,
    caller: Option<IgnoredAny>,
    output: Option<ContentWire>,
    #[serde(
        default,
        deserialize_with = "deserialize_optional_array::<_, _, MAX_CONTENT_PARTS>"
    )]
    summary: Option<Vec<Value>>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ItemKind {
    #[default]
    Message,
    FunctionCall,
    FunctionCallOutput,
    Reasoning,
    #[serde(other)]
    Unsupported,
}

/// Decode the canonical controls, input items, and function tools in a Responses request.
///
/// Images and files may use HTTP(S) URLs or bounded inline base64 data. Provider-hosted file
/// IDs and hosted tool definitions require native handling. Reasoning items contribute their
/// public summary text to history. Direct audio, video references, and persistent reasoning
/// require native handling.
///
/// ```
/// use siumai_protocol_openai::responses::{ResponsesSseEncoder, decode_responses_request};
///
/// let decoded = decode_responses_request(
///     br#"{"model":"gateway-model","input":"Hello","stream":true}"#,
/// )?;
/// assert!(decoded.stream);
/// assert_eq!(decoded.request.messages.len(), 1);
/// let encoder = ResponsesSseEncoder::new().with_model(decoded.model);
/// assert!(!encoder.terminal_seen());
/// # Ok::<(), siumai_core::Error>(())
/// ```
pub fn decode_responses_request(body: &[u8]) -> Result<DecodedResponsesRequest, Error> {
    let wire: RequestWire = decode_body(body)?;
    if wire
        .reasoning
        .as_ref()
        .is_some_and(|reasoning| reasoning.deadline.is_some() || reasoning.experimental.is_some())
    {
        return Err(unsupported(
            "OpenAI persistent reasoning requires native handling",
        ));
    }
    let model = model(wire.model)?;
    if wire
        .previous_response_id
        .as_deref()
        .is_some_and(|id| id.trim().is_empty() || id.chars().any(char::is_control))
    {
        return Err(invalid("OpenAI previous response ID was invalid"));
    }
    if wire.background == Some(true)
        || wire.conversation.is_some()
        || wire.prompt.is_some()
        || wire
            .truncation
            .as_deref()
            .is_some_and(|value| value != "disabled")
    {
        return Err(unsupported(
            "OpenAI Responses request requires provider-native execution controls",
        ));
    }
    let mut messages = Vec::new();
    if let Some(instructions) = wire.instructions {
        messages.push(Message::system(instructions));
    }
    match wire.input {
        Some(TextOrArray::Text(text)) => messages.push(Message::user(text)),
        Some(TextOrArray::Array(items)) => {
            let mut history = ToolHistory::new(wire.previous_response_id.is_some());
            for InputItem(item) in items {
                if let Some(message) = decode_item(item, &mut history)? {
                    messages.push(message);
                }
            }
        }
        None => {}
    }
    let mut request = LanguageRequest::new(messages);
    let mut generation = GenerationConfig::default();
    generation.max_output_tokens = wire.max_output_tokens;
    generation.temperature = wire.temperature;
    generation.top_p = wire.top_p;
    generation.reasoning = wire
        .reasoning
        .as_ref()
        .and_then(|value| value.effort.as_deref())
        .map(reasoning_effort)
        .transpose()?;
    request.generation = generation;
    for tool in wire.tools.unwrap_or_default() {
        let fields = object(&tool)?;
        if required_string(fields, "type")? != "function" {
            return Err(unsupported(
                "only function tools are portable in OpenAI Responses requests",
            ));
        }
        if [
            "namespace",
            "allowed_callers",
            "defer_loading",
            "output_schema",
        ]
        .iter()
        .any(|key| optional(fields, key).is_some())
        {
            return Err(unsupported(
                "OpenAI function definition requires provider-native options",
            ));
        }
        request.tools.push(function_tool(fields)?);
    }
    request.tool_choice = wire
        .tool_choice
        .as_ref()
        .map(|value| tool_choice(value, false))
        .transpose()?;
    if let Some(format) = wire.text.and_then(|text| text.format) {
        request.structured_output = structured_output(&format, false)?;
    }
    validate_request(&request)?;
    Ok(DecodedResponsesRequest {
        model,
        request,
        stream: wire.stream.unwrap_or(false),
        previous_response_id: wire.previous_response_id,
        store: wire.store,
        service_tier: wire.service_tier,
        prompt_cache_key: wire.prompt_cache_key,
        prompt_cache_retention: wire.prompt_cache_retention,
        parallel_tool_calls: wire.parallel_tool_calls,
        reasoning_summary: wire.reasoning.and_then(|value| value.summary),
    })
}

fn required_item_field<T>(value: Option<T>) -> Result<T, Error> {
    value.ok_or_else(|| invalid("OpenAI Responses input item omitted a required field"))
}

fn decode_item(item: ItemWire, history: &mut ToolHistory) -> Result<Option<Message>, Error> {
    let message = match item.kind {
        ItemKind::Message => {
            let role = message_role(required_item_field(item.role.as_deref())?)?;
            if role == MessageRole::Tool {
                return Err(invalid(
                    "OpenAI Responses tool history requires a function_call_output item",
                ));
            }
            let message = match required_item_field(item.content)? {
                TextOrArray::Text(text) => Message::text(role, text),
                TextOrArray::Array(parts) => Message::new(
                    role,
                    parts
                        .iter()
                        .map(|part| message_part(role, part))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            };
            if let Some(phase) = item.phase {
                if role != MessageRole::Assistant {
                    return Err(invalid(
                        "OpenAI Responses message phase requires an assistant message",
                    ));
                }
                let annotation = ResponsesMessagePhase::new(phase)?;
                message
                    .with_provider_annotation(&annotation)
                    .map_err(|source| {
                        invalid("could not retain OpenAI Responses message phase")
                            .with_source(source)
                    })?
            } else {
                message
            }
        }
        ItemKind::FunctionCall => {
            if item.namespace.is_some() || item.caller.is_some() {
                return Err(unsupported(
                    "OpenAI function history requires provider-native call routing",
                ));
            }
            match item.status.as_deref() {
                None | Some("completed") => {}
                Some("in_progress" | "incomplete") => {
                    return Err(unsupported(
                        "unfinished OpenAI function history cannot become a local tool call",
                    ));
                }
                Some(_) => return Err(invalid("OpenAI function history had an invalid status")),
            }
            Message::new(
                MessageRole::Assistant,
                [history.call(
                    required_item_field(item.call_id.as_deref())?,
                    required_item_field(item.name.as_deref())?,
                    required_item_field(item.arguments.as_deref())?,
                )?],
            )
        }
        ItemKind::FunctionCallOutput => {
            let output = text_output(required_item_field(item.output)?, "input_text")?;
            Message::tool_result(history.result(
                required_item_field(item.call_id.as_deref())?,
                None,
                output,
            )?)
        }
        ItemKind::Reasoning => {
            let Some(summary) = item.summary else {
                return Ok(None);
            };
            let parts = summary
                .iter()
                .map(|part| {
                    let fields = object(part)?;
                    if required_string(fields, "type")? != "summary_text" {
                        return Err(unsupported(
                            "OpenAI Responses reasoning summary had an unsupported part type",
                        ));
                    }
                    Ok(ContentPart::Reasoning {
                        text: required_string(fields, "text")?.to_owned(),
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?;
            if parts.is_empty() {
                return Ok(None);
            }
            Message::new(MessageRole::Assistant, parts)
        }
        ItemKind::Unsupported => {
            return Err(unsupported(
                "OpenAI Responses input contained an unsupported item type",
            ));
        }
    };
    Ok(Some(message))
}

fn message_part(role: MessageRole, part: &Value) -> Result<MessagePart, Error> {
    let fields = object(part)?;
    match required_string(fields, "type")? {
        "input_text" => Ok(MessagePart::text(required_string(fields, "text")?)),
        "output_text" if role == MessageRole::Assistant => {
            Ok(MessagePart::text(required_string(fields, "text")?))
        }
        "output_text" => Err(invalid(
            "OpenAI output text history requires an assistant message",
        )),
        "refusal" => refusal_part(role, required_string(fields, "refusal")?.to_owned()),
        "input_image" => {
            let media = match (
                optional_string(fields, "image_url")?,
                optional_string(fields, "file_id")?,
            ) {
                (Some(url), None) => image(url)?,
                (None, Some(_)) => {
                    return Err(unsupported(
                        "OpenAI image file IDs require a provider-native file resolver",
                    ));
                }
                _ => {
                    return Err(invalid(
                        "OpenAI image input requires exactly one image source",
                    ));
                }
            };
            Ok(MessagePart::new(ContentPart::Media(media)))
        }
        "input_file" => Ok(MessagePart::new(ContentPart::Media(file(fields)?))),
        "input_audio" if role != MessageRole::User => Err(invalid(
            "OpenAI Responses audio input requires a user message",
        )),
        "input_audio" | "input_video_reference" => Err(unsupported(
            "OpenAI Responses audio input and video references require native handling",
        )),
        _ => Err(unsupported(
            "OpenAI Responses message contained an unsupported content type",
        )),
    }
}
