//! Inbound OpenAI Responses request projection.

use std::fmt;

use serde::Deserialize;
use serde_json::Value;
use siumai_core::{
    ContentPart, Error, GenerationConfig, LanguageRequest, Message, MessagePart, MessageRole,
    ModelId,
};

use crate::inbound::{
    MAX_CONTENT_PARTS, MAX_FUNCTION_TOOLS, MAX_INPUT_ITEMS, ToolHistory, array, check_count,
    decode_body, file, function_tool, image, invalid, message_role, model, object, optional,
    optional_string, reasoning_effort, refusal_part, required, required_string, structured_output,
    text_output, tool_choice, unsupported, validate_request,
};

/// One decoded Responses request and its OpenAI-specific call controls.
///
/// Conversation continuation remains a caller concern. A function result whose call is absent
/// from the input has an empty canonical name and retains its original call ID.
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
    input: Option<Value>,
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
}

#[derive(Deserialize)]
struct TextWire {
    format: Option<Value>,
}

/// Decode the canonical controls, input items, and function tools in a Responses request.
///
/// Images and files may use HTTP(S) URLs or bounded inline base64 data. Provider-hosted file
/// IDs and hosted tool definitions require native handling. Reasoning items contribute their
/// public summary text to history.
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
    let model = model(wire.model)?;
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
    match wire.input.as_ref() {
        Some(Value::String(text)) => messages.push(Message::user(text)),
        Some(items) => {
            let mut history = ToolHistory::default();
            for item in array(items, MAX_INPUT_ITEMS)? {
                if let Some(message) = decode_item(item, &mut history)? {
                    messages.push(message);
                }
            }
        }
        None => {}
    }
    let mut request = LanguageRequest::new(messages);
    request.generation = GenerationConfig {
        max_output_tokens: wire.max_output_tokens,
        temperature: wire.temperature,
        top_p: wire.top_p,
        reasoning: wire
            .reasoning
            .as_ref()
            .and_then(|value| value.effort.as_deref())
            .map(reasoning_effort)
            .transpose()?,
        ..GenerationConfig::default()
    };
    for tool in bounded_tools(wire.tools)? {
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

fn bounded_tools(tools: Option<Vec<Value>>) -> Result<Vec<Value>, Error> {
    let tools = tools.unwrap_or_default();
    check_count(tools.len(), MAX_FUNCTION_TOOLS)?;
    Ok(tools)
}

fn decode_item(item: &Value, history: &mut ToolHistory) -> Result<Option<Message>, Error> {
    let fields = object(item)?;
    let kind = match fields.get("type") {
        None if fields.contains_key("role") => "message",
        _ => required_string(fields, "type")?,
    };
    let message = match kind {
        "message" => {
            let role = message_role(required_string(fields, "role")?)?;
            if role == MessageRole::Tool {
                return Err(invalid(
                    "OpenAI Responses tool history requires a function_call_output item",
                ));
            }
            let content = required(fields, "content")?;
            if let Some(text) = content.as_str() {
                Message::text(role, text)
            } else {
                let parts = array(content, MAX_CONTENT_PARTS)?
                    .iter()
                    .map(|part| message_part(role, part))
                    .collect::<Result<Vec<_>, _>>()?;
                Message::new(role, parts)
            }
        }
        "function_call" => {
            if optional(fields, "namespace").is_some() || optional(fields, "caller").is_some() {
                return Err(unsupported(
                    "OpenAI function history requires provider-native call routing",
                ));
            }
            match optional_string(fields, "status")? {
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
                    required_string(fields, "call_id")?,
                    required_string(fields, "name")?,
                    required_string(fields, "arguments")?,
                )?],
            )
        }
        "function_call_output" => {
            let output = text_output(required(fields, "output")?, "input_text")?;
            Message::tool_result(history.result(
                required_string(fields, "call_id")?,
                None,
                output,
            )?)
        }
        "reasoning" => {
            let Some(summary) = optional(fields, "summary") else {
                return Ok(None);
            };
            let parts = array(summary, MAX_CONTENT_PARTS)?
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
        _ => {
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
        _ => Err(unsupported(
            "OpenAI Responses message contained an unsupported content type",
        )),
    }
}
