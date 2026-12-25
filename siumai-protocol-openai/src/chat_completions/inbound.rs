//! Inbound OpenAI Chat Completions request projection.
//!
//! Request fields follow the [Chat Completions API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
//! (checked 2026-12-07).

use std::fmt;

use serde::Deserialize;
use serde_json::Value;
use siumai_core::{
    ContentPart, Error, GenerationConfig, LanguageRequest, MediaPart, Message, MessagePart,
    MessageRole, ModelId,
};

use crate::inbound::{
    ContentWire, MAX_FUNCTION_TOOLS, MAX_INPUT_ITEMS, TextOrArray, ToolHistory, decode_base64,
    decode_body, deserialize_array, deserialize_optional_array, file, function_tool, image,
    invalid, message_role, model, object, reasoning_effort, refusal_part, required,
    required_string, structured_output, text_output, tool_choice, unsupported, validate_request,
};

/// One decoded Chat Completions request and its OpenAI-specific controls.
pub struct DecodedChatCompletionsRequest {
    pub model: ModelId,
    pub request: LanguageRequest,
    pub stream: bool,
    pub include_usage: bool,
    /// Explicit output storage preference, if supplied by the caller.
    pub store: Option<bool>,
    /// Explicit parallel function calling preference, if supplied by the caller.
    pub parallel_tool_calls: Option<bool>,
}

impl fmt::Debug for DecodedChatCompletionsRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecodedChatCompletionsRequest")
            .field("messages", &self.request.messages.len())
            .field("tools", &self.request.tools.len())
            .field("stream", &self.stream)
            .field("include_usage", &self.include_usage)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct RequestWire {
    model: String,
    #[serde(deserialize_with = "deserialize_array::<_, _, MAX_INPUT_ITEMS>")]
    messages: Vec<MessageWire>,
    stream: Option<bool>,
    stream_options: Option<StreamOptionsWire>,
    store: Option<bool>,
    parallel_tool_calls: Option<bool>,
    #[serde(
        default,
        deserialize_with = "deserialize_optional_array::<_, _, MAX_FUNCTION_TOOLS>"
    )]
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    response_format: Option<Value>,
    reasoning_effort: Option<String>,
    max_completion_tokens: Option<u64>,
    max_tokens: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    stop: Option<TextOrArray<String, 4>>,
    seed: Option<u64>,
    n: Option<u64>,
    modalities: Option<Vec<String>>,
    audio: Option<Value>,
    functions: Option<Value>,
    function_call: Option<Value>,
    logprobs: Option<bool>,
    top_logprobs: Option<u64>,
    logit_bias: Option<Value>,
    prediction: Option<Value>,
    frequency_penalty: Option<f64>,
    presence_penalty: Option<f64>,
}

#[derive(Deserialize)]
struct StreamOptionsWire {
    include_usage: Option<bool>,
}

#[derive(Deserialize)]
struct MessageWire {
    role: String,
    content: Option<ContentWire>,
    name: Option<String>,
    tool_call_id: Option<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_optional_array::<_, _, MAX_FUNCTION_TOOLS>"
    )]
    tool_calls: Option<Vec<super::wire::ToolCallWire>>,
    refusal: Option<String>,
    reasoning_content: Option<Value>,
    reasoning: Option<Value>,
    function_call: Option<Value>,
    audio: Option<Value>,
}

/// Decode a single-choice Chat Completions request with portable message and tool semantics.
///
/// Inline image, audio, and file payloads are decoded under a byte limit. A file ID or assistant
/// audio reference requires native resource handling. Each tool result must match a preceding
/// unanswered function call in the supplied history.
///
/// ```
/// use siumai_protocol_openai::chat_completions::decode_chat_completions_request;
///
/// let decoded = decode_chat_completions_request(
///     br#"{"model":"gateway-model","messages":[{"role":"user","content":"Hello"}]}"#,
/// )?;
/// assert_eq!(decoded.model.as_str(), "gateway-model");
/// assert!(!decoded.stream);
/// assert_eq!(decoded.store, None);
/// assert_eq!(decoded.parallel_tool_calls, None);
/// # Ok::<(), siumai_core::Error>(())
/// ```
pub fn decode_chat_completions_request(
    body: &[u8],
) -> Result<DecodedChatCompletionsRequest, Error> {
    let wire: RequestWire = decode_body(body)?;
    let model = model(wire.model)?;
    if wire.messages.is_empty() || wire.n == Some(0) {
        return Err(invalid(
            "Chat Completions requires messages and at least one choice",
        ));
    }
    if wire.n.is_some_and(|count| count > 1)
        || wire
            .modalities
            .as_ref()
            .is_some_and(|modalities| modalities.as_slice() != ["text"])
        || wire.audio.is_some()
        || wire.functions.is_some()
        || wire.function_call.is_some()
        || wire.logprobs == Some(true)
        || wire.top_logprobs.is_some()
        || wire.logit_bias.is_some()
        || wire.prediction.is_some()
        || wire.frequency_penalty.is_some_and(|value| value != 0.0)
        || wire.presence_penalty.is_some_and(|value| value != 0.0)
    {
        return Err(unsupported(
            "Chat Completions request requires non-portable generation controls",
        ));
    }
    if let (Some(maximum), Some(legacy)) = (wire.max_completion_tokens, wire.max_tokens)
        && maximum != legacy
    {
        return Err(invalid(
            "Chat Completions request provided conflicting token limits",
        ));
    }
    let mut history = ToolHistory::new(false);
    let messages = wire
        .messages
        .into_iter()
        .map(|message| decode_message(message, &mut history))
        .collect::<Result<Vec<_>, _>>()?;
    let mut request = LanguageRequest::new(messages);
    let mut generation = GenerationConfig::default();
    generation.max_output_tokens = wire.max_completion_tokens.or(wire.max_tokens);
    generation.temperature = wire.temperature;
    generation.top_p = wire.top_p;
    generation.stop_sequences = match wire.stop {
        Some(TextOrArray::Text(stop)) => vec![stop],
        Some(TextOrArray::Array(stops)) => stops,
        None => Vec::new(),
    };
    generation.seed = wire.seed;
    generation.reasoning = wire
        .reasoning_effort
        .as_deref()
        .map(reasoning_effort)
        .transpose()?;
    request.generation = generation;
    for tool in wire.tools.unwrap_or_default() {
        let fields = object(&tool)?;
        if required_string(fields, "type")? != "function" {
            return Err(unsupported(
                "only function tools are portable in Chat Completions requests",
            ));
        }
        request
            .tools
            .push(function_tool(object(required(fields, "function")?)?)?);
    }
    request.tool_choice = wire
        .tool_choice
        .as_ref()
        .map(|value| tool_choice(value, true))
        .transpose()?;
    if let Some(format) = &wire.response_format {
        request.structured_output = structured_output(format, true)?;
    }
    validate_request(&request)?;
    Ok(DecodedChatCompletionsRequest {
        model,
        request,
        stream: wire.stream.unwrap_or(false),
        include_usage: wire
            .stream_options
            .and_then(|value| value.include_usage)
            .unwrap_or(false),
        store: wire.store,
        parallel_tool_calls: wire.parallel_tool_calls,
    })
}

fn decode_message(wire: MessageWire, history: &mut ToolHistory) -> Result<Message, Error> {
    let role = message_role(&wire.role)?;
    if wire.function_call.is_some() || wire.audio.is_some() {
        return Err(unsupported(
            "Chat Completions message requires provider-native history",
        ));
    }
    if role != MessageRole::Assistant
        && (wire.tool_calls.is_some()
            || wire.refusal.is_some()
            || wire.reasoning_content.is_some()
            || wire.reasoning.is_some())
    {
        return Err(invalid(
            "Chat Completions assistant fields appeared on another message role",
        ));
    }
    if role == MessageRole::Tool {
        let call_id = wire
            .tool_call_id
            .as_deref()
            .ok_or_else(|| invalid("Chat Completions tool message omitted its call ID"))?;
        let content = wire
            .content
            .ok_or_else(|| invalid("Chat Completions tool message omitted its content"))?;
        return Ok(Message::tool_result(history.result(
            call_id,
            wire.name.as_deref(),
            text_output(content, "text")?,
        )?));
    }
    if wire.tool_call_id.is_some() {
        return Err(invalid(
            "Chat Completions tool result ID appeared on another message role",
        ));
    }
    let mut parts = Vec::new();
    if let Some(text) = [wire.reasoning_content, wire.reasoning]
        .into_iter()
        .flatten()
        .find_map(|value| match value {
            Value::String(text) if !text.is_empty() => Some(text),
            _ => None,
        })
    {
        parts.push(MessagePart::new(ContentPart::Reasoning { text }));
    }
    match wire.content {
        Some(TextOrArray::Text(text)) => parts.push(MessagePart::text(text)),
        Some(TextOrArray::Array(content)) => {
            for part in &content {
                parts.push(decode_part(role, part)?);
            }
        }
        None if role == MessageRole::Assistant => {}
        None => return Err(invalid("Chat Completions message omitted its content")),
    }
    if let Some(reason) = wire.refusal {
        parts.push(refusal_part(role, reason)?);
    }
    for call in wire.tool_calls.unwrap_or_default() {
        if call.kind != "function" {
            return Err(unsupported(
                "only local function calls are portable in Chat Completions history",
            ));
        }
        parts.push(
            history
                .call(&call.id, &call.function.name, &call.function.arguments)?
                .into(),
        );
    }
    if parts.is_empty() && role == MessageRole::Assistant {
        return Err(invalid(
            "Chat Completions assistant message omitted its content and tool calls",
        ));
    }
    Ok(Message::new(role, parts))
}

fn decode_part(role: MessageRole, part: &Value) -> Result<MessagePart, Error> {
    let fields = object(part)?;
    let kind = required_string(fields, "type")?;
    match kind {
        "text" => return Ok(MessagePart::text(required_string(fields, "text")?)),
        "refusal" => return refusal_part(role, required_string(fields, "refusal")?.to_owned()),
        "image_url" | "input_audio" | "file" if role != MessageRole::User => {
            return Err(invalid(
                "Chat Completions media content requires a user message",
            ));
        }
        _ => {}
    }
    let media = match kind {
        "image_url" => image(required_string(
            object(required(fields, "image_url")?)?,
            "url",
        )?)?,
        "input_audio" => {
            let fields = object(required(fields, "input_audio")?)?;
            let media_type = match required_string(fields, "format")? {
                "wav" => "audio/wav",
                "mp3" => "audio/mpeg",
                _ => {
                    return Err(unsupported(
                        "Chat Completions audio input used an unsupported format",
                    ));
                }
            };
            MediaPart::bytes(media_type, decode_base64(required_string(fields, "data")?)?)
        }
        "file" => file(object(required(fields, "file")?)?)?,
        _ => {
            return Err(unsupported(
                "Chat Completions message contained an unsupported content type",
            ));
        }
    };
    Ok(MessagePart::new(ContentPart::Media(media)))
}
