use std::collections::BTreeMap;
use std::fmt;

use base64::Engine;
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentPart, Error, ErrorKind, LanguageRequest, MediaData, Message, MessageRole, ModelId,
    ProviderScope, ToolChoice, ToolOutcome, ToolResultPart,
};

use crate::inbound::{AssistantRefusal, FunctionToolStrict};
use crate::{NoPromptCacheAnnotations, PromptCacheAnnotationResolver};

use super::ChatCompletionsDialect;
use super::dialect::ContentThinkingMode;
use super::reasoning::{
    TOOL_CALL_EXTRA_CONTENT_OPAQUE_KIND, replay_reasoning_details, replay_tool_call_extra_content,
};

pub const CHAT_COMPLETIONS_TARGET: &str = "chat/completions";

const PROTECTED_FIELDS: &[&str] = &[
    "model",
    "messages",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "response_format",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "stop",
    "seed",
    "n",
];

pub fn is_protected_option_field(name: &str) -> bool {
    PROTECTED_FIELDS.contains(&name)
}

/// Protocol-owned Chat Completions request shaping.
#[derive(Clone, Default)]
pub struct ChatRequestEncodingOptions {
    stream: bool,
    extra: BTreeMap<String, Value>,
}

impl fmt::Debug for ChatRequestEncodingOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ChatRequestEncodingOptions")
            .field("stream", &self.stream)
            .field("extra_field_count", &self.extra.len())
            .finish()
    }
}

impl ChatRequestEncodingOptions {
    pub fn new(stream: bool) -> Self {
        Self {
            stream,
            ..Self::default()
        }
    }

    pub fn with_extra(mut self, extra: BTreeMap<String, Value>) -> Self {
        self.extra = extra;
        self
    }
}

pub fn encode_request(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    stream: bool,
    dialect: &ChatCompletionsDialect,
    extra: &BTreeMap<String, Value>,
) -> Result<Value, Error> {
    encode_request_with_options(
        scope,
        model,
        request,
        dialect,
        &ChatRequestEncodingOptions::new(stream).with_extra(extra.clone()),
    )
}

pub fn encode_request_with_options(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    dialect: &ChatCompletionsDialect,
    options: &ChatRequestEncodingOptions,
) -> Result<Value, Error> {
    encode_request_with_options_and_resolver(
        scope,
        model,
        request,
        dialect,
        options,
        &NoPromptCacheAnnotations,
    )
}

/// Encode a Chat Completions request after resolving provider-owned content
/// annotations.
pub fn encode_request_with_options_and_resolver(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    dialect: &ChatCompletionsDialect,
    options: &ChatRequestEncodingOptions,
    resolver: &dyn PromptCacheAnnotationResolver,
) -> Result<Value, Error> {
    dialect
        .validate_reasoning_configuration()
        .map_err(|source| {
            Error::new(
                ErrorKind::Configuration,
                "Chat Completions reasoning dialect configuration is invalid",
            )
            .with_source(source)
        })?;
    request.validate().map_err(|source| {
        Error::new(ErrorKind::InvalidInput, "language request is invalid").with_source(source)
    })?;
    let mut body = Map::new();
    body.insert("model".to_string(), Value::String(model.to_string()));
    body.insert(
        "messages".to_string(),
        Value::Array(encode_messages(
            scope,
            model,
            &request.messages,
            dialect,
            resolver,
        )?),
    );
    body.insert("stream".to_string(), Value::Bool(options.stream));

    if options.stream && dialect.supports_stream_usage() {
        body.insert(
            "stream_options".to_string(),
            json!({ "include_usage": true }),
        );
    }
    if let Some(value) = request.generation.max_output_tokens {
        body.insert(
            dialect.max_output_tokens_field().as_str().to_string(),
            Value::from(value),
        );
    }
    if let Some(value) = request.generation.temperature {
        body.insert("temperature".to_string(), Value::from(value));
    }
    if let Some(value) = request.generation.top_p {
        body.insert("top_p".to_string(), Value::from(value));
    }
    if let Some(value) = request.generation.top_k {
        if !dialect.supports_top_k() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "selected Chat Completions dialect does not support top_k",
            ));
        }
        body.insert("top_k".to_string(), Value::from(value));
    }
    if let Some(value) = request.generation.presence_penalty {
        body.insert("presence_penalty".to_string(), Value::from(value));
    }
    if let Some(value) = request.generation.frequency_penalty {
        body.insert("frequency_penalty".to_string(), Value::from(value));
    }
    if let Some(reasoning) = request.generation.reasoning
        && !options.extra.contains_key("reasoning_effort")
    {
        body.insert(
            "reasoning_effort".to_string(),
            Value::from(reasoning.as_str()),
        );
    }
    if !request.generation.stop_sequences.is_empty() {
        body.insert(
            "stop".to_string(),
            serde_json::to_value(&request.generation.stop_sequences).map_err(json_encode_error)?,
        );
    }
    if let Some(value) = request.generation.seed {
        body.insert("seed".to_string(), Value::from(value));
    }

    if !request.tools.is_empty() {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                let mut function = Map::new();
                function.insert("name".to_string(), Value::String(tool.name().to_string()));
                if let Some(description) = tool.description() {
                    function.insert(
                        "description".to_string(),
                        Value::String(description.to_string()),
                    );
                }
                function.insert("parameters".to_string(), tool.input_schema().clone());
                let annotated_strict = tool
                    .annotations()
                    .decode::<FunctionToolStrict>()
                    .map_err(|source| {
                        Error::new(
                            ErrorKind::InvalidInput,
                            "OpenAI function strictness annotation was invalid",
                        )
                        .with_source(source)
                    })?
                    .map(|annotation| annotation.strict);
                if let Some(strict) = annotated_strict
                    .or(tool.strict())
                    .or(dialect.function_tool_strict())
                {
                    function.insert("strict".to_string(), Value::Bool(strict));
                }
                Ok(json!({
                    "type": "function",
                    "function": function,
                }))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        body.insert("tools".to_string(), Value::Array(tools));
    }
    if let Some(choice) = &request.tool_choice {
        body.insert("tool_choice".to_string(), encode_tool_choice(choice)?);
    }
    if let Some(output) = &request.structured_output {
        body.insert(
            "response_format".to_string(),
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": output.name,
                    "description": output.description,
                    "schema": output.schema,
                    "strict": output.strict,
                }
            }),
        );
    }

    for (name, value) in &options.extra {
        if is_protected_option_field(name)
            || (name == "top_k" && request.generation.top_k.is_some())
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "provider options attempted to override a canonical Chat Completions field",
            ));
        }
        body.insert(name.clone(), value.clone());
    }
    Ok(Value::Object(body))
}

fn encode_messages(
    scope: &ProviderScope,
    model: &ModelId,
    messages: &[Message],
    dialect: &ChatCompletionsDialect,
    resolver: &dyn PromptCacheAnnotationResolver,
) -> Result<Vec<Value>, Error> {
    let mut encoded = Vec::with_capacity(messages.len());
    for message in messages {
        if message.role() == MessageRole::Tool {
            encode_tool_results(message, dialect, &mut encoded, resolver)?;
        } else {
            encoded.push(encode_message(scope, model, message, dialect, resolver)?);
        }
    }
    Ok(encoded)
}

fn encode_message(
    scope: &ProviderScope,
    model: &ModelId,
    message: &Message,
    dialect: &ChatCompletionsDialect,
    resolver: &dyn PromptCacheAnnotationResolver,
) -> Result<Value, Error> {
    let message_role = message.role();
    let role = match message_role {
        MessageRole::System => "system",
        MessageRole::Developer if dialect.supports_developer_role() => "developer",
        MessageRole::Developer => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "selected Chat Completions dialect does not support developer messages",
            ));
        }
        MessageRole::User => "user",
        MessageRole::Assistant => "assistant",
        MessageRole::Tool => unreachable!("tool messages are expanded separately"),
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "selected Chat Completions dialect does not support this message role",
            ));
        }
    };

    let mut text = Vec::new();
    let mut content_blocks = Vec::new();
    let mut has_structured_content = false;
    let mut refusal = None::<String>;
    let mut reasoning = Vec::new();
    let mut reasoning_details = None;
    let mut tool_calls: Vec<(String, Map<String, Value>)> = Vec::new();
    let mut tool_call_extra_contents: BTreeMap<String, Value> = BTreeMap::new();
    for part in message.content() {
        let prompt_cache_breakpoint = resolver
            .resolve_content(part.annotations())?
            .explicit_breakpoint();
        let marked_refusal = part
            .annotations()
            .decode::<AssistantRefusal>()
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI assistant refusal annotation was invalid",
                )
                .with_source(source)
            })?
            .is_some();
        if marked_refusal
            && (message_role != MessageRole::Assistant
                || !matches!(part.content(), ContentPart::Text { .. }))
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI refusal annotation requires assistant text",
            ));
        }
        match part.content() {
            ContentPart::Text { text: value } if marked_refusal => {
                reject_prompt_cache_breakpoint(prompt_cache_breakpoint)?;
                refusal.get_or_insert_with(String::new).push_str(value);
            }
            ContentPart::Text { text: value } => {
                text.push(value.as_str());
                content_blocks.push((
                    json!({ "type": "text", "text": value }),
                    prompt_cache_breakpoint,
                ));
            }
            ContentPart::Media(value)
                if message_role == MessageRole::User
                    && (value.media_type.starts_with("image/")
                        || (dialect.supports_video_input()
                            && value.media_type.starts_with("video/"))
                        || (dialect.audio_input()
                            != crate::chat_completions::ChatCompletionsAudioInput::Disabled
                            && value.media_type.starts_with("audio/"))) =>
            {
                has_structured_content = true;
                content_blocks.push((encode_media(value, dialect)?, prompt_cache_breakpoint));
            }
            ContentPart::Reasoning { text: value }
                if message_role == MessageRole::Assistant
                    && dialect.content_thinking_mode()
                        == ContentThinkingMode::MistralContentBlocks =>
            {
                reject_prompt_cache_breakpoint(prompt_cache_breakpoint)?;
                has_structured_content = true;
                content_blocks.push((
                    json!({
                        "type": "thinking",
                        "thinking": [{ "type": "text", "text": value }],
                        "closed": true,
                    }),
                    false,
                ));
            }
            ContentPart::Reasoning { .. }
                if message_role == MessageRole::Assistant && dialect.omits_reasoning_input() =>
            {
                reject_prompt_cache_breakpoint(prompt_cache_breakpoint)?;
            }
            ContentPart::Reasoning { text: value }
                if message_role == MessageRole::Assistant
                    && dialect.reasoning_input_field().is_some() =>
            {
                reject_prompt_cache_breakpoint(prompt_cache_breakpoint)?;
                reasoning.push(value.as_str());
            }
            ContentPart::ProviderOpaque(item) if message_role == MessageRole::Assistant => {
                reject_prompt_cache_breakpoint(prompt_cache_breakpoint)?;
                if item.kind() == TOOL_CALL_EXTRA_CONTENT_OPAQUE_KIND {
                    if let Some((call_id, value)) =
                        replay_tool_call_extra_content(scope, model, item)?
                        && tool_call_extra_contents.insert(call_id, value).is_some()
                    {
                        return Err(Error::new(
                            ErrorKind::InvalidInput,
                            "assistant history contained duplicate tool_call extra_content",
                        ));
                    }
                    continue;
                }
                if dialect.reasoning_details_field().is_none() {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "provider-native Chat Completions history is not replayable in this dialect",
                    ));
                }
                let value = replay_reasoning_details(scope, model, item)?;
                if reasoning_details.replace(value).is_some() {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "assistant history contained duplicate Chat Completions reasoning_details",
                    ));
                }
            }
            ContentPart::ToolCall(call) if message_role == MessageRole::Assistant => {
                reject_prompt_cache_breakpoint(prompt_cache_breakpoint)?;
                let mut entry = Map::new();
                entry.insert("id".to_string(), Value::String(call.id().to_string()));
                entry.insert("type".to_string(), Value::String("function".to_string()));
                entry.insert(
                    "function".to_string(),
                    json!({
                        "name": call.name(),
                        "arguments": serde_json::to_string(call.arguments())
                            .map_err(json_encode_error)?,
                    }),
                );
                tool_calls.push((call.id().to_string(), entry));
            }
            _ => {
                reject_prompt_cache_breakpoint(prompt_cache_breakpoint)?;
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "message content cannot be projected to the selected Chat Completions dialect",
                ));
            }
        }
    }

    let mut object = Map::new();
    object.insert("role".to_string(), Value::String(role.to_string()));
    if let Some(refusal) = refusal {
        object.insert("refusal".to_string(), Value::String(refusal));
    }
    let has_breakpoints = content_blocks.iter().any(|(_, marked)| *marked);
    if !has_structured_content && !has_breakpoints {
        object.insert("content".to_string(), Value::String(text.concat()));
    } else {
        let mut content = Vec::with_capacity(content_blocks.len());
        for (mut block, prompt_cache_breakpoint) in content_blocks {
            apply_prompt_cache_breakpoint(&mut block, prompt_cache_breakpoint)?;
            content.push(block);
        }
        object.insert("content".to_string(), Value::Array(content));
    }
    if let Some(field) = dialect.reasoning_input_field()
        && !reasoning.is_empty()
    {
        object.insert(field.to_string(), Value::String(reasoning.concat()));
    }
    if let Some(value) = reasoning_details {
        let field = dialect
            .reasoning_details_field()
            .ok_or_else(|| Error::new(ErrorKind::Internal, "reasoning replay field was missing"))?;
        object.insert(field.to_string(), value);
    }
    if !tool_calls.is_empty() {
        let encoded_calls = tool_calls
            .into_iter()
            .map(|(call_id, mut entry)| {
                if let Some(extra_content) = tool_call_extra_contents.remove(&call_id) {
                    entry.insert("extra_content".to_string(), extra_content);
                }
                Value::Object(entry)
            })
            .collect();
        object.insert("tool_calls".to_string(), Value::Array(encoded_calls));
    }
    Ok(Value::Object(object))
}

fn encode_media(
    media: &siumai_core::MediaPart,
    dialect: &ChatCompletionsDialect,
) -> Result<Value, Error> {
    if media.media_type.starts_with("audio/") {
        return encode_audio_media(media, dialect.audio_input());
    }
    let url = match &media.data {
        MediaData::Url(url) => url.clone(),
        MediaData::Bytes(bytes) => format!(
            "data:{};base64,{}",
            media.media_type,
            base64::engine::general_purpose::STANDARD.encode(bytes)
        ),
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "selected Chat Completions dialect does not support this media source",
            ));
        }
    };
    let kind = if media.media_type.starts_with("video/") {
        "video_url"
    } else {
        "image_url"
    };
    let mut object = Map::new();
    object.insert("type".to_string(), Value::String(kind.to_string()));
    object.insert(kind.to_string(), json!({ "url": url }));
    Ok(Value::Object(object))
}

fn encode_audio_media(
    media: &siumai_core::MediaPart,
    mode: crate::chat_completions::ChatCompletionsAudioInput,
) -> Result<Value, Error> {
    if mode != crate::chat_completions::ChatCompletionsAudioInput::DataUrlOrRemote {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "selected Chat Completions dialect does not support audio media",
        ));
    }
    let base_mime = media
        .media_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let format = match base_mime.as_str() {
        "audio/mp3" | "audio/mpeg" => "mp3",
        "audio/wav" | "audio/vnd.wave" | "audio/wave" | "audio/x-wav" => "wav",
        other => other
            .strip_prefix("audio/")
            .filter(|subtype| {
                !subtype.is_empty()
                    && subtype.len() <= 64
                    && subtype.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')
                    })
            })
            .ok_or_else(|| Error::invalid_input("audio media type is invalid"))?,
    };
    let data = match &media.data {
        MediaData::Url(url) => url.clone(),
        MediaData::Bytes(bytes) => {
            if bytes.is_empty() {
                return Err(Error::invalid_input("audio media bytes must not be empty"));
            }
            format!(
                "data:;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(bytes)
            )
        }
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "selected Chat Completions dialect does not support this audio source",
            ));
        }
    };
    Ok(json!({
        "type": "input_audio",
        "input_audio": {
            "data": data,
            "format": format,
        }
    }))
}

fn encode_tool_results(
    message: &Message,
    dialect: &ChatCompletionsDialect,
    output: &mut Vec<Value>,
    resolver: &dyn PromptCacheAnnotationResolver,
) -> Result<(), Error> {
    if message.content().is_empty() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "tool message requires at least one tool result",
        ));
    }
    for part in message.content() {
        let prompt_cache_breakpoint = resolver
            .resolve_content(part.annotations())?
            .explicit_breakpoint();
        reject_prompt_cache_breakpoint(prompt_cache_breakpoint)?;
        let ContentPart::ToolResult(result) = part.content() else {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "tool messages may contain only tool results",
            ));
        };
        let content = match &result.outcome {
            ToolOutcome::Success { value } => {
                Value::String(serde_json::to_string(value).map_err(json_encode_error)?)
            }
            ToolOutcome::Parts { parts } => encode_tool_result_parts(parts, dialect)?,
            outcome => Value::String(serde_json::to_string(outcome).map_err(json_encode_error)?),
        };
        output.push(json!({
            "role": "tool",
            "tool_call_id": result.call_id,
            "name": result.name,
            "content": content,
        }));
    }
    Ok(())
}

fn encode_tool_result_parts(
    parts: &[ToolResultPart],
    dialect: &ChatCompletionsDialect,
) -> Result<Value, Error> {
    if dialect.supports_multipart_tool_results() {
        let mut encoded = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                ToolResultPart::Text { text } => {
                    encoded.push(json!({ "type": "text", "text": text }));
                }
                ToolResultPart::Json { value } => {
                    encoded.push(json!({
                        "type": "text",
                        "text": serde_json::to_string(value).map_err(json_encode_error)?,
                    }));
                }
                ToolResultPart::Media(media)
                    if media.media_type.starts_with("image/")
                        || (dialect.supports_video_input()
                            && media.media_type.starts_with("video/"))
                        || (dialect.audio_input()
                            != crate::chat_completions::ChatCompletionsAudioInput::Disabled
                            && media.media_type.starts_with("audio/")) =>
                {
                    encoded.push(encode_media(media, dialect)?);
                }
                _ => {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "selected Chat Completions dialect does not support this tool result media part",
                    ));
                }
            }
        }
        return Ok(Value::Array(encoded));
    }

    let mut segments = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            ToolResultPart::Text { text } => segments.push(text.clone()),
            ToolResultPart::Json { value } => {
                segments.push(serde_json::to_string(value).map_err(json_encode_error)?);
            }
            ToolResultPart::Media(_) => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "selected Chat Completions dialect does not support multimodal tool result media",
                ));
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "selected Chat Completions dialect does not support this tool result part",
                ));
            }
        }
    }
    Ok(Value::String(segments.join("\n")))
}

fn apply_prompt_cache_breakpoint(block: &mut Value, enabled: bool) -> Result<(), Error> {
    if !enabled {
        return Ok(());
    }
    let object = block.as_object_mut().ok_or_else(|| {
        Error::new(
            ErrorKind::Internal,
            "Chat Completions encoder produced a non-object content block",
        )
    })?;
    object.insert(
        "prompt_cache_breakpoint".to_string(),
        json!({ "mode": "explicit" }),
    );
    Ok(())
}

fn reject_prompt_cache_breakpoint(enabled: bool) -> Result<(), Error> {
    if enabled {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "OpenAI prompt-cache breakpoint targeted a non-encodable content node",
        ));
    }
    Ok(())
}

fn encode_tool_choice(choice: &ToolChoice) -> Result<Value, Error> {
    Ok(match choice {
        ToolChoice::Auto => Value::String("auto".to_string()),
        ToolChoice::None => Value::String("none".to_string()),
        ToolChoice::Required => Value::String("required".to_string()),
        ToolChoice::Named { name } => json!({
            "type": "function",
            "function": { "name": name }
        }),
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "selected Chat Completions dialect does not support this tool choice",
            ));
        }
    })
}

fn json_encode_error(source: serde_json::Error) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "language request contains a value that cannot be encoded as JSON",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use siumai_core::{
        ApiModeId, ContentAnnotationTarget, ContentAnnotations, ContentPart, GenerationConfig,
        LanguageRequest, MediaData, MediaPart, Message, MessagePart, MessageRole, ModelId,
        ProtocolId, ProviderId, ProviderScope, ReplayDomain, ReplayDomainId,
        TypedProviderAnnotation,
    };

    use crate::PromptCacheNodeOptions;

    use super::*;

    fn scope() -> ProviderScope {
        ProviderScope::new(ProviderId::new("test-provider").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("chat-request-test").unwrap(),
            ))
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct TestPromptCacheAnnotation {
        marked: bool,
    }

    impl TypedProviderAnnotation for TestPromptCacheAnnotation {
        type Target = ContentAnnotationTarget;

        const NAMESPACE: &'static str = "test-openai-cache";
    }

    #[derive(Debug, Default)]
    struct TestPromptCacheResolver;

    impl PromptCacheAnnotationResolver for TestPromptCacheResolver {
        fn resolve_content(
            &self,
            annotations: &ContentAnnotations,
        ) -> Result<PromptCacheNodeOptions, Error> {
            annotations
                .decode::<TestPromptCacheAnnotation>()
                .map(|annotation| {
                    PromptCacheNodeOptions::new()
                        .with_explicit_breakpoint(annotation.is_some_and(|value| value.marked))
                })
                .map_err(|source| {
                    Error::new(
                        ErrorKind::InvalidInput,
                        "invalid test prompt-cache annotation",
                    )
                    .with_source(source)
                })
        }
    }

    fn annotated_part(content: ContentPart) -> MessagePart {
        let annotation = TestPromptCacheAnnotation { marked: true };
        MessagePart::from_parts(
            content,
            ContentAnnotations::default()
                .with(&annotation)
                .expect("test annotation"),
        )
    }

    #[test]
    fn encodes_omitted_controls_tools_images_and_structured_output() {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::User,
            [
                ContentPart::Text {
                    text: "inspect".to_string(),
                },
                ContentPart::Media(MediaPart {
                    media_type: "image/png".to_string(),
                    data: MediaData::Bytes(vec![1, 2, 3].into()),
                    name: None,
                }),
            ],
        )])
        .with_generation(GenerationConfig::default().with_max_output_tokens(100));
        let body = encode_request(
            &scope(),
            &ModelId::new("future:model").unwrap(),
            &request,
            true,
            &ChatCompletionsDialect::generic(),
            &BTreeMap::new(),
        )
        .unwrap();

        assert_eq!(body["model"], "future:model");
        assert_eq!(body["max_tokens"], 100);
        assert!(body.get("temperature").is_none());
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert!(
            body["messages"][0]["content"][1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
    }

    #[test]
    fn video_input_requires_an_explicit_verified_dialect() {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::User,
            [ContentPart::Media(MediaPart {
                media_type: "video/mp4".to_string(),
                data: MediaData::Bytes(vec![1, 2, 3].into()),
                name: None,
            })],
        )]);
        assert!(
            encode_request(
                &scope(),
                &ModelId::new("model").unwrap(),
                &request,
                false,
                &ChatCompletionsDialect::generic(),
                &BTreeMap::new(),
            )
            .is_err()
        );

        let body = encode_request(
            &scope(),
            &ModelId::new("model").unwrap(),
            &request,
            false,
            &ChatCompletionsDialect::generic().with_video_input(true),
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(
            body["messages"][0]["content"][0]["video_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:video/mp4;base64,")
        );
    }

    #[test]
    fn rejects_lossy_history_projection_and_protected_overrides() {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            [ContentPart::Reasoning {
                text: "private state".to_string(),
            }],
        )]);
        assert!(
            encode_request(
                &scope(),
                &ModelId::new("model").unwrap(),
                &request,
                false,
                &ChatCompletionsDialect::generic(),
                &BTreeMap::new(),
            )
            .is_err()
        );

        let mut extra = BTreeMap::new();
        extra.insert("model".to_string(), json!("rewritten"));
        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);
        assert!(
            encode_request(
                &scope(),
                &ModelId::new("model").unwrap(),
                &request,
                false,
                &ChatCompletionsDialect::generic(),
                &extra,
            )
            .is_err()
        );
    }

    #[test]
    fn resolver_projects_annotated_text_and_media_blocks() {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::User,
            [
                annotated_part(ContentPart::Text {
                    text: "stable prefix".to_string(),
                }),
                annotated_part(ContentPart::Media(MediaPart {
                    media_type: "image/png".to_string(),
                    data: MediaData::Url("https://example.com/input.png".to_string()),
                    name: None,
                })),
            ],
        )]);
        let options = ChatRequestEncodingOptions::new(false).with_extra(BTreeMap::from([(
            "prompt_cache_options".to_string(),
            json!({ "mode": "explicit", "ttl": "30m" }),
        )]));
        let body = encode_request_with_options_and_resolver(
            &scope(),
            &ModelId::new("gpt-5.6").unwrap(),
            &request,
            &ChatCompletionsDialect::generic(),
            &options,
            &TestPromptCacheResolver,
        )
        .unwrap();

        let blocks = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(
            blocks
                .iter()
                .all(|block| { block["prompt_cache_breakpoint"] == json!({ "mode": "explicit" }) })
        );
        assert_eq!(body["prompt_cache_options"]["ttl"], "30m");
    }

    #[test]
    fn resolver_rejects_annotated_non_content_nodes() {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            [annotated_part(ContentPart::Reasoning {
                text: "private state".to_string(),
            })],
        )]);
        let error = encode_request_with_options_and_resolver(
            &scope(),
            &ModelId::new("gpt-5.6").unwrap(),
            &request,
            &ChatCompletionsDialect::generic(),
            &ChatRequestEncodingOptions::new(false),
            &TestPromptCacheResolver,
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn request_options_debug_redacts_raw_provider_values() {
        let options = ChatRequestEncodingOptions::new(true).with_extra(BTreeMap::from([(
            "prompt_cache_options".to_string(),
            json!({"authorization_token": "chat-extra-canary"}),
        )]));

        let debug = format!("{options:?}");
        assert!(debug.contains("stream: true"));
        assert!(debug.contains("extra_field_count: 1"));
        assert!(!debug.contains("chat-extra-canary"));
        assert!(!debug.contains("authorization_token"));
    }

    #[test]
    fn audio_input_dialect_encodes_data_url_and_remote_audio_and_rejects_when_disabled() {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::User,
            [
                MessagePart::from(ContentPart::Media(MediaPart {
                    media_type: "audio/mpeg".to_string(),
                    data: MediaData::Bytes(vec![1, 2, 3].into()),
                    name: None,
                })),
                MessagePart::from(ContentPart::Media(MediaPart {
                    media_type: "audio/x-wav".to_string(),
                    data: MediaData::Url("https://example.com/clip.wav".to_string()),
                    name: None,
                })),
            ],
        )]);

        let err = encode_request(
            &scope(),
            &ModelId::new("qwen3.8-max").unwrap(),
            &request,
            false,
            &ChatCompletionsDialect::generic(),
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported);

        let dialect = ChatCompletionsDialect::generic()
            .with_audio_input(crate::chat_completions::ChatCompletionsAudioInput::DataUrlOrRemote);
        let body = encode_request(
            &scope(),
            &ModelId::new("qwen3.8-max").unwrap(),
            &request,
            false,
            &dialect,
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": "data:;base64,AQID",
                        "format": "mp3"
                    }
                },
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": "https://example.com/clip.wav",
                        "format": "wav"
                    }
                }
            ])
        );
    }

    #[test]
    fn wires_tool_strict_generation_controls_and_multipart_tool_outcomes() {
        let tool = siumai_core::ToolSpec::new(
            "lookup",
            Some("Lookup item".to_string()),
            json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        )
        .unwrap()
        .with_strict(true);

        let mut request = LanguageRequest::new(vec![
            Message::user("inspect"),
            Message::tool_result(siumai_core::ToolResult {
                call_id: "call_1".to_string(),
                name: "lookup".to_string(),
                outcome: ToolOutcome::Parts {
                    parts: vec![
                        ToolResultPart::text("summary"),
                        ToolResultPart::json(json!({"ok": true})),
                        ToolResultPart::media(MediaPart::url(
                            "image/png",
                            "https://example.com/chart.png",
                        )),
                    ],
                },
            }),
        ])
        .with_tools(vec![tool])
        .with_generation(
            GenerationConfig::default()
                .with_top_k(16)
                .with_presence_penalty(0.5)
                .with_frequency_penalty(-0.25),
        );

        let generic = ChatCompletionsDialect::generic();
        let err = encode_request(
            &scope(),
            &ModelId::new("gpt-5.6").unwrap(),
            &request,
            false,
            &generic,
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported);

        let enabled = ChatCompletionsDialect::generic()
            .with_top_k(true)
            .with_multipart_tool_results(true);
        let body = encode_request(
            &scope(),
            &ModelId::new("compat-model").unwrap(),
            &request,
            false,
            &enabled,
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(body["top_k"], 16);
        assert_eq!(body["presence_penalty"], 0.5);
        assert_eq!(body["frequency_penalty"], -0.25);
        assert_eq!(body["tools"][0]["function"]["strict"], true);
        assert_eq!(
            body["messages"][1]["content"],
            json!([
                {"type": "text", "text": "summary"},
                {"type": "text", "text": "{\"ok\":true}"},
                {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}}
            ])
        );

        request.generation.top_k = None;
        let media_err = encode_request(
            &scope(),
            &ModelId::new("gpt-5.6").unwrap(),
            &request,
            false,
            &generic,
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert_eq!(media_err.kind(), ErrorKind::Unsupported);

        let text_only = LanguageRequest::new(vec![Message::tool_result(siumai_core::ToolResult {
            call_id: "call_1".to_string(),
            name: "lookup".to_string(),
            outcome: ToolOutcome::Parts {
                parts: vec![
                    ToolResultPart::text("line1"),
                    ToolResultPart::json(json!({"n": 2})),
                ],
            },
        })]);
        let projected = encode_request(
            &scope(),
            &ModelId::new("gpt-5.6").unwrap(),
            &text_only,
            false,
            &generic,
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(projected["messages"][0]["content"], "line1\n{\"n\":2}");
    }

    #[test]
    fn mistral_content_blocks_mode_replays_assistant_reasoning_as_thinking_parts() {
        let dialect = ChatCompletionsDialect::openai_compatible()
            .with_content_thinking_mode(ContentThinkingMode::MistralContentBlocks);
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            [
                ContentPart::Reasoning {
                    text: "plan step".to_string(),
                },
                ContentPart::Text {
                    text: "final answer".to_string(),
                },
            ],
        )]);
        let body = encode_request(
            &scope(),
            &ModelId::new("magistral-medium").unwrap(),
            &request,
            false,
            &dialect,
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(body["messages"][0].get("reasoning_content").is_none());
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {
                    "type": "thinking",
                    "thinking": [{"type": "text", "text": "plan step"}],
                    "closed": true
                },
                {"type": "text", "text": "final answer"}
            ])
        );
    }
}
