use std::fmt;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentPart, Error, GenerationConfig, LanguageRequest, MediaData, MediaPart, MessageRole,
    ModelDescriptor, ReasoningEffort, ToolChoice, ToolOutcome, ToolResult, ToolSpec,
};

use crate::annotations::cache_point;
use crate::models::{
    AMAZON_NOVA_2_LITE, CLAUDE_HAIKU_5_5, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5_5,
    CLAUDE_SONNET_4_6, CLAUDE_SONNET_5_5, base_model,
};
use crate::options::normalized_key;
use crate::{BedrockConverseOptions, BedrockReasoningConfig, BedrockReasoningEffort};

use super::response::{REASONING_ITEM, Reasoning, valid_tool_id};

const MAX_IMAGE_BYTES: usize = 3_932_160;
const MAX_DOCUMENT_BYTES: usize = 4_718_592;
const RESULT_CONTENT_KEY: &str = "bedrockToolResultContent";

pub(super) fn encode(
    descriptor: &ModelDescriptor,
    request: LanguageRequest,
    options: BedrockConverseOptions,
    tools_disabled: bool,
    streaming: bool,
) -> Result<Value, Error> {
    request.validate().map_err(|source| {
        Error::invalid_input("invalid Bedrock language request").with_source(source)
    })?;
    let (system, messages) = encode_messages(descriptor, &request)?;
    let mut body = Map::new();
    body.insert("messages".into(), Value::Array(messages));
    if !system.is_empty() {
        body.insert("system".into(), Value::Array(system));
    }
    let inference = inference_config(&request.generation)?;
    if !inference.is_empty() {
        body.insert("inferenceConfig".into(), Value::Object(inference));
    }
    if let Some(config) = tool_config(&request.tools, request.tool_choice.as_ref(), tools_disabled)?
    {
        body.insert("toolConfig".into(), config);
    }
    if let Some(spec) = &request.structured_output {
        let mut schema = json!({"schema": spec.schema.to_string(), "name": spec.name});
        if let Some(description) = &spec.description {
            schema["description"] = json!(description);
        }
        body.insert(
            "outputConfig".into(),
            json!({"textFormat": {"type": "json_schema", "structure": {"jsonSchema": schema}}}),
        );
    }
    if let Some(guardrail) = options.guardrail_config {
        if !streaming && guardrail.stream_processing_mode.is_some() {
            return Err(Error::invalid_input(
                "Bedrock stream processing mode requires ConverseStream",
            ));
        }
        body.insert("guardrailConfig".into(), json!(guardrail));
    }
    if let Some(latency) = options.performance_config {
        body.insert("performanceConfig".into(), json!({"latency": latency}));
    }
    if let Some(tier) = options.service_tier {
        body.insert("serviceTier".into(), json!({"type": tier}));
    }
    let mut additional = options.additional_model_request_fields;
    encode_reasoning(
        descriptor.model().as_str(),
        &request.generation,
        options.reasoning,
        &mut additional,
    )?;
    if !additional.is_empty() {
        body.insert(
            "additionalModelRequestFields".into(),
            Value::Object(additional),
        );
    }
    if !options.additional_model_response_field_paths.is_empty() {
        body.insert(
            "additionalModelResponseFieldPaths".into(),
            json!(options.additional_model_response_field_paths),
        );
    }
    if !options.request_metadata.is_empty() {
        body.insert("requestMetadata".into(), json!(options.request_metadata));
    }
    Ok(Value::Object(body))
}

fn encode_messages(
    descriptor: &ModelDescriptor,
    request: &LanguageRequest,
) -> Result<(Vec<Value>, Vec<Value>), Error> {
    let mut system = Vec::new();
    let mut turns: Vec<(&str, Vec<Value>)> = Vec::new();
    for message in &request.messages {
        let role = message.role();
        let is_system = matches!(role, MessageRole::System | MessageRole::Developer);
        if is_system && !turns.is_empty() {
            return Err(Error::unsupported(
                "Bedrock system instructions must precede conversational turns",
            ));
        }
        let mut blocks = Vec::new();
        let mut documents = 0;
        let mut images = 0;
        let mut has_text = false;
        for part in message.content() {
            let wire = match part.content() {
                ContentPart::Text { text } => {
                    if text.is_empty() {
                        return Err(Error::invalid_input(
                            "Bedrock input text blocks must be nonempty",
                        ));
                    }
                    has_text = true;
                    json!({"text": text})
                }
                ContentPart::Media(media) if role == MessageRole::User => {
                    if image_format(&media.media_type).is_some() {
                        images += 1;
                        if images > 20 {
                            return Err(Error::invalid_input(
                                "Bedrock accepts at most 20 images per message",
                            ));
                        }
                        image_block(media)?
                    } else {
                        documents += 1;
                        if documents > 5 {
                            return Err(Error::invalid_input(
                                "Bedrock accepts at most five documents per message",
                            ));
                        }
                        document_block(media)?
                    }
                }
                ContentPart::ToolCall(call) => {
                    if !valid_tool_id(call.id())
                        || !valid_tool_name(call.name())
                        || !call.arguments().is_object()
                    {
                        return Err(Error::invalid_input(
                            "Bedrock tool use requires a valid ID, name, and JSON object input",
                        ));
                    }
                    json!({"toolUse": {"toolUseId": call.id(), "name": call.name(), "input": call.arguments()}})
                }
                ContentPart::ToolResult(result) => tool_result(result)?,
                // Visible reasoning alone is observational. The signed copy
                // of the block is carried beside it as an opaque item.
                ContentPart::Reasoning { .. } => continue,
                ContentPart::ProviderOpaque(item)
                    if item.kind() == REASONING_ITEM
                        && item.provenance().model() == descriptor.model()
                        && item.provenance().matches_replay_target(descriptor.scope()) =>
                {
                    let reasoning = Reasoning::parse(item.data()).map_err(|source| {
                        Error::invalid_input("invalid Bedrock opaque reasoning history")
                            .with_source(source)
                    })?;
                    if !reasoning.is_replayable() {
                        return Err(Error::invalid_input(
                            "Bedrock reasoning history must be signed or redacted",
                        ));
                    }
                    json!({"reasoningContent": item.data()})
                }
                ContentPart::ProviderOpaque(_) => continue,
                _ => {
                    return Err(Error::unsupported(
                        "content is unsupported in this Bedrock message role",
                    ));
                }
            };
            blocks.push(wire);
            blocks.extend(cache_point(part.annotations())?);
        }
        if documents != 0 && !has_text {
            return Err(Error::invalid_input(
                "a Bedrock document requires a text block in the same message",
            ));
        }
        let checkpoint = cache_point(message.annotations())?;
        if blocks.is_empty() {
            if checkpoint.is_some() || message.content().is_empty() {
                return Err(Error::invalid_input(
                    "Bedrock message must contain a wire content block",
                ));
            }
            continue;
        }
        blocks.extend(checkpoint);
        if is_system {
            system.extend(blocks);
            continue;
        }
        let wire_role = match role {
            MessageRole::User | MessageRole::Tool => "user",
            MessageRole::Assistant => "assistant",
            _ => return Err(Error::unsupported("unsupported Bedrock message role")),
        };
        if let Some((previous_role, previous_blocks)) = turns.last_mut()
            && *previous_role == wire_role
        {
            previous_blocks.extend(blocks);
        } else {
            turns.push((wire_role, blocks));
        }
    }
    if turns.is_empty() {
        return Err(Error::invalid_input(
            "Bedrock Converse requires a conversational turn",
        ));
    }
    let messages = turns
        .into_iter()
        .map(|(role, content)| json!({"role": role, "content": content}))
        .collect();
    Ok((system, messages))
}

fn inference_config(config: &GenerationConfig) -> Result<Map<String, Value>, Error> {
    if config.seed.is_some() {
        return Err(Error::unsupported(
            "Bedrock Converse has no portable seed parameter",
        ));
    }
    let mut body = Map::new();
    if let Some(tokens) = config.max_output_tokens {
        if !(1..=i32::MAX as u64).contains(&tokens) {
            return Err(Error::invalid_input(
                "Bedrock maxTokens must be a positive signed 32-bit integer",
            ));
        }
        body.insert("maxTokens".into(), json!(tokens));
    }
    if let Some(temperature) = config.temperature {
        if temperature > 1.0 {
            return Err(Error::invalid_input(
                "Bedrock temperature must be within 0 to 1",
            ));
        }
        body.insert("temperature".into(), json!(temperature));
    }
    if let Some(top_p) = config.top_p {
        body.insert("topP".into(), json!(top_p));
    }
    if config.stop_sequences.len() > 2500 {
        return Err(Error::invalid_input(
            "Bedrock accepts at most 2500 stop sequences",
        ));
    }
    if !config.stop_sequences.is_empty() {
        body.insert("stopSequences".into(), json!(config.stop_sequences));
    }
    Ok(body)
}

pub(super) fn valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn tool_config(
    tools: &[ToolSpec],
    choice: Option<&ToolChoice>,
    disabled: bool,
) -> Result<Option<Value>, Error> {
    if disabled || tools.is_empty() {
        if !matches!(choice, None | Some(ToolChoice::Auto | ToolChoice::None)) {
            return Err(Error::invalid_input(
                "Bedrock tool choice requires enabled tools",
            ));
        }
        return Ok(None);
    }
    let choice = match choice {
        None => None,
        Some(ToolChoice::Auto) => Some(json!({"auto": {}})),
        Some(ToolChoice::Required) => Some(json!({"any": {}})),
        Some(ToolChoice::Named { name }) => Some(json!({"tool": {"name": name}})),
        Some(ToolChoice::None) => {
            return Err(Error::unsupported(
                "Bedrock tool configuration has no none choice; suppress tools in CallOptions",
            ));
        }
        _ => return Err(Error::unsupported("unsupported Bedrock tool choice")),
    };
    let mut specifications = Vec::new();
    for tool in tools {
        if !valid_tool_name(tool.name()) || !tool.input_schema().is_object() {
            return Err(Error::invalid_input(
                "Bedrock tool specs require a valid name and a JSON Schema object",
            ));
        }
        let mut spec = json!({"name": tool.name(), "inputSchema": {"json": tool.input_schema()}});
        if let Some(description) = tool.description() {
            spec["description"] = json!(description);
        }
        specifications.push(json!({"toolSpec": spec}));
        specifications.extend(cache_point(tool.annotations())?);
    }
    let mut config = json!({"tools": specifications});
    if let Some(choice) = choice {
        config["toolChoice"] = choice;
    }
    Ok(Some(config))
}

/// A typed result block for a caller-executed tool.
#[non_exhaustive]
pub enum BedrockToolResultContent {
    Text(String),
    Json(Value),
    Image(MediaPart),
}

impl fmt::Debug for BedrockToolResultContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockToolResultContent")
            .finish_non_exhaustive()
    }
}

impl BedrockToolResultContent {
    /// Build a canonical success result that preserves explicit block types.
    pub fn success(
        call_id: impl Into<String>,
        name: impl Into<String>,
        blocks: impl IntoIterator<Item = Self>,
    ) -> Result<ToolResult, Error> {
        let call_id = call_id.into();
        if !valid_tool_id(&call_id) {
            return Err(Error::invalid_input("invalid Bedrock tool result ID"));
        }
        let mut content = Vec::new();
        for block in blocks {
            if content.len() == 64 {
                return Err(Error::invalid_input(
                    "Bedrock tool result has too many content blocks",
                ));
            }
            content.push(match block {
                Self::Text(text) => json!({"text": text}),
                Self::Json(value) => json!({"json": value}),
                Self::Image(media) => image_block(&media)?,
            });
        }
        if content.is_empty() {
            return Err(Error::invalid_input(
                "Bedrock tool result requires at least one content block",
            ));
        }
        Ok(ToolResult {
            call_id,
            name: name.into(),
            outcome: ToolOutcome::Success {
                value: json!({RESULT_CONTENT_KEY: content}),
            },
        })
    }
}

fn tool_result(result: &ToolResult) -> Result<Value, Error> {
    if !valid_tool_id(&result.call_id) {
        return Err(Error::invalid_input("invalid Bedrock tool result ID"));
    }
    let (status, content) = match &result.outcome {
        ToolOutcome::Success { value } => ("success", result_blocks(value)?),
        ToolOutcome::ExecutionFailed { message, .. } => ("error", vec![json!({"text": message})]),
        ToolOutcome::Denied { reason } | ToolOutcome::Cancelled { reason } => {
            ("error", vec![json!({"text": reason})])
        }
        _ => return Err(Error::unsupported("unsupported Bedrock tool outcome")),
    };
    Ok(json!({"toolResult": {"toolUseId": result.call_id, "status": status, "content": content}}))
}

fn result_blocks(value: &Value) -> Result<Vec<Value>, Error> {
    if let Some(text) = value.as_str() {
        return Ok(vec![json!({"text": text})]);
    }
    let Some(blocks) = value
        .as_object()
        .filter(|object| object.len() == 1)
        .and_then(|object| object.get(RESULT_CONTENT_KEY))
    else {
        return Ok(vec![json!({"json": value})]);
    };
    let error = || Error::invalid_input("invalid Bedrock tool result content envelope");
    let blocks = blocks
        .as_array()
        .filter(|blocks| (1..=64).contains(&blocks.len()))
        .ok_or_else(error)?;
    for block in blocks {
        let block = block
            .as_object()
            .filter(|object| object.len() == 1)
            .ok_or_else(error)?;
        if block.contains_key("json") || block.get("text").is_some_and(Value::is_string) {
            continue;
        }
        let image = block
            .get("image")
            .and_then(Value::as_object)
            .filter(|image| image.len() == 2)
            .ok_or_else(error)?;
        if !matches!(
            image.get("format").and_then(Value::as_str),
            Some("png" | "jpeg" | "gif" | "webp")
        ) {
            return Err(error());
        }
        let bytes = image
            .get("source")
            .and_then(Value::as_object)
            .filter(|source| source.len() == 1)
            .and_then(|source| source.get("bytes"))
            .and_then(Value::as_str)
            .ok_or_else(error)?;
        if bytes.is_empty()
            || bytes.len() > base64::encoded_len(MAX_IMAGE_BYTES, true).unwrap_or(0)
            || STANDARD
                .decode(bytes)
                .map_or(true, |bytes| bytes.len() > MAX_IMAGE_BYTES)
        {
            return Err(error());
        }
    }
    Ok(blocks.clone())
}

fn image_format(mime: &str) -> Option<&'static str> {
    match mime {
        "image/png" => Some("png"),
        "image/jpeg" => Some("jpeg"),
        "image/gif" => Some("gif"),
        "image/webp" => Some("webp"),
        _ => None,
    }
}

fn image_block(media: &MediaPart) -> Result<Value, Error> {
    let format = image_format(&media.media_type)
        .ok_or_else(|| Error::unsupported("unsupported Bedrock image media type"))?;
    let bytes = inline_base64(media, MAX_IMAGE_BYTES)?;
    Ok(json!({"image": {"format": format, "source": {"bytes": bytes}}}))
}

fn document_block(media: &MediaPart) -> Result<Value, Error> {
    let format = match media.media_type.as_str() {
        "application/pdf" => "pdf",
        "text/csv" => "csv",
        "application/msword" => "doc",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/vnd.ms-excel" => "xls",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "text/html" => "html",
        "text/plain" => "txt",
        "text/markdown" => "md",
        _ => {
            return Err(Error::unsupported(
                "unsupported Bedrock document media type",
            ));
        }
    };
    let bytes = inline_base64(media, MAX_DOCUMENT_BYTES)?;
    let name = document_name(media.name.as_deref().unwrap_or_default());
    Ok(json!({"document": {"format": format, "name": name, "source": {"bytes": bytes}}}))
}

fn inline_base64(media: &MediaPart, maximum: usize) -> Result<String, Error> {
    let MediaData::Bytes(bytes) = &media.data else {
        return Err(Error::unsupported(
            "Bedrock media input requires inline bytes",
        ));
    };
    if bytes.is_empty() || bytes.len() > maximum {
        return Err(Error::invalid_input(
            "Bedrock inline media exceeds its size constraints",
        ));
    }
    Ok(STANDARD.encode(bytes))
}

fn document_name(name: &str) -> String {
    let mut output = String::new();
    let mut space = false;
    let basename = name.rsplit(['/', '\\']).next().unwrap_or_default();
    for character in basename.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '(' | ')' | '[' | ']') {
            if space {
                output.push(' ');
            }
            output.push(character);
            if output.len() >= 200 {
                break;
            }
            space = false;
        } else if !output.is_empty() {
            space = true;
        }
    }
    output.truncate(200);
    if output.is_empty() {
        "document".to_owned()
    } else {
        output.trim_end().to_owned()
    }
}

fn encode_reasoning(
    model: &str,
    generation: &GenerationConfig,
    explicit: Option<BedrockReasoningConfig>,
    additional: &mut Map<String, Value>,
) -> Result<(), Error> {
    use BedrockReasoningConfig as Native;
    use BedrockReasoningEffort as Effort;

    let model = base_model(model);
    let requested = generation.reasoning;
    let effort = match requested {
        Some(ReasoningEffort::Low) => Some(Effort::Low),
        Some(ReasoningEffort::Medium) => Some(Effort::Medium),
        Some(ReasoningEffort::High) => Some(Effort::High),
        Some(ReasoningEffort::XHigh) => Some(Effort::XHigh),
        Some(ReasoningEffort::Max) => Some(Effort::Max),
        Some(ReasoningEffort::Minimal) => {
            return Err(Error::unsupported(
                "Bedrock has no verified minimal reasoning effort mapping",
            ));
        }
        _ => None,
    };
    let setting = if let Some(explicit) = explicit {
        let agrees = match (requested, explicit) {
            (None, _) | (Some(ReasoningEffort::None), Native::Disabled | Native::NovaDisabled) => {
                true
            }
            (_, Native::Effort(native) | Native::NovaEffort(native)) => effort == Some(native),
            _ => false,
        };
        if !agrees {
            return Err(Error::invalid_input(
                "portable reasoning conflicts with the selected Bedrock reasoning option",
            ));
        }
        explicit
    } else if requested.is_some() {
        match model {
            CLAUDE_SONNET_4_6 | CLAUDE_OPUS_4_6 | CLAUDE_OPUS_4_8 | CLAUDE_SONNET_5_5
            | CLAUDE_OPUS_5_5 | CLAUDE_HAIKU_5_5 => effort.map_or(Native::Disabled, Native::Effort),
            AMAZON_NOVA_2_LITE => effort.map_or(Native::NovaDisabled, Native::NovaEffort),
            _ => {
                return Err(Error::unsupported(
                    "this model requires an explicit Bedrock reasoning option",
                ));
            }
        }
    } else {
        return Ok(());
    };
    if additional.keys().any(|key| {
        matches!(
            normalized_key(key).as_str(),
            "thinking" | "reasoning" | "reasoningconfig" | "reasoningeffort"
        )
    }) {
        return Err(Error::invalid_input(
            "Bedrock reasoning conflicts with additional model request fields",
        ));
    }
    if let Some(output) = additional.get("output_config")
        && (!output.is_object() || output.get("effort").is_some())
    {
        return Err(Error::invalid_input(
            "Bedrock reasoning conflicts with additional output_config",
        ));
    }
    match setting {
        Native::Disabled => {
            if matches!(model, CLAUDE_SONNET_5_5 | CLAUDE_OPUS_5_5) {
                return Err(Error::unsupported(
                    "this Bedrock Claude model cannot disable thinking",
                ));
            }
            additional.insert("thinking".into(), json!({"type": "disabled"}));
        }
        Native::BudgetTokens(budget) => {
            if matches!(
                model,
                CLAUDE_OPUS_4_8 | CLAUDE_SONNET_5_5 | CLAUDE_OPUS_5_5 | CLAUDE_HAIKU_5_5
            ) {
                return Err(Error::unsupported(
                    "this Bedrock Claude model requires adaptive thinking instead of a manual budget",
                ));
            }
            if generation
                .max_output_tokens
                .is_some_and(|maximum| maximum <= budget)
            {
                return Err(Error::invalid_input(
                    "Bedrock thinking budget must be lower than maxTokens",
                ));
            }
            additional.insert(
                "thinking".into(),
                json!({"type": "enabled", "budget_tokens": budget}),
            );
        }
        Native::Effort(effort) => {
            additional.insert("thinking".into(), json!({"type": "adaptive"}));
            let output = additional
                .entry("output_config")
                .or_insert_with(|| json!({}));
            output["effort"] = json!(effort);
        }
        Native::NovaDisabled => {
            additional.insert("reasoningConfig".into(), json!({"type": "disabled"}));
        }
        Native::NovaEffort(effort) => {
            if matches!(effort, Effort::XHigh | Effort::Max) {
                return Err(Error::invalid_input(
                    "Nova extended thinking accepts low, medium, or high effort",
                ));
            }
            if effort == Effort::High
                && (generation.temperature.is_some()
                    || generation.top_p.is_some()
                    || additional.contains_key("topK"))
            {
                return Err(Error::invalid_input(
                    "Nova high reasoning cannot be combined with explicit sampling parameters",
                ));
            }
            additional.insert(
                "reasoningConfig".into(),
                json!({"type": "enabled", "maxReasoningEffort": effort}),
            );
        }
    }
    Ok(())
}
