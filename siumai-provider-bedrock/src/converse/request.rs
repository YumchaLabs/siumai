use std::collections::BTreeSet;

use serde_json::{Map, Value, json};
use siumai_core::{
    ContentPart, Error, GenerationConfig, LanguageRequest, MessageRole, ModelDescriptor,
    ToolChoice, ToolSpec, Warning,
};

use crate::annotations::{cache_point, validate_cache_points};
use crate::endpoint::is_managed_prompt;
use crate::http::json_len;
use crate::models::{base_model, is_known_non_anthropic, supports_strict_tools};
use crate::options::normalized_key;
use crate::{
    BedrockConverseOptions, BedrockModelFamily, BedrockReasoningConfig, BedrockS3SourceAnnotation,
};

use super::{
    media::{
        DocumentNameRegistry, InlineMedia, image_format, plan_document, plan_image, plan_video,
        video_format,
    },
    reasoning,
    response::{REASONING_ITEM, Reasoning, valid_tool_id},
    schema, tool_result,
};

pub(super) fn encode(
    descriptor: &ModelDescriptor,
    family: Option<BedrockModelFamily>,
    mut request: LanguageRequest,
    options: BedrockConverseOptions,
    tools_disabled: bool,
    streaming: bool,
    max_request_bytes: usize,
) -> Result<(Value, Vec<Warning>), Error> {
    let model_id = descriptor.model().as_str();
    let managed_prompt = is_managed_prompt(model_id);
    if managed_prompt {
        if tools_disabled {
            return Err(Error::unsupported(
                "Bedrock cannot suppress tools saved in a managed prompt",
            ));
        }
        if options.reasoning.is_some()
            || options.thinking_display.is_some()
            || !options.anthropic_beta.is_empty()
            || options.nova_top_k.is_some()
            || !options.additional_model_request_fields.is_empty()
            || request.generation != GenerationConfig::default()
            || !request.tools.is_empty()
            || request.tool_choice.is_some()
            || request
                .messages
                .iter()
                .any(|message| is_instruction(message.role()))
        {
            return Err(Error::invalid_input(
                "Bedrock managed prompts own system, inferenceConfig, additionalModelRequestFields, and toolConfig",
            ));
        }
    } else if tools_disabled {
        request.tools.clear();
        request.tool_choice = None;
    }
    request.validate().map_err(|source| {
        Error::invalid_input("invalid Bedrock language request").with_source(source)
    })?;

    let PlannedMessages {
        system,
        turns,
        warnings,
    } = plan_messages(descriptor, &request)?;
    if turns.is_empty() && !managed_prompt {
        return Err(Error::invalid_input(
            "Bedrock Converse requires a conversational turn",
        ));
    }
    validate_turns(&turns)?;
    let mut body = Map::new();
    let mut attachments = Vec::new();
    if !turns.is_empty() {
        let messages = turns
            .into_iter()
            .enumerate()
            .map(|(turn, (role, blocks))| {
                let content = blocks
                    .into_iter()
                    .enumerate()
                    .map(|(index, block)| {
                        if let Some(media) = block.media {
                            attachments.push((turn, index, media));
                        }
                        block.wire
                    })
                    .collect();
                let mut message = json!({"role": role});
                message["content"] = Value::Array(content);
                message
            })
            .collect();
        body.insert("messages".into(), Value::Array(messages));
    }
    if !system.is_empty() {
        body.insert("system".into(), Value::Array(system));
    }
    let model = base_model(model_id);
    let inference = inference_config(&request.generation)?;
    if !inference.is_empty() {
        body.insert("inferenceConfig".into(), Value::Object(inference));
    }
    if let Some(config) = tool_config(model, family, &request.tools, request.tool_choice.as_ref())?
    {
        body.insert("toolConfig".into(), config);
    }
    if let Some(spec) = &request.structured_output {
        schema::validate(&spec.schema)?;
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
    if is_known_non_anthropic(model) || family == Some(BedrockModelFamily::AmazonNova) {
        if !options.anthropic_beta.is_empty()
            || additional
                .keys()
                .any(|key| normalized_key(key) == "anthropicbeta")
        {
            return Err(Error::unsupported(
                "anthropic_beta requires an Anthropic model on Bedrock",
            ));
        }
        if options.thinking_display.is_some()
            || matches!(
                options.reasoning,
                Some(
                    BedrockReasoningConfig::Adaptive
                        | BedrockReasoningConfig::Effort(_)
                        | BedrockReasoningConfig::Disabled
                        | BedrockReasoningConfig::BudgetTokens(_)
                        | BedrockReasoningConfig::BetweenTools
                )
            )
        {
            return Err(Error::unsupported(
                "Claude reasoning options require an Anthropic model on Bedrock",
            ));
        }
    }
    if !options.anthropic_beta.is_empty() {
        additional.insert("anthropic_beta".into(), json!(options.anthropic_beta));
    }
    reasoning::encode(
        model,
        family,
        &request.generation,
        options.reasoning,
        options.thinking_display,
        &mut additional,
    )?;
    reasoning::encode_top_k(
        model,
        family,
        request.generation.top_k,
        options.nova_top_k,
        &mut additional,
    )?;
    reasoning::validate_combinations(model, &request, &additional)?;
    validate_cache_points(model, family, &body, &additional)?;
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

    // The JSON placeholders already account for the quotes and all enclosing
    // structure. Base64 adds exactly its encoded length and needs no JSON escapes.
    let too_large =
        || Error::invalid_input("Bedrock Converse body exceeds the transport request size limit");
    let json_budget =
        attachments
            .iter()
            .try_fold(max_request_bytes, |remaining, (_, _, media)| {
                remaining
                    .checked_sub(media.encoded_len())
                    .ok_or_else(too_large)
            })?;
    json_len(&body, json_budget).map_err(|source| too_large().with_source(source))?;
    let mut body = Value::Object(body);
    for (turn, index, media) in attachments {
        media.encode(&mut body["messages"][turn]["content"][index]);
    }
    Ok((body, warnings))
}

struct PlannedBlock<'a> {
    wire: Value,
    media: Option<InlineMedia<'a>>,
}

type PlannedTurn<'a> = (&'static str, Vec<PlannedBlock<'a>>);

struct PlannedMessages<'a> {
    system: Vec<Value>,
    turns: Vec<PlannedTurn<'a>>,
    warnings: Vec<Warning>,
}

fn is_instruction(role: MessageRole) -> bool {
    matches!(role, MessageRole::System | MessageRole::Developer)
}

fn plan_messages<'a>(
    descriptor: &ModelDescriptor,
    request: &'a LanguageRequest,
) -> Result<PlannedMessages<'a>, Error> {
    let mut system = Vec::new();
    let mut warnings = Vec::new();
    let mut turns: Vec<PlannedTurn<'a>> = Vec::new();
    let mut document_names = DocumentNameRegistry::default();
    for message in &request.messages {
        let role = message.role();
        if is_instruction(role) && !turns.is_empty() {
            return Err(Error::unsupported(
                "Bedrock system instructions must precede conversational turns",
            ));
        }
        let mut blocks = Vec::new();
        for part in message.content() {
            let checkpoint = cache_point(part.annotations())?;
            let citations = part
                .annotations()
                .decode::<crate::BedrockDocumentCitations>()
                .map_err(|source| {
                    Error::invalid_input("invalid Bedrock document citations").with_source(source)
                })?
                .is_some();
            let s3_source = part
                .annotations()
                .decode::<BedrockS3SourceAnnotation>()
                .map_err(|source| {
                    Error::invalid_input("invalid Bedrock S3 source annotation").with_source(source)
                })?;
            if citations
                && !matches!(
                    part.content(),
                    ContentPart::Media(media)
                        if role == MessageRole::User
                            && image_format(&media.media_type).is_none()
                            && video_format(&media.media_type).is_none()
                )
            {
                return Err(Error::invalid_input(
                    "Bedrock citations require a user document",
                ));
            }
            if s3_source.is_some()
                && !matches!(part.content(), ContentPart::Media(_) if role == MessageRole::User)
            {
                return Err(Error::invalid_input(
                    "Bedrock S3 source annotations require a user media part",
                ));
            }
            let mut attachment = None;
            let wire = match part.content() {
                ContentPart::Text { text } => {
                    if text.is_empty() {
                        return Err(Error::invalid_input(
                            "Bedrock input text blocks must be nonempty",
                        ));
                    }
                    Some(json!({"text": text}))
                }
                ContentPart::Media(media) if role == MessageRole::User => {
                    let (wire, source) = if image_format(&media.media_type).is_some() {
                        plan_image(media, s3_source.as_ref())?
                    } else if video_format(&media.media_type).is_some() {
                        plan_video(media, s3_source.as_ref())?
                    } else {
                        plan_document(media, citations, s3_source.as_ref(), &mut document_names)?
                    };
                    attachment = source;
                    Some(wire)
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
                    Some(
                        json!({"toolUse": {"toolUseId": call.id(), "name": call.name(), "input": call.arguments()}}),
                    )
                }
                ContentPart::ToolResult(result) => {
                    Some(tool_result::encode(result, part, &mut document_names)?)
                }
                ContentPart::ProviderOpaque(item)
                    if message.role() == MessageRole::Assistant
                        && item.kind() == REASONING_ITEM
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
                    Some(json!({"reasoningContent": item.data()}))
                }
                ContentPart::ProviderOpaque(_) if message.role() != MessageRole::Assistant => {
                    return Err(Error::unsupported(
                        "provider-opaque content is unsupported in this Bedrock message role",
                    ));
                }
                // The visible copy is observational; only signed or redacted state can be replayed.
                ContentPart::Reasoning { .. } => None,
                ContentPart::ProviderOpaque(_) => {
                    // A single static warning covers all omissions, including untrusted kinds.
                    if warnings.is_empty() {
                        warnings.push(Warning::provider(
                            "bedrock_opaque_omitted",
                            "Bedrock omitted assistant content that could not be replayed.",
                        ));
                    }
                    None
                }
                _ => {
                    return Err(Error::unsupported(
                        "content is unsupported in this Bedrock message role",
                    ));
                }
            };
            let Some(wire) = wire else {
                if checkpoint.is_some() {
                    return Err(Error::invalid_input(
                        "Bedrock cache point must follow projected message content",
                    ));
                }
                continue;
            };
            blocks.push(PlannedBlock {
                wire,
                media: attachment,
            });
            blocks.extend(checkpoint.map(|wire| PlannedBlock { wire, media: None }));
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
        blocks.extend(checkpoint.map(|wire| PlannedBlock { wire, media: None }));
        if is_instruction(role) {
            system.extend(blocks.into_iter().map(|block| block.wire));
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
    Ok(PlannedMessages {
        system,
        turns,
        warnings,
    })
}

fn validate_turns(turns: &[PlannedTurn<'_>]) -> Result<(), Error> {
    let mut pending = BTreeSet::new();
    for (role, blocks) in turns {
        let mut images = 0;
        let mut documents = 0;
        let mut has_text = false;
        for block in blocks {
            let wire = &block.wire;
            images += usize::from(wire.get("image").is_some());
            documents += usize::from(wire.get("document").is_some());
            has_text |= wire.get("text").is_some();
            if let Some(id) = wire["toolUse"]["toolUseId"].as_str()
                && !pending.insert(id)
            {
                return Err(Error::invalid_input(
                    "duplicate Bedrock tool use ID in an assistant turn",
                ));
            }
            if let Some(id) = wire["toolResult"]["toolUseId"].as_str()
                && !pending.remove(id)
            {
                return Err(Error::invalid_input(
                    "Bedrock tool result must match a pending tool use in the preceding assistant turn",
                ));
            }
        }
        if *role == "user" && !pending.is_empty() {
            return Err(Error::invalid_input(
                "Bedrock tool uses require corresponding results in the next user turn",
            ));
        }
        if images > 20 || documents > 5 {
            return Err(Error::invalid_input(
                "Bedrock accepts at most 20 images and five documents per message",
            ));
        }
        if documents != 0 && !has_text {
            return Err(Error::invalid_input(
                "a Bedrock document requires a text block in the same message",
            ));
        }
    }
    Ok(())
}

fn inference_config(config: &GenerationConfig) -> Result<Map<String, Value>, Error> {
    if config.seed.is_some() {
        return Err(Error::unsupported(
            "Bedrock Converse has no portable seed parameter",
        ));
    }
    if config.presence_penalty.is_some() || config.frequency_penalty.is_some() {
        return Err(Error::unsupported(
            "Bedrock Converse has no portable presence_penalty or frequency_penalty parameter",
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
    model: &str,
    family: Option<BedrockModelFamily>,
    tools: &[ToolSpec],
    choice: Option<&ToolChoice>,
) -> Result<Option<Value>, Error> {
    if tools.is_empty() {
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
    let model_supports_strict = supports_strict_tools(model, family);
    let mut specifications = Vec::new();
    for tool in tools {
        if !valid_tool_name(tool.name())
            || tool.input_schema().get("type").and_then(Value::as_str) != Some("object")
        {
            return Err(Error::invalid_input(
                "Bedrock tool specs require a valid name and a schema with top-level type object",
            ));
        }
        let mut spec = json!({"name": tool.name(), "inputSchema": {"json": tool.input_schema()}});
        if let Some(description) = tool.description() {
            spec["description"] = json!(description);
        }
        if let Some(strict) = tool.strict() {
            if strict {
                if !model_supports_strict {
                    return Err(Error::unsupported(
                        "this Bedrock model does not support strict tool schemas",
                    ));
                }
                validate_strict_tool_schema(tool.input_schema(), 0)?;
                spec["strict"] = json!(true);
            } else if model_supports_strict {
                spec["strict"] = json!(false);
            }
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

fn validate_strict_tool_schema(schema: &Value, depth: usize) -> Result<(), Error> {
    if depth > 64 {
        return Err(Error::invalid_input(
            "Bedrock strict tool schema exceeds nesting depth limit",
        ));
    }
    let Some(object) = schema.as_object() else {
        return Ok(());
    };
    let is_object_type = object.get("type").is_some_and(|kind| {
        kind.as_str() == Some("object")
            || kind
                .as_array()
                .is_some_and(|types| types.iter().any(|entry| entry.as_str() == Some("object")))
    });
    if (is_object_type || object.contains_key("properties"))
        && object.get("additionalProperties").and_then(Value::as_bool) != Some(false)
    {
        return Err(Error::invalid_input(
            "Bedrock strict tool schemas require additionalProperties: false on every object",
        ));
    }
    for (key, value) in object {
        match key.as_str() {
            "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas" => {
                if let Some(children) = value.as_object() {
                    for child in children.values() {
                        validate_strict_tool_schema(child, depth + 1)?;
                    }
                }
            }
            "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                if let Some(children) = value.as_array() {
                    for child in children {
                        validate_strict_tool_schema(child, depth + 1)?;
                    }
                }
            }
            "items" if value.is_array() => {
                if let Some(children) = value.as_array() {
                    for child in children {
                        validate_strict_tool_schema(child, depth + 1)?;
                    }
                }
            }
            "items"
            | "contains"
            | "not"
            | "if"
            | "then"
            | "else"
            | "propertyNames"
            | "unevaluatedItems"
            | "unevaluatedProperties" => validate_strict_tool_schema(value, depth + 1)?,
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use siumai_core::{Message, Model, ReplayDomainId};

    use crate::{BedrockCredential, BedrockProvider};

    use super::*;

    #[test]
    fn default_official_instances_isolate_signed_and_redacted_reasoning() {
        let builder = || {
            BedrockProvider::builder()
                .with_region("us-east-1")
                .with_credential(BedrockCredential::api_key("fixture-bearer"))
        };
        let first = builder().build().unwrap();
        let signed = json!({"reasoningContent":{"reasoningText":{"text":"thought","signature":"fixture-signature"}}});
        let redacted = json!({"reasoningContent":{"redactedContent":"YQ=="}});
        let fixture = json!({"output":{"message":{"role":"assistant","content":[signed, redacted, {"text":"answer"}]}}, "stopReason":"end_turn"}).to_string();

        let model_id = "anthropic.claude-sonnet-5-5";
        let shared = ReplayDomainId::new("fixture-account").unwrap();
        let explicit = builder().with_replay_scope(shared.clone()).build().unwrap();
        for (source, target, replays) in [
            (first.clone(), first, true),
            (
                builder().build().unwrap(),
                builder().build().unwrap(),
                false,
            ),
            (
                explicit,
                builder().with_replay_scope(shared).build().unwrap(),
                true,
            ),
        ] {
            let source = source.language(model_id).unwrap();
            let target = target.language(model_id).unwrap();
            let response =
                super::super::response::decode(source.descriptor(), None, fixture.as_bytes())
                    .unwrap();
            let history = response.project_assistant_history().into_message().unwrap();
            let request =
                LanguageRequest::new(vec![Message::user("first"), history, Message::user("next")]);
            let (body, warnings) = encode(
                target.descriptor(),
                target.model_family(),
                request,
                BedrockConverseOptions::default(),
                false,
                false,
                4096,
            )
            .unwrap();
            assert_eq!(warnings.len(), usize::from(!replays));
            assert!(!format!("{warnings:?}").contains("fixture-signature"));
            let expected = if replays {
                json!([signed, redacted, {"text":"answer"}])
            } else {
                json!([{"text":"answer"}])
            };
            assert_eq!(body["messages"][1]["content"], expected);
        }
    }
}
