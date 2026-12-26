use std::collections::{BTreeMap, BTreeSet};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Citation, ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageModel, LanguageRequest, LanguageResponse, LanguageStream,
    LanguageStreamEvent, LanguageTermination, MediaData, MessageRole, Model, ModelDescriptor,
    ModelFamily, ModelId, ModelOperation, PartialLanguageOutput, PartialLanguageOutputPart,
    ProviderOptionError, ReasoningEffort, StreamTerminal, StructuredOutputSchemaRules, ToolCall,
    ToolChoice, ToolOutcome, ToolResultPart, Usage, UsageUpdate, Warning, WarningKind,
};
use siumai_transport::{ReplaySafety, RequestTarget};
use url::Url;

use crate::extension::v2::{
    DirectResponse, ExecutionContext, PreparedCall, PreparedJsonBody, SseStreamDecoder,
    StreamResponseContext, execute_sse,
};
use siumai_compat_core::http::model_error_context;

use super::super::chat::invalid_option;
use super::super::native::{NativeModel, request_error};
use super::PerplexityProvider;
use super::options::PerplexityAgentOptions;

pub(super) const AGENT_PROTOCOL_ID: &str = "perplexity.agent";
pub(super) const AGENT_API_MODE_ID: &str = "agent";
const AGENT_TARGET: &str = "v1/agent";
const AGENT_PRESETS: &[&str] = &["fast", "low", "medium", "high", "xhigh"];
const MAX_CITATIONS: usize = 128;
const MAX_CITATION_URL_BYTES: usize = 2048;
const MAX_CITATION_TITLE_BYTES: usize = 4096;
const MAX_CITATION_BYTES: usize = 128 * 1024;

/// Perplexity Agent API (`POST /v1/agent`) language model handle.
#[derive(Clone, Debug)]
pub(super) struct PerplexityAgentModel(NativeModel);

impl PerplexityAgentModel {
    pub(super) fn new(provider: &PerplexityProvider, model: ModelId) -> Self {
        Self(NativeModel::new(
            &provider.inner,
            &provider.agent_scope,
            model,
            ModelFamily::Language,
        ))
    }

    fn prepare_body(
        &self,
        request: &LanguageRequest,
        call: &CallOptions,
        stream: bool,
    ) -> Result<(PreparedJsonBody, Vec<Warning>), Error> {
        let selection = call.provider_options_for(self).map_err(|source| {
            Error::invalid_input("Perplexity Agent options do not match the selected model")
                .with_source(source)
        })?;
        let typed_map: BTreeMap<String, Value> = selection
            .typed()
            .flat_map(|options| {
                options
                    .value()
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
            })
            .collect();
        let agent_options: PerplexityAgentOptions = super::super::chat::decode_options(typed_map)?;
        let raw_override = selection.raw_override().map(|raw| raw.value());

        let (mut body, warnings) = encode_agent_request(
            self.model_id(),
            request,
            &agent_options,
            call.tools_disabled(),
            stream,
        )?;
        apply_raw_agent_options(&mut body, raw_override, call.tools_disabled()).map_err(
            |source| {
                Error::invalid_input("provider options are invalid for Perplexity Agent")
                    .with_source(source)
            },
        )?;
        let body = PreparedJsonBody::new(&self.0.transport, &body).map_err(request_error)?;
        Ok((body, warnings))
    }
}

impl Model for PerplexityAgentModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.0.descriptor()
    }
}

#[async_trait]
impl LanguageModel for PerplexityAgentModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    fn structured_output_schema_rules(&self) -> StructuredOutputSchemaRules {
        StructuredOutputSchemaRules::strict_object()
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        call: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        let operation = ModelOperation::Generate;
        let context = model_error_context(operation, self.descriptor());
        async {
            let call = call.resolve_deadline().map_err(Error::from)?;
            let (body, warnings) = self.prepare_body(&request, &call, false)?;
            let model = self.model_id().clone();
            self.0
                .post_json(
                    AGENT_TARGET,
                    operation,
                    body,
                    call,
                    move |response: DirectResponse<'_>| {
                        decode_agent_response(response.body(), &model, warnings)
                    },
                )
                .await
        }
        .await
        .map_err(|error| error.with_context(context))
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        call: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let operation = ModelOperation::Stream;
        let context = model_error_context(operation, self.descriptor());
        let call = call
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| error.with_context(context.clone()))?;
        let (body, warnings) = self
            .prepare_body(&request, &call, true)
            .map_err(|error| error.with_context(context.clone()))?;
        let target = RequestTarget::new(AGENT_TARGET)
            .map_err(request_error)
            .map_err(|error| error.with_context(context.clone()))?;
        let decoder = AgentStreamDecoder::new(self.model_id().clone(), warnings.clone());
        let prepared = PreparedCall::new(
            target,
            body,
            ReplaySafety::Never,
            decoder,
            ExecutionContext::new(
                context,
                "Perplexity Agent request violates the transport contract",
                "Perplexity rejected the Agent request",
                "Perplexity returned an invalid Agent SSE stream",
            ),
        )
        .with_warnings(warnings);
        let cancellation = call.cancellation().clone();
        let stream = execute_sse(&self.0.transport, prepared, call).await?;
        Ok(established_stream(cancellation, move |_| stream))
    }
}

fn encode_agent_request(
    model: &ModelId,
    request: &LanguageRequest,
    options: &PerplexityAgentOptions,
    tools_disabled: bool,
    stream: bool,
) -> Result<(Value, Vec<Warning>), Error> {
    let mut warnings = Vec::new();
    let mut body = Map::new();

    if AGENT_PRESETS.contains(&model.as_str()) {
        body.insert(
            "preset".to_owned(),
            Value::String(model.as_str().to_owned()),
        );
    } else {
        body.insert("model".to_owned(), Value::String(model.as_str().to_owned()));
    }

    let input = encode_agent_input(&request.messages, &mut warnings)?;
    body.insert("input".to_owned(), Value::Array(input));

    if let Some(instructions) = &options.instructions {
        body.insert(
            "instructions".to_owned(),
            Value::String(instructions.clone()),
        );
    }
    if !options.models.is_empty() {
        body.insert("models".to_owned(), json!(options.models));
    }
    if let Some(max_steps) = options.max_steps {
        body.insert("max_steps".to_owned(), json!(max_steps));
    }
    if let Some(previous) = &options.previous_response_id {
        body.insert(
            "previous_response_id".to_owned(),
            Value::String(previous.clone()),
        );
    }
    if let Some(store) = options.store {
        body.insert("store".to_owned(), Value::Bool(store));
    }
    if let Some(lang) = &options.language_preference {
        body.insert(
            "language_preference".to_owned(),
            Value::String(lang.clone()),
        );
    }
    let suppress_tools = tools_disabled || matches!(request.tool_choice, Some(ToolChoice::None));
    if !suppress_tools && !options.skills.is_empty() {
        body.insert("skills".to_owned(), Value::Array(options.skills.clone()));
    }

    if let Some(max_output_tokens) = request.generation.max_output_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_output_tokens));
    }
    if let Some(temperature) = request.generation.temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = request.generation.top_p {
        body.insert("top_p".to_owned(), json!(top_p));
    }
    if request.generation.top_k.is_some() {
        warnings.push(Warning::new(
            WarningKind::UnsupportedOption,
            "Perplexity Agent API does not support top_k",
        ));
    }
    if request.generation.frequency_penalty.is_some() {
        warnings.push(Warning::new(
            WarningKind::UnsupportedOption,
            "Perplexity Agent API does not support frequency_penalty",
        ));
    }
    if request.generation.presence_penalty.is_some() {
        warnings.push(Warning::new(
            WarningKind::UnsupportedOption,
            "Perplexity Agent API does not support presence_penalty",
        ));
    }
    if !request.generation.stop_sequences.is_empty() {
        warnings.push(Warning::new(
            WarningKind::UnsupportedOption,
            "Perplexity Agent API does not support stop_sequences",
        ));
    }
    if request.generation.seed.is_some() {
        warnings.push(Warning::new(
            WarningKind::UnsupportedOption,
            "Perplexity Agent API does not support seed",
        ));
    }

    let reasoning_effort = options
        .reasoning
        .and_then(|reasoning| reasoning.effort)
        .or(request.generation.reasoning);
    if let Some(effort) = reasoning_effort {
        let mapped = match effort {
            ReasoningEffort::None => {
                warnings.push(Warning::new(
                    WarningKind::IgnoredOption,
                    "Perplexity Agent API cannot disable reasoning; mapped ReasoningEffort::None to minimal",
                ));
                "minimal"
            }
            ReasoningEffort::Minimal => "minimal",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
            _ => {
                return Err(Error::unsupported(
                    "Perplexity Agent API does not support the requested reasoning effort",
                ));
            }
        };
        body.insert("reasoning".to_owned(), json!({ "effort": mapped }));
    }

    if let Some(schema) = &request.structured_output {
        let mut json_schema = Map::new();
        json_schema.insert("name".to_owned(), Value::String(schema.name.clone()));
        if let Some(description) = &schema.description {
            json_schema.insert("description".to_owned(), Value::String(description.clone()));
        }
        json_schema.insert("schema".to_owned(), schema.schema.clone());
        json_schema.insert("strict".to_owned(), Value::Bool(schema.strict));
        body.insert(
            "response_format".to_owned(),
            json!({
                "type": "json_schema",
                "json_schema": json_schema,
            }),
        );
    }

    if suppress_tools {
        body.insert("max_tool_calls".to_owned(), json!(0));
    } else {
        if let Some(max_tool_calls) = options.max_tool_calls {
            body.insert("max_tool_calls".to_owned(), json!(max_tool_calls));
        }
        let mut tools = options.tools.clone();
        for tool in &request.tools {
            let mut item = Map::new();
            item.insert("type".to_owned(), Value::String("function".to_owned()));
            item.insert("name".to_owned(), Value::String(tool.name().to_owned()));
            if let Some(description) = tool.description() {
                item.insert(
                    "description".to_owned(),
                    Value::String(description.to_owned()),
                );
            }
            item.insert("parameters".to_owned(), tool.input_schema().clone());
            if let Some(strict) = tool.strict() {
                item.insert("strict".to_owned(), Value::Bool(strict));
            }
            tools.push(Value::Object(item));
        }
        if !tools.is_empty() {
            body.insert("tools".to_owned(), Value::Array(tools));
        }
        if matches!(
            request.tool_choice,
            Some(ref choice) if !matches!(choice, ToolChoice::Auto | ToolChoice::None)
        ) {
            warnings.push(Warning::new(
                WarningKind::UnsupportedOption,
                "Perplexity Agent API selects tools automatically and ignores non-auto tool_choice",
            ));
        }
    }

    if stream {
        body.insert("stream".to_owned(), Value::Bool(true));
    }

    Ok((Value::Object(body), warnings))
}

fn encode_agent_input(
    messages: &[siumai_core::Message],
    warnings: &mut Vec<Warning>,
) -> Result<Vec<Value>, Error> {
    let mut items = Vec::with_capacity(messages.len());
    for message in messages {
        match message.role() {
            MessageRole::System | MessageRole::Developer => {
                let mut text = String::new();
                for part in message.content() {
                    match part.content() {
                        ContentPart::Text { text: chunk } => text.push_str(chunk),
                        _ => {
                            return Err(Error::unsupported(
                                "Perplexity Agent API supports only text parts in system messages",
                            ));
                        }
                    }
                }
                items.push(json!({
                    "type": "message",
                    "role": "system",
                    "content": text,
                }));
            }
            MessageRole::User => {
                let mut parts = Vec::with_capacity(message.content().len());
                let mut text_only = true;
                let mut joined_text = String::new();
                for part in message.content() {
                    match part.content() {
                        ContentPart::Text { text } => {
                            joined_text.push_str(text);
                            parts.push(json!({ "type": "input_text", "text": text }));
                        }
                        ContentPart::Media(media) => {
                            let essence = media
                                .media_type
                                .split_once(';')
                                .map_or(media.media_type.as_str(), |(essence, _)| essence)
                                .trim();
                            if !essence.to_ascii_lowercase().starts_with("image/") {
                                return Err(Error::unsupported(
                                    "Perplexity Agent API supports only image media inputs in user messages",
                                ));
                            }
                            text_only = false;
                            let image_url = match &media.data {
                                MediaData::Url(url) => url.clone(),
                                MediaData::Bytes(bytes) => {
                                    format!("data:{};base64,{}", essence, STANDARD.encode(bytes))
                                }
                                _ => {
                                    return Err(Error::unsupported(
                                        "Perplexity Agent API does not support this image representation",
                                    ));
                                }
                            };
                            parts.push(json!({
                                "type": "input_image",
                                "image_url": image_url,
                            }));
                        }
                        _ => {
                            return Err(Error::unsupported(
                                "Perplexity Agent API supports only text and image inputs in user messages",
                            ));
                        }
                    }
                }
                items.push(json!({
                    "type": "message",
                    "role": "user",
                    "content": if text_only { Value::String(joined_text) } else { Value::Array(parts) },
                }));
            }
            MessageRole::Assistant => {
                let mut text = String::new();
                let mut trailing = Vec::new();
                for part in message.content() {
                    match part.content() {
                        ContentPart::Text { text: chunk } => text.push_str(chunk),
                        ContentPart::ToolCall(call) => {
                            let arguments = serde_json::to_string(call.arguments()).map_err(|_| {
                                Error::invalid_input(
                                    "Perplexity Agent tool call arguments could not be serialized",
                                )
                            })?;
                            trailing.push(json!({
                                "type": "function_call",
                                "call_id": call.id(),
                                "name": call.name(),
                                "arguments": arguments,
                            }));
                        }
                        ContentPart::ToolResult(result) => {
                            trailing.push(json!({
                                "type": "function_call_output",
                                "call_id": result.call_id,
                                "name": result.name,
                                "output": serialize_tool_outcome(&result.outcome)?,
                            }));
                        }
                        ContentPart::Reasoning { .. } => {
                            warnings.push(Warning::new(
                                WarningKind::IgnoredOption,
                                "Perplexity Agent API ignores assistant reasoning parts in input history",
                            ));
                        }
                        ContentPart::Citation(_) => {}
                        _ => {
                            return Err(Error::unsupported(
                                "Perplexity Agent API does not support this assistant content part in history",
                            ));
                        }
                    }
                }
                if !text.is_empty() {
                    items.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": text,
                    }));
                }
                items.extend(trailing);
            }
            MessageRole::Tool => {
                for part in message.content() {
                    match part.content() {
                        ContentPart::ToolResult(result) => {
                            items.push(json!({
                                "type": "function_call_output",
                                "call_id": result.call_id,
                                "name": result.name,
                                "output": serialize_tool_outcome(&result.outcome)?,
                            }));
                        }
                        _ => {
                            return Err(Error::unsupported(
                                "Perplexity Agent API supports only tool result parts in tool messages",
                            ));
                        }
                    }
                }
            }
            _ => {
                return Err(Error::unsupported(
                    "Perplexity Agent API does not support this message role",
                ));
            }
        }
    }
    Ok(items)
}

fn serialize_tool_outcome(outcome: &ToolOutcome) -> Result<String, Error> {
    match outcome {
        ToolOutcome::Success { value } => match value {
            Value::String(text) => Ok(text.clone()),
            other => serde_json::to_string(other).map_err(|_| {
                Error::invalid_input("Perplexity Agent tool result could not be serialized")
            }),
        },
        ToolOutcome::Parts { parts } => {
            let mut joined = String::new();
            for part in parts {
                match part {
                    ToolResultPart::Text { text } => joined.push_str(text),
                    ToolResultPart::Json { value } => {
                        let encoded = serde_json::to_string(value).map_err(|_| {
                            Error::invalid_input(
                                "Perplexity Agent tool result JSON could not be serialized",
                            )
                        })?;
                        joined.push_str(&encoded);
                    }
                    ToolResultPart::Media(_) => {
                        return Err(Error::unsupported(
                            "Perplexity Agent API does not support media inside tool results",
                        ));
                    }
                    _ => {
                        return Err(Error::unsupported(
                            "Perplexity Agent API does not support this tool result part",
                        ));
                    }
                }
            }
            Ok(joined)
        }
        ToolOutcome::Denied { reason } => Ok(if reason.is_empty() {
            "Tool call execution denied.".to_owned()
        } else {
            reason.clone()
        }),
        ToolOutcome::ExecutionFailed { message, .. } => Ok(message.clone()),
        ToolOutcome::Cancelled { reason } => Ok(reason.clone()),
        _ => Err(Error::unsupported(
            "Perplexity Agent API does not support this tool outcome",
        )),
    }
}

fn apply_raw_agent_options(
    body: &mut Value,
    raw: Option<&Map<String, Value>>,
    tools_disabled: bool,
) -> Result<(), ProviderOptionError> {
    let Some(raw) = raw else {
        return Ok(());
    };
    let object = body
        .as_object_mut()
        .ok_or_else(|| invalid_option("$", "the encoded request must be a JSON object"))?;
    for (key, value) in raw {
        let normalized: String = key
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|character| character.to_ascii_lowercase())
            .collect();
        if matches!(
            normalized.as_str(),
            "model"
                | "preset"
                | "input"
                | "stream"
                | "responseformat"
                | "apikey"
                | "authorization"
                | "auth"
                | "accesstoken"
                | "bearer"
                | "bearertoken"
                | "token"
                | "xapikey"
                | "secret"
                | "secretkey"
                | "credential"
                | "credentials"
                | "headers"
                | "defaultheaders"
                | "extraheaders"
                | "endpoint"
                | "baseurl"
                | "baseuri"
                | "url"
                | "uri"
                | "host"
                | "proxy"
        ) {
            return Err(invalid_option(
                "$",
                "raw options contain a protected request field",
            ));
        }
        if tools_disabled
            && matches!(
                normalized.as_str(),
                "tools"
                    | "toolchoice"
                    | "maxtoolcalls"
                    | "websearch"
                    | "websearchoptions"
                    | "skills"
            )
        {
            continue;
        }
        object.insert(key.clone(), value.clone());
    }
    Ok(())
}

fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Deserialize)]
struct AgentResponseWire {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default, deserialize_with = "null_as_default")]
    output: Vec<AgentOutputItemWire>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    incomplete_details: Option<AgentIncompleteDetailsWire>,
    #[serde(default)]
    error: Option<AgentErrorWire>,
    #[serde(default)]
    usage: Option<AgentUsageWire>,
}

#[derive(Deserialize)]
struct AgentIncompleteDetailsWire {
    #[serde(default, deserialize_with = "null_as_default")]
    reason: String,
}

#[derive(Deserialize)]
struct AgentErrorWire {
    #[serde(default)]
    code: Option<String>,
    #[serde(default, rename = "type")]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct AgentOutputItemWire {
    #[serde(rename = "type")]
    item_type: String,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    content: Option<Vec<AgentContentPartWire>>,
    #[serde(default)]
    queries: Option<Vec<String>>,
    #[serde(default)]
    results: Option<Vec<AgentSearchResultWire>>,
    #[serde(default)]
    contents: Option<Vec<AgentFetchedContentWire>>,
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct AgentContentPartWire {
    #[serde(rename = "type")]
    part_type: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    annotations: Option<Vec<AgentAnnotationWire>>,
}

#[derive(Deserialize)]
struct AgentAnnotationWire {
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    title: Option<String>,
}

#[derive(Deserialize)]
struct AgentSearchResultWire {
    #[serde(default)]
    id: Option<u64>,
    #[serde(default)]
    title: Option<String>,
    url: String,
    #[serde(default)]
    snippet: Option<String>,
    #[serde(default)]
    date: Option<String>,
    #[serde(default)]
    last_updated: Option<String>,
    #[serde(default)]
    source: Option<String>,
}

#[derive(Deserialize)]
struct AgentFetchedContentWire {
    #[serde(default)]
    title: Option<String>,
    url: String,
    #[serde(default)]
    snippet: Option<String>,
}

#[derive(Deserialize)]
struct AgentUsageWire {
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens: Option<u64>,
    #[serde(default)]
    total_tokens: Option<u64>,
    #[serde(default)]
    input_tokens_details: Option<AgentInputTokensDetailsWire>,
    #[serde(default)]
    output_tokens_details: Option<AgentOutputTokensDetailsWire>,
    #[serde(default)]
    tool_calls_details: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    cost: Option<Value>,
}

#[derive(Deserialize)]
struct AgentInputTokensDetailsWire {
    #[serde(default)]
    cached_tokens: Option<u64>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u64>,
    #[serde(default)]
    cache_read_input_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct AgentOutputTokensDetailsWire {
    #[serde(default)]
    reasoning_tokens: Option<u64>,
}

fn decode_agent_response(
    body: &[u8],
    requested_model: &ModelId,
    warnings: Vec<Warning>,
) -> Result<LanguageResponse, Error> {
    let wire: AgentResponseWire = serde_json::from_slice(body).map_err(|source| {
        Error::protocol_violation("Perplexity Agent response is not valid JSON").with_source(source)
    })?;
    if wire.error.is_some() || wire.status.as_deref() == Some("failed") {
        return Err(agent_failure_error(wire.error.as_ref()));
    }

    let mut content = Vec::new();
    let mut citation_tracker = CitationTracker::default();
    let mut citation_indices_by_url: BTreeMap<String, usize> = BTreeMap::new();
    let mut search_queries = Vec::new();
    let mut has_function_call = false;

    for item in wire.output {
        match item.item_type.as_str() {
            "message" => {
                for part in item.content.unwrap_or_default() {
                    if part.part_type == "output_text"
                        && let Some(text) = part.text
                    {
                        content.push(ContentPart::Text { text });
                    }
                    for annotation in part.annotations.unwrap_or_default() {
                        if let Some(url) = annotation.url {
                            let citation = citation_tracker.build_citation(
                                None,
                                url,
                                annotation.title,
                                BTreeMap::new(),
                            )?;
                            insert_or_upgrade_citation(
                                &mut content,
                                &mut citation_indices_by_url,
                                citation,
                                false,
                            );
                        }
                    }
                }
            }
            "search_results" => {
                collect_unique_queries(&mut search_queries, item.queries.as_deref());
                for result in item.results.unwrap_or_default() {
                    let has_id = result.id.is_some();
                    let citation = citation_tracker.record_search_result(result)?;
                    insert_or_upgrade_citation(
                        &mut content,
                        &mut citation_indices_by_url,
                        citation,
                        has_id,
                    );
                }
            }
            "fetch_url_results" => {
                for fetched in item.contents.unwrap_or_default() {
                    let citation = citation_tracker.record_fetched_content(fetched)?;
                    insert_or_upgrade_citation(
                        &mut content,
                        &mut citation_indices_by_url,
                        citation,
                        false,
                    );
                }
            }
            "function_call" => {
                let (_, tool_call) = decode_function_call(item.call_id, item.name, item.arguments)?;
                has_function_call = true;
                content.push(ContentPart::ToolCall(tool_call));
            }
            _ => {}
        }
    }

    let termination = map_termination(
        wire.status.as_deref(),
        wire.incomplete_details
            .as_ref()
            .map(|details| details.reason.as_str()),
        has_function_call,
    );
    let usage = convert_usage(wire.usage.as_ref());
    let metadata = build_provider_metadata(wire.usage.as_ref(), &search_queries);
    let model = match wire.model {
        Some(model) if !model.is_empty() => {
            ModelId::new(model).unwrap_or_else(|_| requested_model.clone())
        }
        _ => requested_model.clone(),
    };

    let mut response = LanguageResponse::new(termination, content, usage)
        .map_err(|source| {
            Error::protocol_violation("Perplexity Agent returned an invalid response")
                .with_source(source)
        })?
        .with_model(model)
        .with_provider_metadata(metadata)
        .with_warnings(warnings);
    if let Some(id) = wire.id {
        response = response.with_id(id);
    }
    Ok(response)
}

#[derive(Default)]
struct CitationTracker {
    next_index: usize,
    seen_urls: BTreeSet<String>,
    total_bytes: usize,
}

impl CitationTracker {
    fn record_search_result(&mut self, result: AgentSearchResultWire) -> Result<Citation, Error> {
        let mut provider = BTreeMap::new();
        if let Some(id) = result.id {
            provider.insert("result_id".to_owned(), json!(id));
        }
        if let Some(snippet) = result.snippet {
            provider.insert("snippet".to_owned(), Value::String(snippet));
        }
        if let Some(date) = result.date {
            provider.insert("date".to_owned(), Value::String(date));
        }
        if let Some(last_updated) = result.last_updated {
            provider.insert("last_updated".to_owned(), Value::String(last_updated));
        }
        if let Some(source) = result.source {
            provider.insert("source".to_owned(), Value::String(source));
        }
        self.build_citation(
            result.id.map(|id| id.to_string()),
            result.url,
            result.title,
            provider,
        )
    }

    fn record_fetched_content(
        &mut self,
        fetched: AgentFetchedContentWire,
    ) -> Result<Citation, Error> {
        let mut provider = BTreeMap::new();
        if let Some(snippet) = fetched.snippet {
            provider.insert("snippet".to_owned(), Value::String(snippet));
        }
        self.build_citation(None, fetched.url, fetched.title, provider)
    }

    fn build_citation(
        &mut self,
        explicit_id: Option<String>,
        url: String,
        title: Option<String>,
        provider: BTreeMap<String, Value>,
    ) -> Result<Citation, Error> {
        if url.len() > MAX_CITATION_URL_BYTES
            || title
                .as_deref()
                .is_some_and(|title| title.len() > MAX_CITATION_TITLE_BYTES)
        {
            return Err(citation_limit());
        }
        if !valid_citation_url(&url) {
            return Err(Error::new(
                ErrorKind::Protocol,
                "Perplexity returned an invalid citation URL",
            ));
        }
        let title = title.filter(|title| !title.chars().any(char::is_control));
        let provider_bytes = serde_json::to_vec(&provider)
            .map_err(|_| citation_limit())?
            .len();
        let is_new = !self.seen_urls.contains(&url);
        let entry_bytes = 128usize
            .saturating_add(url.len())
            .saturating_add(title.as_deref().map_or(0, str::len))
            .saturating_add(provider_bytes);
        if is_new {
            if self.seen_urls.len() >= MAX_CITATIONS {
                return Err(citation_limit());
            }
            self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
            if self.total_bytes > MAX_CITATION_BYTES {
                return Err(citation_limit());
            }
            self.seen_urls.insert(url.clone());
        } else {
            self.total_bytes = self.total_bytes.saturating_add(provider_bytes);
            if self.total_bytes > MAX_CITATION_BYTES {
                return Err(citation_limit());
            }
        }
        let source_id = match explicit_id {
            Some(id) => id,
            None => {
                self.next_index += 1;
                self.next_index.to_string()
            }
        };
        Ok(Citation {
            source_id,
            title,
            url: Some(url),
            start: None,
            end: None,
            provider,
        })
    }
}

fn insert_or_upgrade_citation(
    content: &mut Vec<ContentPart>,
    indices_by_url: &mut BTreeMap<String, usize>,
    citation: Citation,
    has_search_result_id: bool,
) {
    let Some(url) = citation.url.clone() else {
        return;
    };
    if let Some(&existing_index) = indices_by_url.get(&url) {
        if has_search_result_id
            && let Some(ContentPart::Citation(existing)) = content.get_mut(existing_index)
            && !existing.provider.contains_key("result_id")
        {
            *existing = citation;
        }
    } else {
        indices_by_url.insert(url, content.len());
        content.push(ContentPart::Citation(citation));
    }
}

fn valid_citation_url(raw: &str) -> bool {
    let Some((_, authority_and_path)) = raw.split_once("://") else {
        return false;
    };
    let authority = authority_and_path
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    // The URL parser may normalize empty userinfo or repair missing slashes.
    if authority.is_empty()
        || authority.contains('@')
        || raw
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace() || ch == '\\')
    {
        return false;
    }
    Url::parse(raw).is_ok_and(|url| {
        matches!(url.scheme(), "http" | "https")
            && url.has_host()
            && url.username().is_empty()
            && url.password().is_none()
    })
}

fn citation_limit() -> Error {
    Error::new(
        ErrorKind::ResponseLimit,
        "Perplexity citations exceed their count or byte limit",
    )
}

fn collect_unique_queries(target: &mut Vec<String>, queries: Option<&[String]>) {
    for query in queries.unwrap_or(&[]) {
        if target.len() < 128 && !target.contains(query) {
            target.push(query.clone());
        }
    }
}

fn decode_function_call(
    call_id: Option<String>,
    name: Option<String>,
    arguments: Option<String>,
) -> Result<(String, ToolCall), Error> {
    let call_id = call_id.filter(|id| !id.trim().is_empty()).ok_or_else(|| {
        Error::protocol_violation("Perplexity Agent function_call item omitted call_id")
    })?;
    let name = name.filter(|name| !name.trim().is_empty()).ok_or_else(|| {
        Error::protocol_violation("Perplexity Agent function_call item omitted name")
    })?;
    let raw_arguments = arguments.unwrap_or_default();
    let tool_call = parse_tool_call(call_id, name, &raw_arguments)?;
    Ok((raw_arguments, tool_call))
}

fn parse_tool_call(call_id: String, name: String, raw_arguments: &str) -> Result<ToolCall, Error> {
    if raw_arguments.len() > siumai_core::DEFAULT_TOOL_INPUT_BYTE_LIMIT {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Perplexity Agent tool call arguments exceeded the byte limit",
        ));
    }
    let arguments = if raw_arguments.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str::<Value>(raw_arguments).map_err(|source| {
            Error::protocol_violation("Perplexity Agent tool call arguments are not valid JSON")
                .with_source(source)
        })?
    };
    ToolCall::local(call_id, name, arguments).map_err(|source| {
        Error::protocol_violation("Perplexity Agent returned an invalid tool call")
            .with_source(source)
    })
}

fn map_termination(
    status: Option<&str>,
    incomplete_reason: Option<&str>,
    has_function_call: bool,
) -> LanguageTermination {
    match (status, incomplete_reason) {
        (Some("incomplete"), Some("max_output_tokens")) => {
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
        }
        (Some("incomplete"), Some("content_filter")) => {
            LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter)
        }
        (Some("incomplete"), Some(reason)) if !reason.is_empty() => {
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(reason.to_owned()))
        }
        (Some("incomplete"), _) => LanguageTermination::Incomplete(
            LanguageIncompleteReason::Other("incomplete".to_owned()),
        ),
        _ if has_function_call => {
            LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
        }
        (Some("completed"), _) | (None, _) => {
            LanguageTermination::Completed(LanguageCompletionReason::Stop)
        }
        (Some(other), _) if !other.is_empty() => {
            LanguageTermination::Completed(LanguageCompletionReason::Other(other.to_owned()))
        }
        _ => LanguageTermination::Completed(LanguageCompletionReason::Stop),
    }
}

fn convert_usage(usage: Option<&AgentUsageWire>) -> Usage {
    let Some(usage) = usage else {
        return Usage::default();
    };
    let mut mapped = Usage::default()
        .with_input_tokens(usage.input_tokens)
        .with_output_tokens(usage.output_tokens)
        .with_total_tokens(usage.total_tokens);
    if let Some(details) = &usage.input_tokens_details {
        mapped = mapped
            .with_cache_read_tokens(details.cache_read_input_tokens.or(details.cached_tokens))
            .with_cache_write_tokens(details.cache_creation_input_tokens);
    }
    if let Some(details) = &usage.output_tokens_details {
        mapped = mapped.with_reasoning_tokens(details.reasoning_tokens);
    }
    mapped
}

fn build_provider_metadata(
    usage: Option<&AgentUsageWire>,
    search_queries: &[String],
) -> BTreeMap<String, Value> {
    let mut perplexity = Map::new();
    if !search_queries.is_empty() {
        perplexity.insert("search_queries".to_owned(), json!(search_queries));
    }
    if let Some(usage) = usage {
        if let Some(cost) = &usage.cost {
            perplexity.insert("cost".to_owned(), cost.clone());
        }
        if let Some(tool_calls) = &usage.tool_calls_details {
            perplexity.insert("tool_calls".to_owned(), json!(tool_calls));
        }
    }
    let mut metadata = BTreeMap::new();
    if !perplexity.is_empty() {
        metadata.insert("perplexity".to_owned(), Value::Object(perplexity));
    }
    metadata
}

fn agent_failure_error(wire: Option<&AgentErrorWire>) -> Error {
    let kind = match wire.and_then(|err| err.kind.as_deref()) {
        Some("rate_limit_error") => ErrorKind::RateLimited,
        Some("authentication_error") => ErrorKind::Authentication,
        Some("invalid_request_error") => ErrorKind::InvalidInput,
        Some("server_error" | "overloaded_error") => ErrorKind::Unavailable,
        _ => ErrorKind::Provider,
    };
    let mut error = Error::new(kind, "Perplexity Agent response failed");
    if let Some(wire) = wire {
        let mut diagnostics = siumai_core::ResponseDiagnostics::default();
        if let Some(code) = wire
            .code
            .as_deref()
            .and_then(|value| siumai_core::PublicDiagnosticText::new(value).ok())
        {
            diagnostics = diagnostics.with_provider_code(code);
        }
        if let Some(error_type) = wire
            .kind
            .as_deref()
            .and_then(|value| siumai_core::PublicDiagnosticText::new(value).ok())
        {
            diagnostics = diagnostics.with_provider_type(error_type);
        }
        error = error.with_diagnostics(diagnostics);
    }
    error
}

#[derive(Deserialize)]
struct AgentChunkWire {
    #[serde(rename = "type")]
    event_type: String,
    #[serde(default)]
    sequence_number: Option<u64>,
    #[serde(default)]
    response: Option<AgentResponseWire>,
    #[serde(default)]
    item: Option<AgentOutputItemWire>,
    #[serde(default)]
    output_index: Option<usize>,
    #[serde(default)]
    item_id: Option<String>,
    #[serde(default)]
    content_index: Option<usize>,
    #[serde(default)]
    delta: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thought: Option<String>,
    #[serde(default)]
    queries: Option<Vec<String>>,
    #[serde(default)]
    results: Option<Vec<AgentSearchResultWire>>,
    #[serde(default)]
    contents: Option<Vec<AgentFetchedContentWire>>,
    #[serde(default)]
    error: Option<AgentErrorWire>,
    #[serde(default)]
    code: Option<String>,
}

struct TextStreamState {
    text: String,
    ended: bool,
}

struct AgentStreamDecoder {
    requested_model: ModelId,
    warnings: Vec<Warning>,
    response_id: Option<String>,
    response_model: Option<ModelId>,
    started_emitted: bool,
    terminal_seen: bool,
    active_reasoning_id: Option<String>,
    reasoning_text: String,
    text_order: Vec<String>,
    text_states: BTreeMap<String, TextStreamState>,
    output_index_text_ids: BTreeMap<(usize, usize), String>,
    citation_tracker: CitationTracker,
    emitted_citation_urls: BTreeSet<String>,
    collected_citations: Vec<Citation>,
    citation_indices_by_url: BTreeMap<String, usize>,
    search_queries: Vec<String>,
    seen_function_calls: BTreeMap<String, ToolCall>,
    tool_calls: Vec<ToolCall>,
    usage: Usage,
    last_usage_wire: Option<AgentUsageWire>,
}

impl AgentStreamDecoder {
    fn new(requested_model: ModelId, warnings: Vec<Warning>) -> Self {
        Self {
            requested_model,
            warnings,
            response_id: None,
            response_model: None,
            started_emitted: false,
            terminal_seen: false,
            active_reasoning_id: None,
            reasoning_text: String::new(),
            text_order: Vec::new(),
            text_states: BTreeMap::new(),
            output_index_text_ids: BTreeMap::new(),
            citation_tracker: CitationTracker::default(),
            emitted_citation_urls: BTreeSet::new(),
            collected_citations: Vec::new(),
            citation_indices_by_url: BTreeMap::new(),
            search_queries: Vec::new(),
            seen_function_calls: BTreeMap::new(),
            tool_calls: Vec::new(),
            usage: Usage::default(),
            last_usage_wire: None,
        }
    }

    fn ensure_started(&mut self, events: &mut Vec<LanguageStreamEvent>) {
        if !self.started_emitted {
            self.started_emitted = true;
            events.push(LanguageStreamEvent::Started {
                id: self.response_id.clone(),
                model: Some(
                    self.response_model
                        .clone()
                        .unwrap_or_else(|| self.requested_model.clone()),
                ),
            });
        }
    }

    fn resolve_text_id(
        &mut self,
        item_id: Option<&str>,
        output_index: Option<usize>,
        content_index: Option<usize>,
    ) -> String {
        let content_slot = content_index.unwrap_or(0);
        let explicit_id = item_id
            .filter(|id| !id.is_empty())
            .map(|id| match content_index {
                None | Some(0) => id.to_owned(),
                Some(index) => format!("{id}:{index}"),
            });
        if let Some(ref resolved) = explicit_id
            && self.text_states.contains_key(resolved)
        {
            if let Some(out_idx) = output_index {
                self.output_index_text_ids
                    .entry((out_idx, content_slot))
                    .or_insert_with(|| resolved.clone());
            }
            return resolved.clone();
        }
        if let Some(out_idx) = output_index
            && let Some(existing) = self.output_index_text_ids.get(&(out_idx, content_slot))
        {
            return existing.clone();
        }
        let resolved = explicit_id.unwrap_or_else(|| {
            let base = output_index
                .map(|index| index.to_string())
                .unwrap_or_else(|| "text".to_owned());
            match content_index {
                None | Some(0) => base,
                Some(index) => format!("{base}:{index}"),
            }
        });
        if let Some(out_idx) = output_index {
            self.output_index_text_ids
                .insert((out_idx, content_slot), resolved.clone());
        }
        resolved
    }

    fn emit_text_delta(
        &mut self,
        id: String,
        delta: String,
        events: &mut Vec<LanguageStreamEvent>,
    ) {
        if let Some(state) = self.text_states.get(&id)
            && state.ended
        {
            return;
        }
        if !self.text_states.contains_key(&id) {
            self.text_order.push(id.clone());
            self.text_states.insert(
                id.clone(),
                TextStreamState {
                    text: String::new(),
                    ended: false,
                },
            );
            events.push(LanguageStreamEvent::TextStart { id: id.clone() });
        }
        if let Some(state) = self.text_states.get_mut(&id) {
            state.text.push_str(&delta);
        }
        events.push(LanguageStreamEvent::TextDelta { id, delta });
    }

    fn finish_text(
        &mut self,
        id: String,
        full_text: Option<&str>,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        if let Some(state) = self.text_states.get(&id)
            && state.ended
        {
            if let Some(full_text) = full_text
                && full_text != state.text
            {
                return Err(Error::protocol_violation(
                    "Perplexity Agent terminal text conflicted with streamed deltas",
                ));
            }
            return Ok(());
        }
        if let Some(full_text) = full_text {
            let emitted = self
                .text_states
                .get(&id)
                .map_or("", |state| state.text.as_str());
            let Some(remainder) = full_text.strip_prefix(emitted) else {
                return Err(Error::protocol_violation(
                    "Perplexity Agent terminal text conflicted with streamed deltas",
                ));
            };
            if !remainder.is_empty() {
                self.emit_text_delta(id.clone(), remainder.to_owned(), events);
            }
        }
        if let Some(state) = self.text_states.get_mut(&id)
            && !state.ended
        {
            state.ended = true;
            events.push(LanguageStreamEvent::TextEnd { id });
        }
        Ok(())
    }

    fn emit_reasoning_delta(
        &mut self,
        thought: Option<&str>,
        events: &mut Vec<LanguageStreamEvent>,
    ) {
        if let (Some(id), Some(thought)) = (self.active_reasoning_id.as_ref(), thought)
            && !thought.is_empty()
        {
            self.reasoning_text.push_str(thought);
            events.push(LanguageStreamEvent::ReasoningDelta {
                id: id.clone(),
                delta: thought.to_owned(),
            });
        }
    }

    fn emit_citation(
        &mut self,
        citation: Citation,
        has_search_result_id: bool,
        events: &mut Vec<LanguageStreamEvent>,
    ) {
        let Some(url) = citation.url.clone() else {
            return;
        };
        if let Some(&index) = self.citation_indices_by_url.get(&url) {
            if has_search_result_id
                && !self.collected_citations[index]
                    .provider
                    .contains_key("result_id")
            {
                self.collected_citations[index] = citation.clone();
            }
        } else {
            self.citation_indices_by_url
                .insert(url.clone(), self.collected_citations.len());
            self.collected_citations.push(citation.clone());
        }
        if self.emitted_citation_urls.insert(url) {
            events.push(LanguageStreamEvent::Citation(citation));
        }
    }

    fn process_output_item(
        &mut self,
        item: AgentOutputItemWire,
        output_index: Option<usize>,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        match item.item_type.as_str() {
            "message" => {
                for (content_index, part) in
                    item.content.unwrap_or_default().into_iter().enumerate()
                {
                    if part.part_type == "output_text" {
                        let id = self.resolve_text_id(
                            item.id.as_deref(),
                            output_index,
                            Some(content_index),
                        );
                        self.finish_text(id, part.text.as_deref(), events)?;
                    }
                    for annotation in part.annotations.unwrap_or_default() {
                        if let Some(url) = annotation.url {
                            let citation = self.citation_tracker.build_citation(
                                None,
                                url,
                                annotation.title,
                                BTreeMap::new(),
                            )?;
                            self.emit_citation(citation, false, events);
                        }
                    }
                }
            }
            "search_results" => {
                collect_unique_queries(&mut self.search_queries, item.queries.as_deref());
                for result in item.results.unwrap_or_default() {
                    let has_id = result.id.is_some();
                    let citation = self.citation_tracker.record_search_result(result)?;
                    self.emit_citation(citation, has_id, events);
                }
            }
            "fetch_url_results" => {
                for fetched in item.contents.unwrap_or_default() {
                    let citation = self.citation_tracker.record_fetched_content(fetched)?;
                    self.emit_citation(citation, false, events);
                }
            }
            "function_call" => {
                let (raw_arguments, tool_call) =
                    decode_function_call(item.call_id, item.name, item.arguments)?;
                if let Some(existing) = self.seen_function_calls.get(tool_call.id()) {
                    if existing.name() != tool_call.name()
                        || existing.arguments() != tool_call.arguments()
                    {
                        return Err(Error::protocol_violation(
                            "Perplexity Agent stream emitted conflicting function call for the same call_id",
                        ));
                    }
                    return Ok(());
                }
                let call_id = tool_call.id().to_owned();
                let name = tool_call.name().to_owned();
                self.seen_function_calls
                    .insert(call_id.clone(), tool_call.clone());
                events.push(LanguageStreamEvent::ToolInputStart {
                    id: call_id.clone(),
                    name,
                    owner: ExecutionOwner::Local,
                });
                if !raw_arguments.is_empty() {
                    events.push(LanguageStreamEvent::ToolInputDelta {
                        id: call_id,
                        delta: raw_arguments,
                    });
                }
                events.push(LanguageStreamEvent::ToolCall(tool_call.clone()));
                self.tool_calls.push(tool_call);
            }
            _ => {}
        }
        Ok(())
    }

    fn close_open_blocks(&mut self, events: &mut Vec<LanguageStreamEvent>) {
        if let Some(id) = self.active_reasoning_id.take() {
            events.push(LanguageStreamEvent::ReasoningEnd { id });
        }
        for id in &self.text_order {
            if let Some(state) = self.text_states.get_mut(id)
                && !state.ended
            {
                state.ended = true;
                events.push(LanguageStreamEvent::TextEnd { id: id.clone() });
            }
        }
    }

    fn partial_output(&self) -> Option<PartialLanguageOutput> {
        let max_items = siumai_core::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_COUNT_LIMIT;
        let max_item_text =
            siumai_core::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT.saturating_sub(2048);
        let mut remaining_total =
            siumai_core::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_TOTAL_BYTE_LIMIT.saturating_sub(4096);
        let mut parts = Vec::new();
        if !self.reasoning_text.is_empty() && parts.len() < max_items && remaining_total > 0 {
            let truncated =
                truncate_utf8_prefix(&self.reasoning_text, max_item_text.min(remaining_total));
            if !truncated.is_empty() {
                remaining_total = remaining_total.saturating_sub(truncated.len());
                parts.push(PartialLanguageOutputPart::Reasoning { text: truncated });
            }
        }
        for id in &self.text_order {
            if parts.len() >= max_items || remaining_total == 0 {
                break;
            }
            if let Some(state) = self.text_states.get(id)
                && !state.text.is_empty()
            {
                let truncated =
                    truncate_utf8_prefix(&state.text, max_item_text.min(remaining_total));
                if !truncated.is_empty() {
                    remaining_total = remaining_total.saturating_sub(truncated.len());
                    parts.push(PartialLanguageOutputPart::Text { text: truncated });
                }
            }
        }
        if parts.is_empty() && self.usage == Usage::default() {
            return None;
        }
        PartialLanguageOutput::new(parts, self.usage.clone())
            .or_else(|err| {
                if self.usage != Usage::default() {
                    PartialLanguageOutput::new(Vec::new(), self.usage.clone())
                } else {
                    Err(err)
                }
            })
            .ok()
    }
}

fn truncate_utf8_prefix(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_owned()
}

impl SseStreamDecoder for AgentStreamDecoder {
    type Event = LanguageStreamEvent;

    fn start(&mut self, _context: StreamResponseContext) -> Result<(), Error> {
        Ok(())
    }

    fn decode(&mut self, data: &str) -> Result<Vec<Self::Event>, Error> {
        if self.terminal_seen {
            return Err(Error::protocol_violation(
                "Perplexity Agent SSE stream emitted a frame after its terminal event",
            ));
        }
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(Vec::new());
        }
        let chunk: AgentChunkWire = serde_json::from_str(trimmed).map_err(|source| {
            Error::protocol_violation("Perplexity Agent SSE frame is not valid JSON")
                .with_source(source)
        })?;
        let mut events = Vec::new();
        match chunk.event_type.as_str() {
            "response.created" | "response.in_progress" => {
                if let Some(response) = chunk.response {
                    if response.id.is_some() {
                        self.response_id = response.id;
                    }
                    if let Some(model) = response.model
                        && !model.is_empty()
                        && let Ok(parsed) = ModelId::new(model)
                    {
                        self.response_model = Some(parsed);
                    }
                }
                self.ensure_started(&mut events);
            }
            "response.output_text.delta" => {
                self.ensure_started(&mut events);
                if let Some(delta) = chunk.delta
                    && !delta.is_empty()
                {
                    let id = self.resolve_text_id(
                        chunk.item_id.as_deref(),
                        chunk.output_index,
                        chunk.content_index,
                    );
                    self.emit_text_delta(id, delta, &mut events);
                }
            }
            "response.output_text.done" => {
                self.ensure_started(&mut events);
                let id = self.resolve_text_id(
                    chunk.item_id.as_deref(),
                    chunk.output_index,
                    chunk.content_index,
                );
                self.finish_text(id, chunk.text.as_deref(), &mut events)?;
            }
            "response.reasoning.started" => {
                self.ensure_started(&mut events);
                if let Some(previous) = self.active_reasoning_id.take() {
                    events.push(LanguageStreamEvent::ReasoningEnd { id: previous });
                }
                let id = format!("reasoning-{}", chunk.sequence_number.unwrap_or(0));
                self.active_reasoning_id = Some(id.clone());
                events.push(LanguageStreamEvent::ReasoningStart { id });
                self.emit_reasoning_delta(chunk.thought.as_deref(), &mut events);
            }
            "response.reasoning.search_queries" => {
                self.ensure_started(&mut events);
                self.emit_reasoning_delta(chunk.thought.as_deref(), &mut events);
                collect_unique_queries(&mut self.search_queries, chunk.queries.as_deref());
            }
            "response.reasoning.fetch_url_queries" => {
                self.ensure_started(&mut events);
                self.emit_reasoning_delta(chunk.thought.as_deref(), &mut events);
            }
            "response.reasoning.search_results" => {
                self.ensure_started(&mut events);
                self.emit_reasoning_delta(chunk.thought.as_deref(), &mut events);
                for result in chunk.results.unwrap_or_default() {
                    let has_id = result.id.is_some();
                    let citation = self.citation_tracker.record_search_result(result)?;
                    self.emit_citation(citation, has_id, &mut events);
                }
            }
            "response.reasoning.fetch_url_results" => {
                self.ensure_started(&mut events);
                self.emit_reasoning_delta(chunk.thought.as_deref(), &mut events);
                for fetched in chunk.contents.unwrap_or_default() {
                    let citation = self.citation_tracker.record_fetched_content(fetched)?;
                    self.emit_citation(citation, false, &mut events);
                }
            }
            "response.reasoning.stopped" => {
                self.ensure_started(&mut events);
                self.emit_reasoning_delta(chunk.thought.as_deref(), &mut events);
                if let Some(id) = self.active_reasoning_id.take() {
                    events.push(LanguageStreamEvent::ReasoningEnd { id });
                }
            }
            "response.output_item.done" => {
                self.ensure_started(&mut events);
                if let Some(item) = chunk.item {
                    self.process_output_item(item, chunk.output_index, &mut events)?;
                }
            }
            "response.completed" | "response.incomplete" => {
                let response_wire = chunk.response;
                if let Some(ref response) = response_wire {
                    if response.id.is_some() {
                        self.response_id = response.id.clone();
                    }
                    if let Some(ref model) = response.model
                        && !model.is_empty()
                        && let Ok(parsed) = ModelId::new(model.clone())
                    {
                        self.response_model = Some(parsed);
                    }
                }
                let nested_status = response_wire
                    .as_ref()
                    .and_then(|response| response.status.as_deref());
                let nested_error = response_wire
                    .as_ref()
                    .and_then(|response| response.error.as_ref())
                    .or(chunk.error.as_ref());
                if nested_error.is_some() || nested_status == Some("failed") {
                    if let Some(usage_wire) = response_wire
                        .as_ref()
                        .and_then(|response| response.usage.as_ref())
                    {
                        self.usage = convert_usage(Some(usage_wire));
                    }
                    self.close_open_blocks(&mut events);
                    self.terminal_seen = true;
                    events.push(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                        error: agent_failure_error(nested_error),
                        partial: self.partial_output(),
                    }));
                    return Ok(events);
                }
                if nested_status == Some("cancelled") {
                    if let Some(usage_wire) = response_wire
                        .as_ref()
                        .and_then(|response| response.usage.as_ref())
                    {
                        self.usage = convert_usage(Some(usage_wire));
                    }
                    let reason = response_wire
                        .as_ref()
                        .and_then(|response| response.incomplete_details.as_ref())
                        .map(|details| details.reason.as_str())
                        .filter(|reason| !reason.is_empty())
                        .unwrap_or("Perplexity Agent response was cancelled")
                        .to_owned();
                    self.close_open_blocks(&mut events);
                    self.terminal_seen = true;
                    events.push(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                        reason,
                        partial: self.partial_output(),
                    }));
                    return Ok(events);
                }
                match (chunk.event_type.as_str(), nested_status) {
                    ("response.incomplete", Some("completed" | "in_progress" | "queued")) => {
                        return Err(Error::protocol_violation(
                            "Perplexity Agent response.incomplete event contradicted its response status",
                        ));
                    }
                    ("response.completed", Some("incomplete" | "in_progress" | "queued")) => {
                        return Err(Error::protocol_violation(
                            "Perplexity Agent response.completed event contradicted its response status",
                        ));
                    }
                    _ => {}
                }
                self.ensure_started(&mut events);
                let mut status = None;
                let mut incomplete_reason = None;
                if let Some(response) = response_wire {
                    status = response.status;
                    incomplete_reason = response.incomplete_details.map(|details| details.reason);
                    for (index, item) in response.output.into_iter().enumerate() {
                        self.process_output_item(item, Some(index), &mut events)?;
                    }
                    if let Some(usage_wire) = response.usage {
                        self.usage = convert_usage(Some(&usage_wire));
                        self.last_usage_wire = Some(usage_wire);
                        events.push(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                            self.usage.clone(),
                        )));
                    }
                }
                self.close_open_blocks(&mut events);
                let mut content = Vec::new();
                if !self.reasoning_text.is_empty() {
                    content.push(ContentPart::Reasoning {
                        text: self.reasoning_text.clone(),
                    });
                }
                for id in &self.text_order {
                    if let Some(state) = self.text_states.get(id)
                        && !state.text.is_empty()
                    {
                        content.push(ContentPart::Text {
                            text: state.text.clone(),
                        });
                    }
                }
                for call in &self.tool_calls {
                    content.push(ContentPart::ToolCall(call.clone()));
                }
                for citation in &self.collected_citations {
                    content.push(ContentPart::Citation(citation.clone()));
                }
                let termination = map_termination(
                    status
                        .as_deref()
                        .or(Some(if chunk.event_type == "response.incomplete" {
                            "incomplete"
                        } else {
                            "completed"
                        })),
                    incomplete_reason.as_deref(),
                    !self.tool_calls.is_empty(),
                );
                let metadata =
                    build_provider_metadata(self.last_usage_wire.as_ref(), &self.search_queries);
                let mut response = LanguageResponse::new(termination, content, self.usage.clone())
                    .map_err(|source| {
                        Error::protocol_violation(
                            "Perplexity Agent stream produced invalid response",
                        )
                        .with_source(source)
                    })?
                    .with_model(
                        self.response_model
                            .clone()
                            .unwrap_or_else(|| self.requested_model.clone()),
                    )
                    .with_provider_metadata(metadata)
                    .with_warnings(self.warnings.clone());
                if let Some(id) = &self.response_id {
                    response = response.with_id(id.clone());
                }
                self.terminal_seen = true;
                events.push(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                    response: Box::new(response),
                }));
            }
            "response.failed" | "error" => {
                if let Some(usage_wire) = chunk
                    .response
                    .as_ref()
                    .and_then(|response| response.usage.as_ref())
                {
                    self.usage = convert_usage(Some(usage_wire));
                }
                let top_level_error = chunk.code.map(|code| AgentErrorWire {
                    code: Some(code),
                    kind: None,
                });
                let error_wire = chunk
                    .error
                    .as_ref()
                    .or_else(|| {
                        chunk
                            .response
                            .as_ref()
                            .and_then(|response| response.error.as_ref())
                    })
                    .or(top_level_error.as_ref());
                self.close_open_blocks(&mut events);
                self.terminal_seen = true;
                events.push(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                    error: agent_failure_error(error_wire),
                    partial: self.partial_output(),
                }));
            }
            _ => {}
        }
        Ok(events)
    }

    fn is_terminal(&self, event: &Self::Event) -> bool {
        event.terminal().is_some()
    }

    fn finish(&mut self) -> Result<Vec<Self::Event>, Error> {
        if self.terminal_seen {
            return Ok(Vec::new());
        }
        let mut events = Vec::new();
        self.close_open_blocks(&mut events);
        self.terminal_seen = true;
        events.push(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error: Error::unexpected_eof(),
            partial: self.partial_output(),
        }));
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_decoder() -> AgentStreamDecoder {
        AgentStreamDecoder::new(ModelId::new("perplexity/sonar").unwrap(), Vec::new())
    }

    #[test]
    fn terminal_events_validate_nested_error_cancellation_status_and_top_level_error() {
        // 1. response.completed carrying nested error must fail without emitting tool calls.
        let mut with_error = test_decoder();
        with_error
            .decode(
                &json!({
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "partial"
                })
                .to_string(),
            )
            .unwrap();
        let events = with_error
            .decode(
                &json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp-err",
                        "status": "failed",
                        "error": {"type": "rate_limit_error", "code": "rate_limit"},
                        "output": [{
                            "type": "function_call",
                            "call_id": "call-1",
                            "name": "lookup",
                            "arguments": "{}"
                        }]
                    }
                })
                .to_string(),
            )
            .unwrap();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
        );
        let Some(StreamTerminal::Failed { error, partial }) =
            events.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected failed terminal: {events:?}");
        };
        assert_eq!(error.kind(), ErrorKind::RateLimited);
        assert_eq!(
            partial
                .as_ref()
                .and_then(PartialLanguageOutput::output_text)
                .as_deref(),
            Some("partial")
        );

        // 2. response.completed with cancelled status emits Cancelled terminal.
        let mut cancelled = test_decoder();
        let events = cancelled
            .decode(
                &json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp-cancel",
                        "status": "cancelled",
                        "incomplete_details": {"reason": "user_cancelled"},
                        "output": null
                    }
                })
                .to_string(),
            )
            .unwrap();
        assert!(matches!(
            events.last().and_then(LanguageStreamEvent::terminal),
            Some(StreamTerminal::Cancelled { reason, .. }) if reason == "user_cancelled"
        ));

        // 3. Contradictory event type vs nested status fails with ProtocolViolation.
        for (event_type, status) in [
            ("response.incomplete", "completed"),
            ("response.completed", "incomplete"),
            ("response.completed", "in_progress"),
        ] {
            let mut dec = test_decoder();
            let err = dec
                .decode(
                    &json!({
                        "type": event_type,
                        "response": {
                            "id": "resp-bad",
                            "status": status,
                            "output": []
                        }
                    })
                    .to_string(),
                )
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
        }

        // 4. Top-level `"type": "error"` SSE event emits Failed terminal.
        let mut top_error = test_decoder();
        let events = top_error
            .decode(
                &json!({
                    "type": "error",
                    "error": {"type": "server_error", "code": "internal"}
                })
                .to_string(),
            )
            .unwrap();
        assert!(matches!(
            events.as_slice(),
            [LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. })]
                if error.kind() == ErrorKind::Unavailable
        ));
    }

    #[test]
    fn function_calls_require_identity_dedup_identical_and_reject_conflicts() {
        let model = ModelId::new("perplexity/sonar").unwrap();

        // Non-streaming rejects missing/empty call_id or name instead of dropping.
        for item in [
            json!({"type": "function_call", "name": "lookup", "arguments": "{}"}),
            json!({"type": "function_call", "call_id": "   ", "name": "lookup", "arguments": "{}"}),
            json!({"type": "function_call", "call_id": "c1", "arguments": "{}"}),
            json!({"type": "function_call", "call_id": "c1", "name": "", "arguments": "{}"}),
        ] {
            let body = serde_json::to_vec(&json!({
                "id": "resp-1",
                "status": "completed",
                "output": [item]
            }))
            .unwrap();
            let err = decode_agent_response(&body, &model, Vec::new()).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
        }

        // Streaming deduplicates identical function_call across output_item.done and response.completed.
        let mut ok_dec = test_decoder();
        let done_events = ok_dec
            .decode(
                &json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "lookup",
                        "arguments": "{\"a\":1,\"b\":2}"
                    }
                })
                .to_string(),
            )
            .unwrap();
        assert_eq!(
            done_events
                .iter()
                .filter(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
                .count(),
            1
        );
        let terminal_events = ok_dec
            .decode(
                &json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp-dup-ok",
                        "status": "completed",
                        "output": [{
                            "type": "function_call",
                            "call_id": "call-1",
                            "name": "lookup",
                            "arguments": "{\"b\": 2, \"a\": 1}"
                        }]
                    }
                })
                .to_string(),
            )
            .unwrap();
        assert_eq!(
            terminal_events
                .iter()
                .filter(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
                .count(),
            0
        );
        let Some(StreamTerminal::Completed { response }) = terminal_events
            .last()
            .and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected completed terminal");
        };
        assert_eq!(response.tool_calls().count(), 1);

        // Streaming rejects conflicting name or arguments for the same call_id.
        for conflicting in [
            json!({"type": "function_call", "call_id": "call-1", "name": "other", "arguments": "{\"a\":1}"}),
            json!({"type": "function_call", "call_id": "call-1", "name": "lookup", "arguments": "{\"a\":2}"}),
        ] {
            let mut dec = test_decoder();
            dec.decode(
                &json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "lookup",
                        "arguments": "{\"a\":1}"
                    }
                })
                .to_string(),
            )
            .unwrap();
            let err = dec
                .decode(
                    &json!({
                        "type": "response.completed",
                        "response": {
                            "id": "resp-conflict",
                            "status": "completed",
                            "output": [conflicting]
                        }
                    })
                    .to_string(),
                )
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
            assert!(err.message().contains("conflicting function call"));
        }
    }

    #[test]
    fn output_index_slot_reconciles_later_item_id_and_rejects_conflicting_terminal_text() {
        // Delta omits item_id; output_item.done & response.completed include item.id at the same output_index.
        let mut dec = test_decoder();
        dec.decode(
            &json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "Hello "
            })
            .to_string(),
        )
        .unwrap();
        dec.decode(
            &json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_late_id",
                    "content": [{"type": "output_text", "text": "Hello world"}]
                }
            })
            .to_string(),
        )
        .unwrap();
        let events = dec
            .decode(
                &json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp-reconcile",
                        "status": "completed",
                        "output": [{
                            "type": "message",
                            "id": "msg_late_id",
                            "content": [{"type": "output_text", "text": "Hello world"}]
                        }]
                    }
                })
                .to_string(),
            )
            .unwrap();
        let Some(StreamTerminal::Completed { response }) =
            events.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected completed terminal");
        };
        assert_eq!(response.output_text().as_deref(), Some("Hello world"));

        // Conflicting terminal text fails with ProtocolViolation (both before and after TextEnd).
        let mut conflict_open = test_decoder();
        conflict_open
            .decode(
                &json!({
                    "type": "response.output_text.delta",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "Hello"
                })
                .to_string(),
            )
            .unwrap();
        let err = conflict_open
            .decode(
                &json!({
                    "type": "response.output_text.done",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "text": "Goodbye"
                })
                .to_string(),
            )
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
        assert!(err.message().contains("terminal text conflicted"));

        let mut conflict_closed = test_decoder();
        conflict_closed
            .decode(
                &json!({
                    "type": "response.output_text.delta",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "Hello"
                })
                .to_string(),
            )
            .unwrap();
        conflict_closed
            .decode(
                &json!({
                    "type": "response.output_text.done",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "text": "Hello"
                })
                .to_string(),
            )
            .unwrap();
        let err = conflict_closed
            .decode(
                &json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp-closed-conflict",
                        "status": "completed",
                        "output": [{
                            "type": "message",
                            "id": "msg_1",
                            "content": [{"type": "output_text", "text": "Hello mutated"}]
                        }]
                    }
                })
                .to_string(),
            )
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
        assert!(err.message().contains("terminal text conflicted"));
    }

    #[test]
    fn tolerates_null_output_and_null_incomplete_reason() {
        let model = ModelId::new("perplexity/sonar").unwrap();
        let body = serde_json::to_vec(&json!({
            "id": "resp-nulls",
            "status": "incomplete",
            "incomplete_details": {"reason": null},
            "output": null
        }))
        .unwrap();
        let response = decode_agent_response(&body, &model, Vec::new()).unwrap();
        assert_eq!(
            response.termination(),
            &LanguageTermination::Incomplete(LanguageIncompleteReason::Other(
                "incomplete".to_owned()
            ))
        );

        let mut dec = test_decoder();
        let events = dec
            .decode(
                &json!({
                    "type": "response.incomplete",
                    "response": {
                        "id": "resp-null-stream",
                        "status": "incomplete",
                        "incomplete_details": {},
                        "output": null
                    }
                })
                .to_string(),
            )
            .unwrap();
        assert!(matches!(
            events.last().and_then(LanguageStreamEvent::terminal),
            Some(StreamTerminal::Completed { response })
                if response.termination()
                    == &LanguageTermination::Incomplete(LanguageIncompleteReason::Other(
                        "incomplete".to_owned()
                    ))
        ));
    }

    #[test]
    fn citation_url_validation_and_bounds_reject_unsafe_inputs() {
        assert!(valid_citation_url("https://example.org/papers/fixture"));
        assert!(valid_citation_url("http://example.org/docs?id=1"));
        for invalid in [
            "ftp://example.org/file",
            "https://user:pass@example.org/file",
            "https://@example.org/file",
            "https:///file",
            "https://example.org/a\\b",
            "https://example.org/a\nb",
        ] {
            assert!(!valid_citation_url(invalid), "expected invalid: {invalid}");
        }

        let mut tracker = CitationTracker::default();
        let sanitized = tracker
            .build_citation(
                None,
                "https://example.org/a".to_owned(),
                Some("A\nB".to_owned()),
                BTreeMap::new(),
            )
            .unwrap();
        assert!(sanitized.title.is_none());

        let err = tracker
            .build_citation(
                None,
                format!("https://example.org/{}", "x".repeat(MAX_CITATION_URL_BYTES)),
                None,
                BTreeMap::new(),
            )
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ResponseLimit);

        let err = tracker
            .build_citation(
                None,
                "https://example.org/b".to_owned(),
                Some("x".repeat(MAX_CITATION_TITLE_BYTES + 1)),
                BTreeMap::new(),
            )
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ResponseLimit);

        let err = tracker
            .build_citation(
                None,
                "ftp://example.org/file".to_owned(),
                None,
                BTreeMap::new(),
            )
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Protocol);
    }
}
