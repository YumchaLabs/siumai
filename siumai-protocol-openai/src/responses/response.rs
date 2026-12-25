//! Non-streaming Responses decoding and canonical projection.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::{Map, Value, json};
use siumai_core::{
    Citation, ContentPart, DEFAULT_OPAQUE_ITEM_LIMIT, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error,
    ErrorContext, ErrorKind, LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse,
    LanguageResponseError, LanguageTermination, ModelId, OpaqueProviderItem, PartialLanguageOutput,
    PartialLanguageOutputPart, ProviderItemRelation, ProviderProvenance, ProviderScope,
    ResponseDiagnostics, ToolCall, Usage, UsageUpdateKind, UsageValue, Warning, WarningKind,
};

use crate::openai_error::classify_stream_error;
use crate::usage::merge_observed_count;

use super::replay::{validate_replay_item, validate_video_history};
use super::wire::{
    AnnotationWire, ItemStatus, MessageItemWire, OutputContentPart, OutputItem,
    ProviderToolItemWire, ResponseStatus, ResponseUsageWire, ResponseWire,
};
use super::{OPENAI_RESPONSES_OPAQUE_KIND, OPENAI_RESPONSES_PROTOCOL};

const MAX_USAGE_EXTRA_ENTRIES: usize = 32;
const MAX_USAGE_EXTRA_KEY_BYTES: usize = 128;
const MAX_USAGE_EXTRA_BYTES: usize = 32 * 1024;
const MAX_METADATA_LABEL_BYTES: usize = 128;

pub(super) fn is_client_tool_search_call(item: &OutputItem) -> bool {
    matches!(
        item,
        OutputItem::ProviderTool(tool)
            if tool.kind() == "tool_search_call"
                && tool.raw.get("execution").and_then(Value::as_str) == Some("client")
    )
}

pub(super) fn client_tool_search_arguments(tool: &ProviderToolItemWire) -> Result<Value, Error> {
    match tool.raw.get("arguments") {
        None | Some(Value::Null) => Ok(json!({})),
        Some(Value::String(raw)) => {
            if raw.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "OpenAI tool_search_call arguments exceeded the byte limit",
                ));
            }
            Ok(serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.clone())))
        }
        Some(value) => {
            let encoded_len = serde_json::to_vec(value)
                .map_err(|source| {
                    Error::protocol_violation("OpenAI tool_search_call arguments were invalid JSON")
                        .with_source(source)
                })?
                .len();
            if encoded_len > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "OpenAI tool_search_call arguments exceeded the byte limit",
                ));
            }
            Ok(value.clone())
        }
    }
}

/// A lossless native response paired with its portable call outcome.
pub struct DecodedResponse {
    native: ResponseWire,
    portable: Result<LanguageResponse, Error>,
}

impl fmt::Debug for DecodedResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecodedResponse")
            .field("native_status", &self.native.status)
            .field("native_output_items", &self.native.output.len())
            .field(
                "portable_outcome",
                &match &self.portable {
                    Ok(response) => match response.termination() {
                        LanguageTermination::Completed(_) => "completed",
                        LanguageTermination::Incomplete(_) => "incomplete",
                        _ => "other",
                    },
                    Err(error) if error.kind() == ErrorKind::Cancelled => "cancelled",
                    Err(_) => "failed",
                },
            )
            .field(
                "portable_content_parts",
                &self
                    .portable
                    .as_ref()
                    .ok()
                    .map(|response| response.content().len()),
            )
            .field(
                "has_partial_output",
                &self
                    .portable
                    .as_ref()
                    .err()
                    .is_some_and(|error| error.partial().is_some()),
            )
            .finish_non_exhaustive()
    }
}

impl DecodedResponse {
    pub fn native(&self) -> &ResponseWire {
        &self.native
    }

    pub fn portable(&self) -> Result<&LanguageResponse, &Error> {
        self.portable.as_ref()
    }

    pub fn status(&self) -> &ResponseStatus {
        &self.native.status
    }

    pub fn into_parts(self) -> (ResponseWire, Result<LanguageResponse, Error>) {
        (self.native, self.portable)
    }

    /// Convert a decoded terminal resource into the stable call result contract.
    ///
    /// Convert a decoded terminal resource into the portable language-call outcome.
    pub fn into_result(self) -> Result<LanguageResponse, Error> {
        self.portable
    }
}

/// Decode any Responses resource, including background queued/in-progress state.
///
/// This native entry point deliberately does not project into `LanguageResponse`,
/// whose stable contract is terminal-only. Provider-specific background APIs can
/// poll this resource and pass a terminal body to [`decode_response`] later.
pub fn decode_response_resource(body: &[u8]) -> Result<ResponseWire, Error> {
    let native = serde_json::from_slice::<ResponseWire>(body).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "provider returned malformed OpenAI Responses JSON",
        )
        .with_source(source)
    })?;
    validate_resource_identity(&native)?;
    Ok(native)
}

/// Decode a complete non-streaming Responses JSON body without flattening native
/// output items into chat-only structures.
pub fn decode_response(
    body: &[u8],
    scope: &ProviderScope,
    requested_model: &ModelId,
) -> Result<DecodedResponse, Error> {
    let native = decode_response_resource(body)?;
    decode_response_wire(native, scope, requested_model)
}

pub(crate) fn decode_response_wire(
    native: ResponseWire,
    scope: &ProviderScope,
    requested_model: &ModelId,
) -> Result<DecodedResponse, Error> {
    decode_response_wire_with_replay(native, scope, requested_model, true)
}

pub(crate) fn decode_response_wire_with_replay(
    native: ResponseWire,
    scope: &ProviderScope,
    requested_model: &ModelId,
    include_native_replay: bool,
) -> Result<DecodedResponse, Error> {
    validate_resource_identity(&native)?;
    if matches!(
        &native.status,
        ResponseStatus::Queued | ResponseStatus::InProgress | ResponseStatus::Other(_)
    ) {
        return Err(protocol_error(
            "OpenAI returned a non-terminal or unknown Responses status to a terminal decoder",
        ));
    }

    let portable = match &native.status {
        ResponseStatus::Completed | ResponseStatus::Incomplete => project_terminal_response(
            &native,
            scope,
            include_native_replay,
            native.usage.as_ref().map(decode_usage).unwrap_or_default(),
        )?,
        ResponseStatus::Failed => Err(failed_call_error(
            &native,
            scope,
            requested_model,
            ResponseDiagnostics::default(),
        )),
        ResponseStatus::Cancelled => Err(cancelled_call_error(&native, scope, requested_model)),
        ResponseStatus::Queued | ResponseStatus::InProgress | ResponseStatus::Other(_) => {
            return Err(protocol_error(
                "OpenAI returned a non-terminal or unknown Responses status to a terminal decoder",
            ));
        }
    };
    Ok(DecodedResponse { native, portable })
}

fn native_projection_limited(response: &ResponseWire, error: &Error) -> bool {
    error.kind() == ErrorKind::ResponseLimit
        && response.output.iter().any(|item| {
            matches!(item, OutputItem::Video(_)) || super::replay::is_timing_kind(item.kind())
        })
}

fn validate_resource_identity(native: &ResponseWire) -> Result<(), Error> {
    if native.id.trim().is_empty() {
        return Err(protocol_error("OpenAI Responses resource omitted its ID"));
    }
    if native.model.trim().is_empty() {
        return Err(protocol_error(
            "OpenAI Responses resource omitted its model ID",
        ));
    }
    ModelId::new(native.model.clone()).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "OpenAI Responses resource contained an invalid model ID",
        )
        .with_source(source)
    })?;
    Ok(())
}

pub(super) fn project_terminal_response(
    native: &ResponseWire,
    scope: &ProviderScope,
    include_native_replay: bool,
    usage: Usage,
) -> Result<Result<LanguageResponse, Error>, Error> {
    let video_replay = validate_video_history(&native.output).and_then(|()| {
        native
            .output
            .iter()
            .filter(|item| matches!(item, OutputItem::Video(_)))
            .try_for_each(validate_replay_item)
    });
    if let Err(source) = video_replay {
        return Ok(Err(Error::unsupported(
            "OpenAI video history is not replayable inline; use native Responses and stored continuation when available",
        )
        .with_source(source)));
    }
    match project_response(native, scope, include_native_replay, usage) {
        Err(error) if !native_projection_limited(native, &error) => Err(error),
        outcome => Ok(outcome),
    }
}

fn project_response(
    native: &ResponseWire,
    scope: &ProviderScope,
    include_native_replay: bool,
    usage: Usage,
) -> Result<LanguageResponse, Error> {
    let response_model = ModelId::new(native.model.clone()).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "OpenAI Responses resource contained an invalid model ID",
        )
        .with_source(source)
    })?;
    let mut content = Vec::new();
    for item in &native.output {
        project_item(
            item,
            &native.status,
            scope,
            &response_model,
            include_native_replay,
            &mut content,
        )?;
    }

    let termination = response_termination(native, &content)?;
    let mut warnings = Vec::new();
    if matches!(&native.status, ResponseStatus::Incomplete) {
        warnings.push(Warning::new(
            WarningKind::PartialResult,
            "OpenAI returned an incomplete Responses result",
        ));
    }

    let mut provider = BTreeMap::new();
    provider.insert(
        OPENAI_RESPONSES_PROTOCOL.to_string(),
        response_metadata(native),
    );

    LanguageResponse::new(termination, content, usage)
        .map(|response| {
            response
                .with_id(native.id.clone())
                .with_model(response_model)
                .with_warnings(warnings)
                .with_provider_metadata(provider)
        })
        .map_err(|source| {
            if matches!(source, LanguageResponseError::OpaqueProviderItems(_))
                && native.output.iter().any(|item| {
                    matches!(item, OutputItem::Video(_))
                        || super::replay::is_timing_kind(item.kind())
                })
            {
                return Error::new(
                    ErrorKind::ResponseLimit,
                    "OpenAI output exceeded the portable replay budget; use native Responses",
                )
                .with_source(source);
            }
            Error::new(
                ErrorKind::Protocol,
                "OpenAI Responses resource produced an invalid canonical response",
            )
            .with_source(source)
        })
}

fn project_item(
    item: &OutputItem,
    response_status: &ResponseStatus,
    scope: &ProviderScope,
    model: &ModelId,
    include_native_replay: bool,
    content: &mut Vec<ContentPart>,
) -> Result<(), Error> {
    match item {
        OutputItem::Message(message) => project_message(message, content),
        OutputItem::Reasoning(reasoning) => {
            content.extend(
                reasoning
                    .summary
                    .iter()
                    .chain(reasoning.content.iter())
                    .map(|part| ContentPart::Reasoning {
                        text: part.text.clone(),
                    }),
            );
        }
        OutputItem::FunctionCall(call) if call.arguments.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT => {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "OpenAI function call arguments exceeded the byte limit",
            ));
        }
        OutputItem::FunctionCall(call)
            if matches!(response_status, ResponseStatus::Incomplete)
                && matches!(
                    call.status,
                    Some(ItemStatus::InProgress | ItemStatus::Incomplete | ItemStatus::Failed)
                ) => {}
        OutputItem::FunctionCall(call) => match serde_json::from_str::<Value>(&call.arguments) {
            Ok(arguments) => {
                let tool_call = ToolCall::local(call.call_id.clone(), call.name.clone(), arguments)
                    .map_err(|source| {
                        Error::new(
                            ErrorKind::Protocol,
                            "OpenAI function call violated the canonical tool contract",
                        )
                        .with_source(source)
                    })?;
                content.push(ContentPart::ToolCall(tool_call));
            }
            Err(source) if matches!(response_status, ResponseStatus::Completed) => {
                return Err(Error::new(
                    ErrorKind::Protocol,
                    "OpenAI function call contained incomplete or invalid JSON arguments",
                )
                .with_source(source));
            }
            Err(_) => {}
        },
        OutputItem::CustomToolCall(call) if call.input.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT => {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "OpenAI custom tool call input exceeded the byte limit",
            ));
        }
        OutputItem::CustomToolCall(call)
            if matches!(response_status, ResponseStatus::Incomplete)
                && matches!(
                    call.status,
                    Some(ItemStatus::InProgress | ItemStatus::Incomplete | ItemStatus::Failed)
                ) => {}
        OutputItem::CustomToolCall(call) => {
            let tool_call = ToolCall::local(
                call.call_id.clone(),
                call.name.clone(),
                Value::String(call.input.clone()),
            )
            .map_err(|source| {
                Error::new(
                    ErrorKind::Protocol,
                    "OpenAI custom tool call violated the canonical tool contract",
                )
                .with_source(source)
            })?;
            content.push(ContentPart::ToolCall(tool_call));
        }
        OutputItem::ProviderTool(tool) if is_client_tool_search_call(item) => {
            let incomplete = matches!(response_status, ResponseStatus::Incomplete)
                && matches!(tool.status(), Some("in_progress" | "incomplete" | "failed"));
            if !incomplete {
                let call_id = tool.call_id().ok_or_else(|| {
                    protocol_error("OpenAI client tool_search_call omitted its call_id")
                })?;
                let arguments = client_tool_search_arguments(tool)?;
                let tool_call =
                    ToolCall::local(call_id, "tool_search", arguments).map_err(|source| {
                        Error::new(
                            ErrorKind::Protocol,
                            "OpenAI client tool_search_call violated the canonical tool contract",
                        )
                        .with_source(source)
                    })?;
                content.push(ContentPart::ToolCall(tool_call));
            }
        }
        OutputItem::Program(_) | OutputItem::ProgramOutput(_) => {}
        OutputItem::Video(_) | OutputItem::ProviderTool(_) | OutputItem::Unknown(_) => {}
    }

    if include_native_replay {
        content.push(ContentPart::ProviderOpaque(opaque_item(
            item, scope, model,
        )?));
    }
    Ok(())
}

fn project_message(message: &MessageItemWire, content: &mut Vec<ContentPart>) {
    for part in &message.content {
        match part {
            OutputContentPart::Text(text) => {
                content.push(ContentPart::Text {
                    text: text.text.clone(),
                });
                content.extend(
                    text.annotations
                        .iter()
                        .enumerate()
                        .map(|(index, annotation)| {
                            ContentPart::Citation(project_citation(&message.id, index, annotation))
                        }),
                );
            }
            OutputContentPart::Refusal(refusal) => {
                content.push(ContentPart::Refusal {
                    reason: Some(refusal.refusal.clone()),
                });
            }
            OutputContentPart::Unknown(_) => {}
        }
    }
}

pub(crate) fn project_citation(
    message_id: &str,
    index: usize,
    annotation: &AnnotationWire,
) -> Citation {
    let source_id = annotation
        .fields
        .get("file_id")
        .or_else(|| annotation.fields.get("container_id"))
        .or_else(|| annotation.fields.get("url"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("{message_id}:annotation:{index}"));
    Citation {
        source_id,
        title: annotation
            .fields
            .get("title")
            .or_else(|| annotation.fields.get("filename"))
            .and_then(Value::as_str)
            .map(str::to_string),
        url: annotation
            .fields
            .get("url")
            .and_then(Value::as_str)
            .map(str::to_string),
        start: annotation.fields.get("start_index").and_then(Value::as_u64),
        end: annotation.fields.get("end_index").and_then(Value::as_u64),
        provider: BTreeMap::new(),
    }
}

pub(crate) fn opaque_item(
    item: &OutputItem,
    scope: &ProviderScope,
    model: &ModelId,
) -> Result<OpaqueProviderItem, Error> {
    if matches!(item, OutputItem::Video(_)) {
        crate::outbound::json_size(
            item,
            siumai_core::OpaqueProviderBudget::default().max_item_bytes(),
        )
        .map_err(|source| {
            Error::new(
                ErrorKind::ResponseLimit,
                "OpenAI video output exceeded the portable replay limit; use native Responses",
            )
            .with_source(source)
        })?;
    }
    let data = item.to_value().map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "failed to preserve an OpenAI Responses output item",
        )
        .with_source(source)
    })?;
    let provenance = ProviderProvenance::from_scope(scope, model.clone()).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "OpenAI Responses replay requires an explicit provider replay domain",
        )
        .with_source(source)
    })?;
    let mut builder = OpaqueProviderItem::builder(provenance, OPENAI_RESPONSES_OPAQUE_KIND, data);
    if let Some(item_id) = item.id() {
        builder = builder.item_id(item_id);
    }
    let relations = native_relations(item).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "OpenAI Responses item contained an invalid identity relation",
        )
        .with_source(source)
    })?;
    builder.relations(relations).build().map_err(|source| {
        Error::new(
            ErrorKind::ResponseLimit,
            "OpenAI Responses output item exceeded the opaque replay limit",
        )
        .with_source(source)
    })
}

fn native_relations(
    item: &OutputItem,
) -> Result<Vec<ProviderItemRelation>, siumai_core::OpaqueProviderItemError> {
    let mut relations = Vec::new();
    if let Some(call_id) = item.call_id() {
        relations.push(ProviderItemRelation::call(call_id)?);
    }
    match item {
        OutputItem::FunctionCall(call) => {
            if let Some(caller_id) = call
                .caller
                .as_ref()
                .and_then(|caller| caller.caller_id.as_deref())
            {
                relations.push(ProviderItemRelation::caller(caller_id)?);
            }
        }
        OutputItem::CustomToolCall(call) => {
            if let Some(caller_id) = call
                .caller
                .as_ref()
                .and_then(|caller| caller.caller_id.as_deref())
            {
                relations.push(ProviderItemRelation::caller(caller_id)?);
            }
        }
        OutputItem::ProviderTool(tool) => {
            if let Some(caller_id) = tool
                .caller()
                .and_then(|caller| caller.get("caller_id"))
                .and_then(Value::as_str)
            {
                relations.push(ProviderItemRelation::caller(caller_id)?);
            }
        }
        OutputItem::Unknown(item) => {
            if let Some(caller_id) = item
                .caller()
                .and_then(|caller| caller.get("caller_id"))
                .and_then(Value::as_str)
            {
                relations.push(ProviderItemRelation::caller(caller_id)?);
            }
        }
        _ => {}
    }
    Ok(relations)
}

pub(crate) fn decode_usage(wire: &ResponseUsageWire) -> Usage {
    let mut usage = Usage::default()
        .with_input_tokens(wire.input_tokens)
        .with_output_tokens(wire.output_tokens)
        .with_total_tokens(wire.total_tokens);

    if let Some(details) = &wire.input_tokens_details {
        usage = usage
            .with_cache_read_tokens(details.cached_tokens)
            .with_cache_write_tokens(details.cache_write_tokens);
        if let Some(value) = details.orchestration_input_tokens {
            usage = usage.with_provider_value("orchestration_input_tokens", value);
        }
        if let Some(value) = details.orchestration_input_cached_tokens {
            usage = usage.with_provider_value("orchestration_input_cached_tokens", value);
        }
    }
    if let Some(details) = &wire.output_tokens_details {
        usage = usage.with_reasoning_tokens(details.reasoning_tokens);
        if let Some(value) = details.orchestration_output_tokens {
            usage = usage.with_provider_value("orchestration_output_tokens", value);
        }
    }
    usage.orchestration_tokens = wire
        .extra
        .get("orchestration_tokens")
        .and_then(Value::as_u64)
        .into();
    let mut extra_bytes = 0usize;
    for (key, value) in &wire.extra {
        if key == "orchestration_tokens"
            || value.is_null()
            || key.is_empty()
            || key.len() > MAX_USAGE_EXTRA_KEY_BYTES
            || key.chars().any(char::is_control)
            || usage.provider.len() >= MAX_USAGE_EXTRA_ENTRIES
        {
            continue;
        }
        let Ok(encoded) = serde_json::to_vec(value) else {
            continue;
        };
        let next_bytes = extra_bytes.saturating_add(key.len() + encoded.len());
        if next_bytes > MAX_USAGE_EXTRA_BYTES {
            break;
        }
        extra_bytes = next_bytes;
        usage.provider.insert(key.clone(), value.clone());
    }
    reconcile_orchestration_tokens(&mut usage);
    crate::usage::record_token_breakdown(&mut usage);
    usage
}

pub(super) fn merge_usage(current: &mut Usage, incoming: &Usage, kind: UsageUpdateKind) {
    let merge = |current: &mut UsageValue, incoming: UsageValue| {
        *current = merge_observed_count(current.value(), incoming.value(), kind).into();
    };
    merge(&mut current.input_tokens, incoming.input_tokens);
    merge(&mut current.output_tokens, incoming.output_tokens);
    merge(&mut current.total_tokens, incoming.total_tokens);
    merge(&mut current.cache_read_tokens, incoming.cache_read_tokens);
    merge(&mut current.cache_write_tokens, incoming.cache_write_tokens);
    merge(&mut current.reasoning_tokens, incoming.reasoning_tokens);
    merge(
        &mut current.orchestration_tokens,
        incoming.orchestration_tokens,
    );
    for (key, value) in &incoming.provider {
        if !value.is_null()
            && (current.provider.contains_key(key)
                || current.provider.len() < MAX_USAGE_EXTRA_ENTRIES)
        {
            current.provider.insert(key.clone(), value.clone());
        }
    }
    reconcile_orchestration_tokens(current);
}

// A complete breakdown supersedes a standalone total, including on overflow.
fn reconcile_orchestration_tokens(current: &mut Usage) {
    if let (Some(input), Some(output)) = (
        current
            .provider
            .get("orchestration_input_tokens")
            .and_then(Value::as_u64),
        current
            .provider
            .get("orchestration_output_tokens")
            .and_then(Value::as_u64),
    ) {
        current.orchestration_tokens = input.checked_add(output).into();
    }
}

fn response_metadata(native: &ResponseWire) -> Value {
    let mut metadata = Map::new();
    metadata.insert(
        "status".to_string(),
        Value::String(public_response_status(&native.status).to_string()),
    );
    metadata.insert("created_at".to_string(), json!(native.created_at));
    metadata.insert(
        "has_incomplete_details".to_string(),
        Value::Bool(native.incomplete_details.is_some()),
    );
    metadata.insert("has_error".to_string(), Value::Bool(native.error.is_some()));
    metadata.insert(
        "has_reasoning".to_string(),
        Value::Bool(native.reasoning.is_some()),
    );
    metadata.insert(
        "extra_field_count".to_string(),
        Value::from(native.extra.len()),
    );
    if let Some(service_tier) = native
        .extra
        .get("service_tier")
        .and_then(Value::as_str)
        .filter(|value| {
            !value.trim().is_empty()
                && value.len() <= MAX_METADATA_LABEL_BYTES
                && !value.chars().any(char::is_control)
        })
    {
        metadata.insert(
            "service_tier".to_string(),
            Value::String(service_tier.to_string()),
        );
    }
    let mut phases = Vec::new();
    let mut logprobs = Vec::new();
    let mut logprob_bytes = 0usize;
    let mut logprobs_truncated = false;
    for item in &native.output {
        let OutputItem::Message(message) = item else {
            continue;
        };
        if let Some(phase) = message.phase.as_deref().filter(|value| {
            !value.trim().is_empty()
                && value.len() <= MAX_METADATA_LABEL_BYTES
                && !value.chars().any(char::is_control)
        }) {
            phases.push(Value::String(phase.to_string()));
        }
        for part in &message.content {
            let OutputContentPart::Text(text) = part else {
                continue;
            };
            let Some(value) = text.logprobs.as_ref().filter(|value| !value.is_null()) else {
                continue;
            };
            if logprobs_truncated {
                continue;
            }
            let Ok(encoded_len) = serde_json::to_vec(value).map(|bytes| bytes.len()) else {
                continue;
            };
            if logprob_bytes.saturating_add(encoded_len) > DEFAULT_OPAQUE_ITEM_LIMIT {
                logprobs_truncated = true;
                continue;
            }
            logprob_bytes = logprob_bytes.saturating_add(encoded_len);
            match value {
                Value::Array(items) => logprobs.extend(items.iter().cloned()),
                other => logprobs.push(other.clone()),
            }
        }
    }
    if let Some(last_phase) = phases.last().cloned() {
        metadata.insert("phase".to_string(), last_phase);
        metadata.insert("message_phases".to_string(), Value::Array(phases));
    }
    if !logprobs.is_empty() {
        metadata.insert("logprobs".to_string(), Value::Array(logprobs));
    }
    Value::Object(metadata)
}

fn public_response_status(status: &ResponseStatus) -> &'static str {
    match status {
        ResponseStatus::Queued => "queued",
        ResponseStatus::InProgress => "in_progress",
        ResponseStatus::Completed => "completed",
        ResponseStatus::Incomplete => "incomplete",
        ResponseStatus::Cancelled => "cancelled",
        ResponseStatus::Failed => "failed",
        ResponseStatus::Other(_) => "other",
    }
}

fn response_termination(
    native: &ResponseWire,
    content: &[ContentPart],
) -> Result<LanguageTermination, Error> {
    match &native.status {
        ResponseStatus::Completed => {
            if content
                .iter()
                .any(|part| matches!(part, ContentPart::ToolCall(_)))
            {
                Ok(LanguageTermination::Completed(
                    LanguageCompletionReason::ToolCalls,
                ))
            } else if content
                .iter()
                .any(|part| matches!(part, ContentPart::Refusal { .. }))
            {
                Ok(LanguageTermination::Completed(
                    LanguageCompletionReason::Refusal,
                ))
            } else {
                Ok(LanguageTermination::Completed(
                    LanguageCompletionReason::Stop,
                ))
            }
        }
        ResponseStatus::Incomplete => match native
            .incomplete_details
            .as_ref()
            .map(|details| details.reason.as_str())
        {
            Some("max_output_tokens" | "max_tokens") => Ok(LanguageTermination::Incomplete(
                LanguageIncompleteReason::MaxOutputTokens,
            )),
            Some("content_filter" | "safety") => Ok(LanguageTermination::Incomplete(
                LanguageIncompleteReason::ContentFilter,
            )),
            Some(reason) => Ok(LanguageTermination::Incomplete(
                LanguageIncompleteReason::Other(reason.to_string()),
            )),
            None => Ok(LanguageTermination::Incomplete(
                LanguageIncompleteReason::Other("incomplete".to_string()),
            )),
        },
        ResponseStatus::Cancelled | ResponseStatus::Failed => Err(protocol_error(
            "failed or cancelled Responses resources are portable call outcomes, not responses",
        )),
        ResponseStatus::Queued | ResponseStatus::InProgress | ResponseStatus::Other(_) => Err(
            protocol_error("non-terminal Responses resources cannot become language responses"),
        ),
    }
}

pub(super) fn append_partial_content(
    item: &OutputItem,
    content: &mut Vec<PartialLanguageOutputPart>,
) {
    match item {
        OutputItem::Message(message) => {
            for part in &message.content {
                match part {
                    OutputContentPart::Text(text) => {
                        content.push(PartialLanguageOutputPart::Text {
                            text: text.text.clone(),
                        });
                    }
                    OutputContentPart::Refusal(refusal) => {
                        content.push(PartialLanguageOutputPart::Refusal {
                            reason: Some(refusal.refusal.clone()),
                        });
                    }
                    OutputContentPart::Unknown(_) => {}
                }
            }
        }
        OutputItem::Reasoning(reasoning) => {
            content.extend(
                reasoning
                    .summary
                    .iter()
                    .chain(reasoning.content.iter())
                    .map(|part| PartialLanguageOutputPart::Reasoning {
                        text: part.text.clone(),
                    }),
            );
        }
        OutputItem::FunctionCall(_)
        | OutputItem::CustomToolCall(_)
        | OutputItem::Program(_)
        | OutputItem::ProgramOutput(_)
        | OutputItem::ProviderTool(_)
        | OutputItem::Video(_)
        | OutputItem::Unknown(_) => {}
    }
}

fn project_partial_output(
    response: &ResponseWire,
) -> Result<Option<PartialLanguageOutput>, siumai_core::PartialLanguageOutputError> {
    let mut content = Vec::new();
    for item in &response.output {
        append_partial_content(item, &mut content);
    }
    let usage = response
        .usage
        .as_ref()
        .map(decode_usage)
        .unwrap_or_default();
    partial_output(content, usage)
}

pub(super) fn partial_output(
    content: Vec<PartialLanguageOutputPart>,
    usage: Usage,
) -> Result<Option<PartialLanguageOutput>, siumai_core::PartialLanguageOutputError> {
    if content.is_empty() && usage == Usage::default() {
        Ok(None)
    } else {
        PartialLanguageOutput::new(content, usage).map(Some)
    }
}

fn partial_or_source(
    error: Error,
    response: &ResponseWire,
) -> (Error, Option<PartialLanguageOutput>) {
    match project_partial_output(response) {
        Ok(partial) => (error, partial),
        Err(source) => (error.with_source(source), None),
    }
}

fn failed_call_error(
    response: &ResponseWire,
    scope: &ProviderScope,
    requested_model: &ModelId,
    diagnostics: ResponseDiagnostics,
) -> Error {
    let error = failed_response_error(response, scope, requested_model, diagnostics);
    let (error, partial) = partial_or_source(error, response);
    error.with_optional_partial(partial)
}

fn cancelled_call_error(
    response: &ResponseWire,
    scope: &ProviderScope,
    requested_model: &ModelId,
) -> Error {
    let error = Error::cancelled("OpenAI cancelled the Responses generation")
        .with_context(error_context(scope, requested_model));
    let (error, partial) = partial_or_source(error, response);
    error.with_optional_partial(partial)
}

pub(crate) fn failed_response_error(
    response: &ResponseWire,
    scope: &ProviderScope,
    requested_model: &ModelId,
    diagnostics: ResponseDiagnostics,
) -> Error {
    if let Some(source) = &response.error {
        return classify_stream_error(
            &json!({ "error": source }),
            diagnostics,
            "OpenAI Responses generation failed",
        )
        .with_context(error_context(scope, requested_model));
    }
    Error::new(ErrorKind::Provider, "OpenAI Responses generation failed")
        .with_diagnostics(diagnostics)
        .with_context(error_context(scope, requested_model))
}

pub(crate) fn error_context(scope: &ProviderScope, requested_model: &ModelId) -> ErrorContext {
    ErrorContext {
        operation: None,
        provider: Some(scope.provider_id().clone()),
        route: None,
        model: Some(requested_model.clone()),
    }
}

pub(crate) fn protocol_error(message: &'static str) -> Error {
    Error::new(ErrorKind::Protocol, message)
}
