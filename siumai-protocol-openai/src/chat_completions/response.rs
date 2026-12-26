use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};
use siumai_core::{
    Citation, ContentPart, DEFAULT_OPAQUE_ITEM_LIMIT, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error,
    ErrorKind, LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse,
    LanguageTermination, ModelId, OpaqueProviderItem, ProviderProvenance, ProviderScope, ToolCall,
    Usage, UsageValue,
};

use super::ChatCompletionsDialect;
use super::dialect::{ContentThinkingMode, ReasoningTokenAccounting};
use super::reasoning::{preserve_reasoning_details, preserve_tool_call_extra_content};
use super::wire::{
    AssistantMessageWire, ChatResponseWire, ToolCallWire, UsageWire, WireMessageContent,
};
use crate::bounds::is_http_url;
use crate::openai_error::SanitizedJsonError;

const MAX_PROVIDER_METADATA_ENTRIES: usize = 32;
const MAX_PROVIDER_METADATA_KEY_BYTES: usize = 128;
const MAX_PROVIDER_METADATA_BYTES: usize = 32 * 1024;
const MAX_LARGE_METADATA_FIELD_BYTES: usize = DEFAULT_OPAQUE_ITEM_LIMIT;

pub fn decode_response(
    scope: &ProviderScope,
    requested_model: &ModelId,
    body: &[u8],
    dialect: &ChatCompletionsDialect,
) -> Result<LanguageResponse, Error> {
    dialect
        .validate_reasoning_configuration()
        .map_err(|source| {
            Error::new(
                ErrorKind::Configuration,
                "Chat Completions reasoning dialect configuration is invalid",
            )
            .with_source(source)
        })?;
    let wire = serde_json::from_slice::<ChatResponseWire>(body).map_err(json_decode_error)?;
    if wire.choices.len() != 1 || wire.choices[0].index != 0 {
        return Err(protocol_error(
            "Chat Completions response must contain exactly choice index zero",
        ));
    }
    let choice = wire.choices.into_iter().next().expect("length was checked");
    reject_legacy_function_call(&choice.message.extra)?;
    let model = parse_model(wire.model.as_deref(), requested_model)?;
    let termination = choice
        .finish_reason
        .as_deref()
        .map(decode_finish_reason)
        .transpose()?
        .ok_or_else(|| protocol_error("Chat Completions response omitted its finish reason"))?;
    let audio_output_observed = has_audio_output(&choice.message.extra);
    let mut response_extra = wire.extra;
    if let Some(logprobs) = choice.logprobs.filter(|value| !value.is_null()) {
        response_extra.insert("logprobs".to_string(), logprobs);
    }
    if let Some(audio) = choice
        .message
        .extra
        .get("audio")
        .filter(|value| !value.is_null())
    {
        response_extra.insert("audio".to_string(), audio.clone());
    }
    let content = decode_message(scope, &model, choice.message, dialect, &termination)?;

    let termination = with_refusal_termination(termination, &content);
    let mut usage = match wire.usage {
        Some(usage) => decode_usage(usage, dialect)?,
        None => Usage::default(),
    };
    preserve_audio_usage_scope(&mut usage, audio_output_observed);
    build_response(
        wire.id,
        model,
        content,
        termination,
        usage,
        selected_response_metadata(&response_extra)?,
    )
}

pub(crate) fn build_response(
    id: Option<String>,
    model: ModelId,
    content: Vec<ContentPart>,
    termination: LanguageTermination,
    usage: Usage,
    provider: BTreeMap<String, Value>,
) -> Result<LanguageResponse, Error> {
    if matches!(
        termination,
        LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    ) && !content
        .iter()
        .any(|part| matches!(part, ContentPart::ToolCall(_)))
    {
        return Err(protocol_error(
            "Chat Completions tool termination omitted its function call",
        ));
    }
    let mut response = LanguageResponse::new(termination, content, usage)
        .map_err(|source| {
            Error::new(
                ErrorKind::Protocol,
                "Chat Completions response produced an invalid termination",
            )
            .with_source(source)
        })?
        .with_model(model)
        .with_provider_metadata(provider);
    if let Some(id) = id {
        response = response.with_id(id);
    }
    Ok(response)
}

pub(super) fn reject_legacy_function_call(extra: &BTreeMap<String, Value>) -> Result<(), Error> {
    if extra
        .get("function_call")
        .is_some_and(|value| !value.is_null())
    {
        return Err(legacy_function_call_error());
    }
    Ok(())
}

pub(super) fn reasoning_text<'a>(
    extra: &'a BTreeMap<String, Value>,
    dialect: &ChatCompletionsDialect,
) -> Result<Option<&'a str>, Error> {
    for field in dialect.reasoning_output_fields() {
        match extra.get(field.as_str()) {
            Some(Value::String(text)) if !text.is_empty() => return Ok(Some(text)),
            None | Some(Value::Null | Value::String(_)) => continue,
            _ if dialect.strict_reasoning_output() => {
                return Err(protocol_error(
                    "Chat Completions reasoning field was not a string",
                ));
            }
            _ => continue,
        }
    }
    Ok(None)
}

fn decode_message(
    scope: &ProviderScope,
    model: &ModelId,
    message: AssistantMessageWire,
    dialect: &ChatCompletionsDialect,
    termination: &LanguageTermination,
) -> Result<Vec<ContentPart>, Error> {
    let mut content = Vec::new();
    if let Some(text) = reasoning_text(&message.extra, dialect)? {
        content.push(ContentPart::Reasoning {
            text: text.to_owned(),
        });
    }
    if let Some(value) = message.content {
        decode_content(scope, model, value, dialect, &mut content)?;
    }
    if let Some(annotations) = message.extra.get("annotations") {
        let mut citations = Vec::new();
        decode_citations(annotations, &mut citations)?;
        sanitize_citation_bounds(&mut citations, || text_length(&content));
        content.extend(citations.into_iter().map(ContentPart::Citation));
    }
    if let Some(field) = dialect.reasoning_details_field()
        && let Some(value) = message.extra.get(field)
        && !value.is_null()
    {
        content.push(ContentPart::ProviderOpaque(preserve_reasoning_details(
            scope, model, value,
        )?));
    }
    if let Some(reason) = message.refusal {
        content.push(ContentPart::Refusal {
            reason: Some(reason),
        });
    }
    let mut used_call_ids = BTreeSet::new();
    for call in &message.tool_calls {
        if !call.id.trim().is_empty() && !used_call_ids.insert(call.id.clone()) {
            return Err(protocol_error(
                "Chat Completions response contained duplicate tool call IDs",
            ));
        }
    }
    for (index, call) in message.tool_calls.into_iter().enumerate() {
        let extra_content = call.extra_content.clone();
        if let Some(decoded_call) = decode_tool_call(call, index, &mut used_call_ids, termination)?
        {
            let call_id = decoded_call.id().to_owned();
            content.push(ContentPart::ToolCall(decoded_call));
            if let Some(extra) = extra_content.filter(|value| !value.is_null()) {
                content.push(ContentPart::ProviderOpaque(
                    preserve_tool_call_extra_content(scope, model, &call_id, extra)?,
                ));
            }
        }
    }
    Ok(content)
}

fn decode_content(
    scope: &ProviderScope,
    model: &ModelId,
    value: WireMessageContent,
    dialect: &ChatCompletionsDialect,
    output: &mut Vec<ContentPart>,
) -> Result<(), Error> {
    match value {
        WireMessageContent::Text(text) => {
            output.push(ContentPart::Text { text });
            Ok(())
        }
        WireMessageContent::Parts(parts) => {
            for part in parts {
                let object = part.as_object().ok_or_else(|| {
                    protocol_error("Chat Completions content part was not an object")
                })?;
                match object.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let text = required_string(object, "text")?;
                        output.push(ContentPart::Text {
                            text: text.to_string(),
                        });
                    }
                    Some("thinking")
                        if dialect.content_thinking_mode() != ContentThinkingMode::Disabled =>
                    {
                        if let Some(text) = extract_thinking_text(object)
                            && !text.is_empty()
                        {
                            output.push(ContentPart::Reasoning { text });
                        }
                    }
                    Some("refusal") => {
                        let reason = required_string(object, "refusal")?;
                        output.push(ContentPart::Refusal {
                            reason: Some(reason.to_string()),
                        });
                    }
                    Some(kind) => output.push(ContentPart::ProviderOpaque(opaque_content(
                        scope,
                        model,
                        kind,
                        part.clone(),
                    )?)),
                    None => {
                        return Err(protocol_error(
                            "Chat Completions content part omitted its type",
                        ));
                    }
                }
            }
            Ok(())
        }
    }
}

pub(super) fn extract_thinking_text(object: &Map<String, Value>) -> Option<String> {
    match object.get("thinking") {
        Some(Value::Array(items)) => {
            let mut combined = String::new();
            for item in items {
                let Some(entry) = item.as_object() else {
                    continue;
                };
                if entry
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| kind != "text")
                {
                    continue;
                }
                if let Some(text) = entry.get("text").and_then(Value::as_str) {
                    combined.push_str(text);
                }
            }
            Some(combined)
        }
        Some(Value::String(text)) => Some(text.clone()),
        _ => object
            .get("text")
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

fn text_length(content: &[ContentPart]) -> usize {
    content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.chars().count()),
            _ => None,
        })
        .sum()
}

pub(crate) fn decode_citations(value: &Value, output: &mut Vec<Citation>) -> Result<(), Error> {
    const MAX_CITATIONS: usize = 128;
    const MAX_URL_BYTES: usize = 8 * 1024;
    const MAX_TITLE_BYTES: usize = 4 * 1024;

    if value.is_null() {
        return Ok(());
    }
    let annotations = value
        .as_array()
        .ok_or_else(|| protocol_error("Chat Completions annotations must be an array"))?;
    for annotation in annotations {
        if annotation.get("type").and_then(Value::as_str) != Some("url_citation") {
            continue;
        }
        if output.len() == MAX_CITATIONS {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Chat Completions exceeded the URL citation count limit",
            ));
        }
        let citation = annotation
            .get("url_citation")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                protocol_error("Chat Completions url_citation annotation was invalid")
            })?;
        let url = citation
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| protocol_error("Chat Completions url_citation omitted its URL"))?;
        if url.len() > MAX_URL_BYTES || !is_http_url(url) {
            return Err(protocol_error(
                "Chat Completions url_citation URL was invalid",
            ));
        }
        let start = parse_optional_citation_index(citation.get("start_index"))?;
        let end = parse_optional_citation_index(citation.get("end_index"))?;
        let (start, end) = match (start, end) {
            (Some(start), Some(end)) if start <= end => (Some(start), Some(end)),
            _ => (None, None),
        };
        let title = citation.get("title").and_then(Value::as_str);
        if title.is_some_and(|title| {
            title.len() > MAX_TITLE_BYTES || title.chars().any(char::is_control)
        }) {
            return Err(protocol_error(
                "Chat Completions url_citation title was invalid",
            ));
        }
        output.push(Citation {
            source_id: format!("chat-citation-{}", output.len()),
            title: title.map(str::to_owned),
            url: Some(url.to_owned()),
            start,
            end,
            provider: BTreeMap::new(),
        });
    }
    Ok(())
}

fn parse_optional_citation_index(value: Option<&Value>) -> Result<Option<u64>, Error> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| protocol_error("Chat Completions url_citation bounds were invalid")),
    }
}

pub(crate) fn sanitize_citation_bounds(
    citations: &mut [Citation],
    text_length: impl FnOnce() -> usize,
) {
    if citations.is_empty() {
        return;
    }
    let text_length = text_length() as u64;
    for citation in citations {
        let valid = matches!(
            (citation.start, citation.end),
            (Some(start), Some(end)) if start <= end && end <= text_length
        );
        if !valid {
            citation.start = None;
            citation.end = None;
        }
    }
}

fn opaque_content(
    scope: &ProviderScope,
    model: &ModelId,
    kind: &str,
    value: Value,
) -> Result<OpaqueProviderItem, Error> {
    let provenance = ProviderProvenance::from_scope(scope, model.clone()).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "Chat Completions replay requires an explicit provider replay domain",
        )
        .with_source(source)
    })?;
    OpaqueProviderItem::new(provenance, format!("chat.content.{kind}"), value).map_err(|source| {
        Error::new(
            ErrorKind::ResponseLimit,
            "provider-native Chat Completions content exceeded its preservation limit",
        )
        .with_source(source)
    })
}

pub(super) fn synthesize_fallback_tool_call_id(
    preferred_index: usize,
    used_ids: &mut BTreeSet<String>,
) -> String {
    let mut candidate_index = preferred_index;
    loop {
        let candidate = format!("call_{candidate_index}");
        if used_ids.insert(candidate.clone()) {
            return candidate;
        }
        candidate_index = candidate_index.saturating_add(1);
    }
}

fn decode_tool_call(
    call: ToolCallWire,
    index: usize,
    used_ids: &mut BTreeSet<String>,
    termination: &LanguageTermination,
) -> Result<Option<ToolCall>, Error> {
    if call.kind != "function" || call.function.name.is_empty() {
        return Err(protocol_error(
            "Chat Completions tool call identity or type was invalid",
        ));
    }
    let call_id = if call.id.trim().is_empty() {
        synthesize_fallback_tool_call_id(index, used_ids)
    } else {
        call.id
    };
    if call.function.arguments.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Chat Completions tool arguments exceeded the byte limit",
        ));
    }
    let Some(arguments) = parse_tool_arguments(
        &call.function.arguments,
        termination,
        "Chat Completions tool arguments were not complete JSON",
    )?
    else {
        return Ok(None);
    };
    ToolCall::local(call_id, call.function.name, arguments)
        .map(Some)
        .map_err(|source| {
            Error::new(
                ErrorKind::Protocol,
                "Chat Completions tool call violated the canonical tool contract",
            )
            .with_source(source)
        })
}

pub(super) fn parse_tool_arguments(
    arguments: &str,
    termination: &LanguageTermination,
    error_message: &'static str,
) -> Result<Option<Value>, Error> {
    if arguments.trim().is_empty() {
        return Ok(Some(Value::Object(Map::new())));
    }
    match serde_json::from_str(arguments) {
        Ok(arguments) => Ok(Some(arguments)),
        Err(_) if output_token_limit_reached(termination) => Ok(None),
        Err(source) => {
            Err(protocol_error(error_message).with_source(SanitizedJsonError::from(source)))
        }
    }
}

pub(super) fn output_token_limit_reached(termination: &LanguageTermination) -> bool {
    matches!(
        termination,
        LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
    )
}

fn legacy_function_call_error() -> Error {
    Error::new(
        ErrorKind::Unsupported,
        "legacy Chat Completions function_call is not supported; use tool_calls",
    )
}

pub(crate) fn decode_finish_reason(value: &str) -> Result<LanguageTermination, Error> {
    Ok(match value {
        "function_call" => return Err(legacy_function_call_error()),
        "stop" => LanguageTermination::Completed(LanguageCompletionReason::Stop),
        "length" | "max_tokens" => {
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
        }
        "tool_calls" => LanguageTermination::Completed(LanguageCompletionReason::ToolCalls),
        "content_filter" => {
            LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter)
        }
        "refusal" => LanguageTermination::Completed(LanguageCompletionReason::Refusal),
        other => LanguageTermination::Completed(LanguageCompletionReason::Other(other.to_string())),
    })
}

pub(crate) fn with_refusal_termination(
    termination: LanguageTermination,
    content: &[ContentPart],
) -> LanguageTermination {
    if matches!(
        termination,
        LanguageTermination::Completed(LanguageCompletionReason::Stop)
    ) && content
        .iter()
        .any(|part| matches!(part, ContentPart::Refusal { .. }))
    {
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    } else {
        termination
    }
}

pub(crate) fn decode_usage(
    wire: UsageWire,
    dialect: &ChatCompletionsDialect,
) -> Result<Usage, Error> {
    let prompt_details = wire.prompt_tokens_details.as_ref();
    let completion_details = wire.completion_tokens_details.as_ref();
    let mut provider = wire.extra.clone();
    for (key, value) in [
        (
            "accepted_prediction_tokens",
            completion_details.and_then(|details| details.accepted_prediction_tokens),
        ),
        (
            "rejected_prediction_tokens",
            completion_details.and_then(|details| details.rejected_prediction_tokens),
        ),
    ] {
        if let Some(value) = value {
            provider.insert(key.to_string(), Value::from(value));
        }
    }
    preserve_detail_extras(
        &mut provider,
        "prompt_tokens_details",
        prompt_details.map(|details| &details.extra),
    );
    preserve_detail_extras(
        &mut provider,
        "completion_tokens_details",
        completion_details.map(|details| &details.extra),
    );
    validate_bounded_metadata(&provider)?;
    let mut usage = Usage::default();
    let reasoning_tokens = completion_details.and_then(|details| details.reasoning_tokens);
    let (output_tokens, total_tokens) = match dialect.reasoning_token_accounting() {
        ReasoningTokenAccounting::ExcludedFromCompletion => {
            let adjusted_output = match (wire.completion_tokens, reasoning_tokens) {
                (Some(completion), Some(reasoning)) => completion.checked_add(reasoning),
                (completion, _) => completion,
            };
            let adjusted_total = match (wire.total_tokens, reasoning_tokens) {
                (Some(total), Some(reasoning))
                    if wire
                        .prompt_tokens
                        .zip(wire.completion_tokens)
                        .and_then(|(prompt, completion)| prompt.checked_add(completion))
                        == Some(total) =>
                {
                    total.checked_add(reasoning)
                }
                (total, _) => total,
            };
            (adjusted_output, adjusted_total)
        }
        ReasoningTokenAccounting::IncludedInCompletion => {
            (wire.completion_tokens, wire.total_tokens)
        }
    };
    usage.input_tokens = usage_value(wire.prompt_tokens);
    usage.output_tokens = usage_value(output_tokens);
    usage.total_tokens = usage_value(total_tokens);
    usage.reasoning_tokens = usage_value(reasoning_tokens);
    let standard_cache_read = prompt_details.and_then(|details| details.cached_tokens);
    let dialect_cache_read = dialect
        .cache_read_tokens_field()
        .and_then(|field| wire.extra.get(field))
        .and_then(Value::as_u64);
    usage.cache_read_tokens = usage_value(standard_cache_read.or(dialect_cache_read));
    let standard_cache_write = prompt_details.and_then(|details| {
        details
            .cache_write_tokens
            .or(details.cache_creation_input_tokens)
    });
    let dialect_cache_write = dialect
        .cache_write_tokens_field()
        .and_then(|field| wire.extra.get(field))
        .and_then(Value::as_u64);
    usage.cache_write_tokens = usage_value(standard_cache_write.or(dialect_cache_write));
    usage.audio_input_tokens = usage_value(prompt_details.and_then(|details| details.audio_tokens));
    usage.audio_output_tokens =
        usage_value(completion_details.and_then(|details| details.audio_tokens));
    usage.provider = provider;
    crate::usage::record_token_breakdown(&mut usage);
    Ok(usage)
}

pub(crate) fn merge_usage(current: &mut Usage, update: Usage) {
    macro_rules! update_known {
        ($field:ident) => {
            if update.$field.value().is_some() {
                current.$field = update.$field;
            }
        };
    }
    update_known!(input_tokens);
    update_known!(output_tokens);
    update_known!(total_tokens);
    update_known!(reasoning_tokens);
    update_known!(cache_read_tokens);
    update_known!(cache_write_tokens);
    update_known!(audio_input_tokens);
    update_known!(audio_output_tokens);
    update_known!(orchestration_tokens);
    current.provider.extend(update.provider);
    crate::usage::record_token_breakdown(current);
}

pub(super) fn has_audio_output(extra: &BTreeMap<String, Value>) -> bool {
    extra.get("audio").is_some_and(|audio| !audio.is_null())
}

pub(super) fn preserve_audio_usage_scope(usage: &mut Usage, audio_output_observed: bool) {
    if audio_output_observed && usage.audio_output_tokens.is_unknown() {
        usage.text_output_tokens = UsageValue::Unknown;
    }
}

fn usage_value(value: Option<u64>) -> UsageValue {
    value.map_or(UsageValue::Unknown, UsageValue::Known)
}

pub(crate) fn parse_model(
    response_model: Option<&str>,
    requested_model: &ModelId,
) -> Result<ModelId, Error> {
    match response_model
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(value) => ModelId::new(value).map_err(|source| {
            Error::new(
                ErrorKind::Protocol,
                "Chat Completions response contained an invalid model ID",
            )
            .with_source(source)
        }),
        None => Ok(requested_model.clone()),
    }
}

pub(crate) fn merge_response_metadata(
    current: &mut BTreeMap<String, Value>,
    incoming: BTreeMap<String, Value>,
) -> Result<(), Error> {
    for (key, value) in incoming {
        if value.is_null() {
            continue;
        }
        if matches!(key.as_str(), "service_tier" | "system_fingerprint")
            && value.as_str().is_some_and(|text| text.trim().is_empty())
            && current.get(&key).is_some_and(|existing| {
                !existing.is_null() && existing.as_str().is_none_or(|text| !text.trim().is_empty())
            })
        {
            continue;
        }
        current.insert(key, value);
    }
    validate_bounded_metadata(current)
}

pub(crate) fn selected_response_metadata(
    extra: &BTreeMap<String, Value>,
) -> Result<BTreeMap<String, Value>, Error> {
    validate_bounded_metadata(extra)?;
    if extra.is_empty() {
        Ok(BTreeMap::new())
    } else {
        Ok(BTreeMap::from([(
            "openai".to_string(),
            Value::Object(extra.clone().into_iter().collect()),
        )]))
    }
}

fn preserve_detail_extras(
    provider: &mut BTreeMap<String, Value>,
    key: &'static str,
    extra: Option<&BTreeMap<String, Value>>,
) {
    if let Some(extra) = extra.filter(|extra| !extra.is_empty()) {
        provider.insert(
            key.to_string(),
            Value::Object(extra.clone().into_iter().collect()),
        );
    }
}

fn validate_bounded_metadata(metadata: &BTreeMap<String, Value>) -> Result<(), Error> {
    if metadata.len() > MAX_PROVIDER_METADATA_ENTRIES
        || metadata.keys().any(|key| {
            key.is_empty()
                || key.len() > MAX_PROVIDER_METADATA_KEY_BYTES
                || key.chars().any(char::is_control)
        })
    {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Chat Completions provider metadata exceeded its field limit",
        ));
    }
    let mut generic_bytes = 0usize;
    let mut large_bytes = 0usize;
    for (key, value) in metadata {
        let entry_bytes = key.len()
            + serde_json::to_vec(value)
                .map_err(|source| {
                    Error::new(ErrorKind::Protocol, "provider metadata was not valid JSON")
                        .with_source(source)
                })?
                .len();
        if matches!(key.as_str(), "audio" | "logprobs") {
            large_bytes = large_bytes.saturating_add(entry_bytes);
            if large_bytes > MAX_LARGE_METADATA_FIELD_BYTES {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Chat Completions provider metadata exceeded its byte limit",
                ));
            }
        } else {
            generic_bytes = generic_bytes.saturating_add(entry_bytes);
            if generic_bytes > MAX_PROVIDER_METADATA_BYTES {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Chat Completions provider metadata exceeded its byte limit",
                ));
            }
        }
    }
    Ok(())
}

fn required_string<'a>(object: &'a Map<String, Value>, name: &str) -> Result<&'a str, Error> {
    object
        .get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| protocol_error("Chat Completions content part omitted required text"))
}

fn json_decode_error(source: serde_json::Error) -> Error {
    Error::new(
        ErrorKind::Protocol,
        "provider returned malformed Chat Completions JSON",
    )
    .with_source(SanitizedJsonError::from(source))
}

pub(crate) fn protocol_error(message: &'static str) -> Error {
    Error::new(ErrorKind::Protocol, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{
        ApiModeId, LanguageRequest, Message, MessageRole, OpaqueProviderItem, PlatformId,
        ProtocolId, ProviderId, ProviderProvenance, ProviderScope, ReplayDomain, ReplayDomainId,
    };

    fn scope() -> ProviderScope {
        ProviderScope::new(ProviderId::new("deepseek").unwrap())
            .with_platform(PlatformId::new("public-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("chat-response-test").unwrap(),
            ))
    }

    fn minimax_scope() -> ProviderScope {
        ProviderScope::new(ProviderId::new("minimax").unwrap())
            .with_platform(PlatformId::new("minimax-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("minimax-test").unwrap(),
            ))
    }

    fn minimax_dialect() -> ChatCompletionsDialect {
        let reasoning = super::super::WireFieldName::new("reasoning_content").unwrap();
        ChatCompletionsDialect::generic()
            .with_reasoning_input_field(reasoning.clone())
            .with_reasoning_output_field(reasoning)
            .with_replayable_reasoning_details_field(
                super::super::WireFieldName::new("reasoning_details").unwrap(),
            )
            .unwrap()
    }

    fn reasoning_details() -> Value {
        serde_json::json!([{
            "type": "reasoning.text",
            "id": "reasoning-text-1",
            "format": "MiniMax-response-v1",
            "index": 0,
            "text": "inspect the weather tool"
        }])
    }

    #[test]
    fn openai_usage_subtracts_known_cache_and_reasoning_from_inclusive_totals() {
        for (cached, reasoning, no_cache, text) in [
            (
                Some(30),
                Some(20),
                UsageValue::Known(70),
                UsageValue::Known(30),
            ),
            (
                Some(0),
                Some(0),
                UsageValue::Known(100),
                UsageValue::Known(50),
            ),
            (None, None, UsageValue::Unknown, UsageValue::Unknown),
            (
                Some(101),
                Some(51),
                UsageValue::Unknown,
                UsageValue::Unknown,
            ),
        ] {
            let body = serde_json::to_vec(&serde_json::json!({
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "result"},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": cached},
                    "completion_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": reasoning}
                }
            }))
            .unwrap();
            let response = decode_response(
                &scope(),
                &ModelId::new("test-model").unwrap(),
                &body,
                &ChatCompletionsDialect::generic(),
            )
            .unwrap();
            assert_eq!(response.usage().no_cache_input_tokens(), no_cache);
            assert_eq!(response.usage().text_output_tokens(), text);
        }
    }

    #[test]
    fn finish_reasons_map_to_one_completed_or_incomplete_termination() {
        for (finish_reason, expected) in [
            (
                "stop",
                LanguageTermination::Completed(LanguageCompletionReason::Stop),
            ),
            (
                "tool_calls",
                LanguageTermination::Completed(LanguageCompletionReason::ToolCalls),
            ),
            (
                "refusal",
                LanguageTermination::Completed(LanguageCompletionReason::Refusal),
            ),
            (
                "future_reason",
                LanguageTermination::Completed(LanguageCompletionReason::Other(
                    "future_reason".to_string(),
                )),
            ),
            (
                "length",
                LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens),
            ),
            (
                "content_filter",
                LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter),
            ),
        ] {
            let mut message = serde_json::json!({"role":"assistant", "content":"result"});
            if finish_reason == "tool_calls" {
                message["tool_calls"] = serde_json::json!([{"id":"call","type":"function","function":{"name":"lookup","arguments":"{}"}}]);
            }
            let body = serde_json::to_vec(&serde_json::json!({
                "id": "chat-termination",
                "model": "future:model",
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason
                }]
            }))
            .unwrap();
            let response = decode_response(
                &scope(),
                &ModelId::new("fallback").unwrap(),
                &body,
                &ChatCompletionsDialect::generic(),
            )
            .unwrap();

            assert_eq!(response.termination(), &expected);
        }
    }

    #[test]
    fn decodes_text_reasoning_tools_usage_and_unknown_parts_losslessly() {
        let body = serde_json::to_vec(&serde_json::json!({
            "id": "chat-1",
            "model": "future:model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {"type": "vendor_state", "token": "opaque"}
                    ],
                    "reasoning_content": "thought",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"q\":1}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 3,
                "total_tokens": 3,
                "completion_tokens_details": {"reasoning_tokens": 2}
            }
        }))
        .unwrap();
        let dialect = ChatCompletionsDialect::generic().with_reasoning_output_field(
            super::super::WireFieldName::new("reasoning_content").unwrap(),
        );
        let response = decode_response(
            &scope(),
            &ModelId::new("fallback").unwrap(),
            &body,
            &dialect,
        )
        .unwrap();

        assert_eq!(response.model().unwrap().as_str(), "future:model");
        assert_eq!(response.usage().input_tokens, UsageValue::Known(0));
        assert_eq!(response.usage().reasoning_tokens, UsageValue::Known(2));
        assert!(
            response
                .content()
                .iter()
                .any(|part| matches!(part, ContentPart::ProviderOpaque(_)))
        );
        assert!(
            response
                .content()
                .iter()
                .any(|part| matches!(part, ContentPart::ToolCall(call) if call.name() == "lookup"))
        );
    }

    #[test]
    fn rejects_multiple_choices_and_partial_tool_json() {
        let multiple = br#"{"choices": [{"index":0,"message":{},"finish_reason":"stop"},{"index":1,"message":{},"finish_reason":"stop"}]}"#;
        assert!(
            decode_response(
                &scope(),
                &ModelId::new("model").unwrap(),
                multiple,
                &ChatCompletionsDialect::generic(),
            )
            .is_err()
        );

        let partial = br#"{"choices":[{"index":0,"message":{"tool_calls":[{"id":"x","type":"function","function":{"name":"f","arguments":"{"}}]},"finish_reason":"tool_calls"}]}"#;
        assert!(
            decode_response(
                &scope(),
                &ModelId::new("model").unwrap(),
                partial,
                &ChatCompletionsDialect::generic(),
            )
            .is_err()
        );

        let oversized = serde_json::to_vec(&serde_json::json!({
            "choices": [{
                "index": 0,
                "message": {
                    "tool_calls": [{
                        "id": "call-oversized",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": format!(
                                "{}{{}}",
                                " ".repeat(DEFAULT_TOOL_INPUT_BYTE_LIMIT)
                            )
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }))
        .unwrap();
        let error = decode_response(
            &scope(),
            &ModelId::new("model").unwrap(),
            &oversized,
            &ChatCompletionsDialect::generic(),
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    }

    #[test]
    fn preserves_current_nested_usage_and_bounded_response_metadata() {
        let body = serde_json::to_vec(&serde_json::json!({
            "id": "chat-usage-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-5.6-sol",
            "service_tier": "priority",
            "system_fingerprint": "fp_current",
            "future_scalar": true,
            "choices": [{
                "index": 0,
                "message": {"content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 8,
                "total_tokens": 18,
                "prompt_tokens_details": {
                    "cached_tokens": 4,
                    "cache_write_tokens": 3,
                    "audio_tokens": 2
                },
                "completion_tokens_details": {
                    "reasoning_tokens": 5,
                    "audio_tokens": 1,
                    "accepted_prediction_tokens": 6,
                    "rejected_prediction_tokens": 7
                }
            }
        }))
        .unwrap();

        let response = decode_response(
            &scope(),
            &ModelId::new("gpt-5.6-sol").unwrap(),
            &body,
            &ChatCompletionsDialect::generic(),
        )
        .unwrap();

        assert_eq!(response.usage().cache_read_tokens, UsageValue::Known(4));
        assert_eq!(response.usage().cache_write_tokens, UsageValue::Known(3));
        assert_eq!(response.usage().audio_input_tokens, UsageValue::Known(2));
        assert_eq!(response.usage().audio_output_tokens, UsageValue::Known(1));
        assert_eq!(
            response.usage().provider["accepted_prediction_tokens"],
            serde_json::json!(6)
        );
        assert_eq!(
            response.usage().provider["rejected_prediction_tokens"],
            serde_json::json!(7)
        );
        assert_eq!(
            response.provider_metadata()["openai"]["service_tier"],
            "priority"
        );
        assert_eq!(
            response.provider_metadata()["openai"]["system_fingerprint"],
            "fp_current"
        );
        assert_eq!(
            response.provider_metadata()["openai"]["future_scalar"],
            true
        );
    }

    #[test]
    fn preserves_and_replays_structured_reasoning_only_for_exact_provenance() {
        let scope = minimax_scope();
        let model = ModelId::new("MiniMax-M3").unwrap();
        let details = reasoning_details();
        let body = serde_json::to_vec(&serde_json::json!({
            "id": "chat-minimax-1",
            "model": model.as_str(),
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "calling the tool",
                    "reasoning_content": "inspect the weather tool",
                    "reasoning_details": details,
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": "{\"city\":\"SF\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }))
        .unwrap();
        let dialect = minimax_dialect();
        let response = decode_response(&scope, &model, &body, &dialect).unwrap();
        let native = response
            .content()
            .iter()
            .find_map(|part| match part {
                ContentPart::ProviderOpaque(item) => Some(item.clone()),
                _ => None,
            })
            .expect("reasoning details");
        assert_eq!(native.kind(), super::super::REASONING_DETAILS_OPAQUE_KIND);
        assert_eq!(native.provenance().provider().as_str(), "minimax");
        assert_eq!(
            native.provenance().platform().map(PlatformId::as_str),
            Some("minimax-api")
        );
        assert_eq!(native.provenance().protocol().as_str(), "openai");
        assert_eq!(native.provenance().model().as_str(), "MiniMax-M3");
        assert_eq!(native.data(), &reasoning_details());

        let history = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            response.content().iter().cloned(),
        )]);
        let encoded = super::super::encode_request(
            &scope,
            &model,
            &history,
            false,
            &dialect,
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(
            encoded["messages"][0]["reasoning_content"],
            "inspect the weather tool"
        );
        assert_eq!(
            encoded["messages"][0]["reasoning_details"],
            reasoning_details()
        );

        let foreign_scope = ProviderScope::new(ProviderId::new("foreign").unwrap())
            .with_platform(PlatformId::new("minimax-api").unwrap())
            .with_protocol(ProtocolId::new("openai").unwrap())
            .with_api_mode(ApiModeId::new("chat-completions").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("minimax-test").unwrap(),
            ));
        let foreign = OpaqueProviderItem::new(
            ProviderProvenance::from_scope(&foreign_scope, model.clone()).unwrap(),
            super::super::REASONING_DETAILS_OPAQUE_KIND,
            reasoning_details(),
        )
        .unwrap();
        let foreign_history = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            [ContentPart::ProviderOpaque(foreign)],
        )]);
        let foreign_error = super::super::encode_request(
            &scope,
            &model,
            &foreign_history,
            false,
            &dialect,
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert_eq!(foreign_error.kind(), ErrorKind::Unsupported);
    }

    #[test]
    fn root_cache_usage_requires_explicit_dialect_mappings() {
        let body = br#"{
            "choices":[{"index":0,"message":{"content":"ok"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"cached_tokens":7,"created_cache_tokens":3}
        }"#;
        let model = ModelId::new("model").unwrap();

        let generic =
            decode_response(&scope(), &model, body, &ChatCompletionsDialect::generic()).unwrap();
        assert_eq!(generic.usage().cache_read_tokens, UsageValue::Unknown);
        assert_eq!(generic.usage().cache_write_tokens, UsageValue::Unknown);

        let mapped = decode_response(
            &scope(),
            &model,
            body,
            &ChatCompletionsDialect::generic()
                .with_cache_read_tokens_field(
                    super::super::WireFieldName::new("cached_tokens").unwrap(),
                )
                .with_cache_write_tokens_field(
                    super::super::WireFieldName::new("created_cache_tokens").unwrap(),
                ),
        )
        .unwrap();
        assert_eq!(mapped.usage().cache_read_tokens, UsageValue::Known(7));
        assert_eq!(mapped.usage().cache_write_tokens, UsageValue::Known(3));
    }

    #[test]
    fn handles_extra_content_empty_id_and_empty_arguments_with_scoped_replay() {
        let model = ModelId::new("gemini-2.5-pro").unwrap();
        let body = serde_json::to_vec(&serde_json::json!({
            "id": "chat-extra-1",
            "model": model.as_str(),
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "refusal": false,
                    "tool_calls": [{
                        "id": "",
                        "type": "function",
                        "function": {"name": "ping", "arguments": ""},
                        "extra_content": {"google": {"thought_signature": "sig-abc"}}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }))
        .unwrap();
        let dialect = ChatCompletionsDialect::openai_compatible();
        let response = decode_response(&scope(), &model, &body, &dialect).unwrap();
        assert_eq!(
            response.termination(),
            &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
        );
        let call = response
            .content()
            .iter()
            .find_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call),
                _ => None,
            })
            .expect("synthesized tool call");
        assert_eq!(call.id(), "call_0");
        assert_eq!(call.arguments(), &serde_json::json!({}));

        let extra_item = response
            .content()
            .iter()
            .find_map(|part| match part {
                ContentPart::ProviderOpaque(item)
                    if item.kind() == super::super::TOOL_CALL_EXTRA_CONTENT_OPAQUE_KIND =>
                {
                    Some(item)
                }
                _ => None,
            })
            .expect("preserved extra_content");
        assert_eq!(extra_item.relations()[0].kind(), "call");
        assert_eq!(extra_item.relations()[0].target_id(), "call_0");

        let history = response.project_assistant_history().into_message().unwrap();
        let replayed = super::super::encode_request(
            &scope(),
            &model,
            &LanguageRequest::new(vec![history.clone()]),
            false,
            &dialect,
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(
            replayed["messages"][0]["tool_calls"][0]["extra_content"],
            serde_json::json!({"google": {"thought_signature": "sig-abc"}})
        );

        let foreign = super::super::encode_request(
            &minimax_scope(),
            &model,
            &LanguageRequest::new(vec![history]),
            false,
            &dialect,
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(
            foreign["messages"][0]["tool_calls"][0]
                .get("extra_content")
                .is_none()
        );
    }

    #[test]
    fn decodes_thinking_blocks_excluded_reasoning_tokens_cjk_citations_and_logprobs_audio() {
        let model = ModelId::new("mistral-thinking").unwrap();
        let body = serde_json::to_vec(&serde_json::json!({
            "id": "chat-compat-1",
            "model": model.as_str(),
            "choices": [{
                "index": 0,
                "logprobs": {"content": [{"token": "你", "logprob": -0.1}]},
                "message": {
                    "role": "assistant",
                    "refusal": false,
                    "content": [
                        {"type": "thinking", "thinking": [{"type": "text", "text": "reason"}]},
                        {"type": "text", "text": "你好世界"}
                    ],
                    "audio": {"id": "audio_1", "data": "AAEC", "transcript": "你好世界"},
                    "annotations": [{
                        "type": "url_citation",
                        "url_citation": {
                            "url": "https://example.com/cjk",
                            "title": "CJK",
                            "start_index": 0,
                            "end_index": 12
                        }
                    }]
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "completion_tokens_details": {"reasoning_tokens": 20}
            }
        }))
        .unwrap();
        let dialect = ChatCompletionsDialect::openai_compatible()
            .with_reasoning_token_accounting(ReasoningTokenAccounting::ExcludedFromCompletion);
        let response = decode_response(&scope(), &model, &body, &dialect).unwrap();
        assert!(matches!(
            response.content(),
            [
                ContentPart::Reasoning { text: r },
                ContentPart::Text { text: t },
                ContentPart::Citation(c)
            ] if r == "reason"
                && t == "你好世界"
                && c.url() == Some("https://example.com/cjk")
                && c.start.is_none()
                && c.end.is_none()
        ));
        assert_eq!(response.usage().output_tokens, UsageValue::Known(70));
        assert_eq!(response.usage().total_tokens, UsageValue::Known(170));
        assert_eq!(response.usage().reasoning_tokens, UsageValue::Known(20));
        assert_eq!(
            response.provider_metadata()["openai"]["logprobs"]["content"][0]["token"],
            "你"
        );
        assert_eq!(
            response.provider_metadata()["openai"]["audio"]["id"],
            "audio_1"
        );
    }

    #[test]
    fn rejects_duplicate_non_empty_tool_call_ids_while_synthesizing_empty_ones() {
        let model = ModelId::new("test-model").unwrap();
        let duplicate = serde_json::to_vec(&serde_json::json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call_dup", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"id": "call_dup", "type": "function", "function": {"name": "b", "arguments": "{}"}}
                    ]
                },
                "finish_reason": "tool_calls"
            }]
        }))
        .unwrap();
        let error = decode_response(
            &scope(),
            &model,
            &duplicate,
            &ChatCompletionsDialect::generic(),
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(error.message().contains("duplicate tool call IDs"));

        let empty_ids = serde_json::to_vec(&serde_json::json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"id": "", "type": "function", "function": {"name": "b", "arguments": "{}"}}
                    ]
                },
                "finish_reason": "tool_calls"
            }]
        }))
        .unwrap();
        let response = decode_response(
            &scope(),
            &model,
            &empty_ids,
            &ChatCompletionsDialect::generic(),
        )
        .unwrap();
        let ids: Vec<_> = response
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call.id()),
                _ => None,
            })
            .collect();
        assert_eq!(ids, ["call_0", "call_1"]);
    }

    #[test]
    fn choice_index_defaults_when_omitted_or_null_and_model_trims_whitespace() {
        let fallback = ModelId::new("fallback-model").unwrap();
        for (choice, raw_model, expected_model) in [
            (
                serde_json::json!({"message": {"content": "ok"}, "finish_reason": "stop"}),
                Some("  gpt-5.6-sol  "),
                "gpt-5.6-sol",
            ),
            (
                serde_json::json!({"index": null, "message": {"content": "ok"}, "finish_reason": "stop"}),
                Some("   "),
                "fallback-model",
            ),
        ] {
            let body = serde_json::to_vec(&serde_json::json!({
                "model": raw_model,
                "choices": [choice]
            }))
            .unwrap();
            let response = decode_response(
                &scope(),
                &fallback,
                &body,
                &ChatCompletionsDialect::generic(),
            )
            .unwrap();
            assert_eq!(response.model().unwrap().as_str(), expected_model);
        }

        let nonzero = serde_json::to_vec(&serde_json::json!({
            "choices": [{"index": 1, "message": {"content": "ok"}, "finish_reason": "stop"}]
        }))
        .unwrap();
        assert_eq!(
            decode_response(
                &scope(),
                &fallback,
                &nonzero,
                &ChatCompletionsDialect::generic(),
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Protocol
        );
    }

    #[test]
    fn merge_response_metadata_tolerates_drift_and_skips_empty_overwrites() {
        let mut metadata = BTreeMap::new();
        merge_response_metadata(
            &mut metadata,
            BTreeMap::from([
                ("service_tier".to_string(), Value::String("default".into())),
                (
                    "system_fingerprint".to_string(),
                    Value::String("fp_1".into()),
                ),
            ]),
        )
        .unwrap();
        merge_response_metadata(
            &mut metadata,
            BTreeMap::from([
                ("service_tier".to_string(), Value::String(String::new())),
                ("system_fingerprint".to_string(), Value::Null),
            ]),
        )
        .unwrap();
        assert_eq!(metadata["service_tier"], "default");
        assert_eq!(metadata["system_fingerprint"], "fp_1");

        merge_response_metadata(
            &mut metadata,
            BTreeMap::from([
                ("service_tier".to_string(), Value::String("priority".into())),
                (
                    "system_fingerprint".to_string(),
                    Value::String("fp_2".into()),
                ),
            ]),
        )
        .unwrap();
        assert_eq!(metadata["service_tier"], "priority");
        assert_eq!(metadata["system_fingerprint"], "fp_2");
    }
}
