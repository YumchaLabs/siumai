use std::collections::BTreeMap;

use serde_json::{Map, Value};
use siumai_core::{
    Citation, ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse, LanguageTermination,
    ModelId, OpaqueProviderItem, ProviderProvenance, ProviderScope, ToolCall, Usage, UsageValue,
};

use super::ChatCompletionsDialect;
use super::reasoning::preserve_reasoning_details;
use super::wire::{AssistantMessageWire, ChatResponseWire, ToolCallWire, UsageWire};
use crate::bounds::is_http_url;
use crate::openai_error::SanitizedJsonError;

const MAX_PROVIDER_METADATA_ENTRIES: usize = 32;
const MAX_PROVIDER_METADATA_KEY_BYTES: usize = 128;
const MAX_PROVIDER_METADATA_BYTES: usize = 32 * 1024;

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
        selected_response_metadata(&wire.extra)?,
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
        decode_content(scope, model, value, &mut content)?;
    }
    if let Some(annotations) = message.extra.get("annotations") {
        let mut citations = Vec::new();
        decode_citations(annotations, &mut citations)?;
        validate_citation_bounds(&citations, || text_length(&content))?;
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
    for call in message.tool_calls {
        if let Some(call) = decode_tool_call(call, termination)? {
            content.push(ContentPart::ToolCall(call));
        }
    }
    Ok(content)
}

fn decode_content(
    scope: &ProviderScope,
    model: &ModelId,
    value: Value,
    output: &mut Vec<ContentPart>,
) -> Result<(), Error> {
    match value {
        Value::Null => Ok(()),
        Value::String(text) => {
            output.push(ContentPart::Text { text });
            Ok(())
        }
        Value::Array(parts) => {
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
        _ => Err(protocol_error(
            "Chat Completions message content had an unsupported JSON shape",
        )),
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
        let start = citation.get("start_index").and_then(Value::as_u64);
        let end = citation.get("end_index").and_then(Value::as_u64);
        if !matches!((start, end), (Some(start), Some(end)) if start <= end) {
            return Err(protocol_error(
                "Chat Completions url_citation bounds were invalid",
            ));
        }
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

pub(crate) fn validate_citation_bounds(
    citations: &[Citation],
    text_length: impl FnOnce() -> usize,
) -> Result<(), Error> {
    if !citations.is_empty() {
        let text_length = text_length() as u64;
        if citations
            .iter()
            .any(|citation| citation.end.is_some_and(|end| end > text_length))
        {
            return Err(protocol_error(
                "Chat Completions url_citation bounds exceeded the response text",
            ));
        }
    }
    Ok(())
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

fn decode_tool_call(
    call: ToolCallWire,
    termination: &LanguageTermination,
) -> Result<Option<ToolCall>, Error> {
    if call.kind != "function" || call.id.is_empty() || call.function.name.is_empty() {
        return Err(protocol_error(
            "Chat Completions tool call identity or type was invalid",
        ));
    }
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
    ToolCall::local(call.id, call.function.name, arguments)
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
    usage.input_tokens = usage_value(wire.prompt_tokens);
    usage.output_tokens = usage_value(wire.completion_tokens);
    usage.total_tokens = usage_value(wire.total_tokens);
    usage.reasoning_tokens =
        usage_value(completion_details.and_then(|details| details.reasoning_tokens));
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
    match response_model.filter(|value| !value.is_empty()) {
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
            && current
                .get(&key)
                .is_some_and(|existing| !existing.is_null() && existing != &value)
        {
            return Err(protocol_error(
                "Chat Completions stream changed stable response metadata",
            ));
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
    let encoded = serde_json::to_vec(metadata).map_err(|source| {
        Error::new(ErrorKind::Protocol, "provider metadata was not valid JSON").with_source(source)
    })?;
    if encoded.len() > MAX_PROVIDER_METADATA_BYTES {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "Chat Completions provider metadata exceeded its byte limit",
        ));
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
}
