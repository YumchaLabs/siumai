use std::collections::BTreeMap;

use base64::Engine as _;
use serde_json::{Map, Value};
use siumai_core::{
    Citation, ContentPart, LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse,
    LanguageTermination, MediaData, MediaPart, ModelId, OpaqueProviderItem,
    PartialLanguageOutputPart, ProviderItemRelation, ProviderProvenance, ProviderScope, ToolCall,
    Usage, UsageValue, Warning,
};

use super::native_content::{caller_is_replayable, inspect_hosted_tool_value, validate_caller};
use super::wire::{
    MessageResponseWire, MessagesUsageIteration, MessagesUsageIterationKind, UsageWire,
};
use super::{
    MessagesCodecError, OPAQUE_CONTENT_BLOCK_KIND, OPAQUE_TRUNCATED_TOOL_CALL_KIND, PROTOCOL_ID,
};

/// Strictness policy for decoding Anthropic Messages responses and SSE streams.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MessagesDecodeMode {
    /// Official Anthropic Messages strict validation (default).
    /// Requires non-empty signatures on thinking blocks and rejects unknown SSE events.
    #[default]
    Strict,
    /// Lenient compatibility mode for Anthropic-compatible gateways and proxies.
    /// Tolerates unsigned thinking blocks and ignores unknown SSE event types.
    Lenient,
}

/// Decode a bounded truncated tool call retained after `max_tokens` exhaustion.
pub fn decode_truncated_tool_call(item: &OpaqueProviderItem) -> Option<PartialLanguageOutputPart> {
    if item.kind() != OPAQUE_TRUNCATED_TOOL_CALL_KIND
        || item.provenance().protocol().as_str() != PROTOCOL_ID
    {
        return None;
    }
    serde_json::from_value(item.data().clone()).ok()
}

/// Decode one terminal Anthropic Messages response into the canonical response.
///
/// Thinking blocks require a signature and retain their native replay state.
/// Client toolset members are retained as opaque blocks with their toolset identity.
pub fn decode_response(
    body: &[u8],
    scope: &ProviderScope,
    requested_model: &ModelId,
) -> Result<LanguageResponse, MessagesCodecError> {
    decode_response_with_mode(body, scope, requested_model, MessagesDecodeMode::Strict)
}

/// Decode one terminal Anthropic Messages response using an explicit decode strictness mode.
pub fn decode_response_with_mode(
    body: &[u8],
    scope: &ProviderScope,
    requested_model: &ModelId,
    mode: MessagesDecodeMode,
) -> Result<LanguageResponse, MessagesCodecError> {
    let wire = serde_json::from_slice::<MessageResponseWire>(body)
        .map_err(MessagesCodecError::json_decode)?;
    decode_response_wire(wire, scope, requested_model, mode)
}

pub(crate) fn decode_response_wire(
    wire: MessageResponseWire,
    scope: &ProviderScope,
    requested_model: &ModelId,
    mode: MessagesDecodeMode,
) -> Result<LanguageResponse, MessagesCodecError> {
    if wire.kind != "message" || wire.role != "assistant" {
        return Err(MessagesCodecError::ProtocolViolation {
            reason: "terminal response was not an assistant message",
        });
    }
    if wire.id.trim().is_empty() {
        return Err(MessagesCodecError::ProtocolViolation {
            reason: "terminal response omitted its message ID",
        });
    }
    let model = if wire.model.trim().is_empty() {
        requested_model.clone()
    } else {
        ModelId::new(wire.model.clone()).map_err(MessagesCodecError::InvalidModelId)?
    };
    let stop = map_stop_reason(wire.stop_reason.as_deref())?;
    let refusal_reason = decode_refusal_reason(wire.stop_details.as_ref())?;
    // Anthropic marks any partial output preceding `refusal` as invalid. Keep
    // the raw stop details as provider metadata, but expose only the canonical
    // refusal in the terminal response.
    let content = if matches!(
        &stop,
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    ) {
        refusal_content(refusal_reason)
    } else {
        let mut content = Vec::new();
        for block in &wire.content {
            if wire.stop_reason.as_deref() == Some("schema_enforcement_failed")
                && !is_thinking_block(block)
            {
                continue;
            }
            content.extend(decode_content_block_with_mode(block, scope, &model, mode)?);
        }
        content
    };
    let usage = decode_usage(&wire.usage);
    let provider = response_metadata(
        wire.extra,
        wire.stop_sequence,
        wire.stop_details,
        &wire.usage,
    );
    let response = LanguageResponse::new(stop, content, usage)
        .map_err(MessagesCodecError::InvalidCanonicalResponse)?
        .with_id(wire.id)
        .with_model(model)
        .with_provider_metadata(single_namespace_metadata(provider));
    Ok(response)
}

pub(crate) struct StreamResponseParts<'a> {
    pub(crate) id: String,
    pub(crate) model: ModelId,
    pub(crate) stop_reason: Option<&'a str>,
    pub(crate) stop_sequence: Option<String>,
    pub(crate) stop_details: Option<Value>,
    pub(crate) content: Vec<ContentPart>,
    pub(crate) warnings: Vec<Warning>,
    pub(crate) usage_wire: &'a UsageWire,
    pub(crate) provider: BTreeMap<String, Value>,
}

pub(crate) fn build_stream_response(
    parts: StreamResponseParts<'_>,
) -> Result<LanguageResponse, MessagesCodecError> {
    let stop = map_stop_reason(parts.stop_reason)?;
    let refusal_reason = decode_refusal_reason(parts.stop_details.as_ref())?;
    // Stream deltas are provisional. The terminal response must not promote
    // content that Anthropic invalidated with a refusal stop reason.
    let content = if matches!(
        &stop,
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    ) {
        refusal_content(refusal_reason)
    } else {
        parts.content
    };
    let usage = decode_usage(parts.usage_wire);
    let provider = response_metadata(
        parts.provider,
        parts.stop_sequence,
        parts.stop_details,
        parts.usage_wire,
    );
    LanguageResponse::new(stop, content, usage)
        .map_err(MessagesCodecError::InvalidCanonicalResponse)
        .map(|response| {
            response
                .with_id(parts.id)
                .with_model(parts.model)
                .with_warnings(parts.warnings)
                .with_provider_metadata(single_namespace_metadata(provider))
        })
}

pub(super) fn is_thinking_block(block: &Value) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("thinking" | "redacted_thinking")
    )
}

pub(crate) fn decode_content_block_with_mode(
    block: &Value,
    scope: &ProviderScope,
    model: &ModelId,
    mode: MessagesDecodeMode,
) -> Result<Vec<ContentPart>, MessagesCodecError> {
    let object = block
        .as_object()
        .ok_or(MessagesCodecError::ProtocolViolation {
            reason: "response content block was not an object",
        })?;
    let kind = object.get("type").and_then(Value::as_str).ok_or(
        MessagesCodecError::ProtocolViolation {
            reason: "response content block omitted its type",
        },
    )?;
    match kind {
        "text" => decode_text_block(object),
        "thinking" => {
            let thinking = required_string(object, "thinking")?;
            let signature = match object.get("signature") {
                None | Some(Value::Null) => None,
                Some(Value::String(signature)) if signature.is_empty() => None,
                Some(Value::String(signature)) => Some(signature.as_str()),
                Some(_) => {
                    return Err(MessagesCodecError::ProtocolViolation {
                        reason: "response content block signature was not a string",
                    });
                }
            };
            match (signature, mode) {
                (Some(_), _) => Ok(vec![
                    ContentPart::Reasoning {
                        text: thinking.to_string(),
                    },
                    ContentPart::ProviderOpaque(retain_native_block(block, scope, model)?),
                ]),
                (None, MessagesDecodeMode::Lenient) => Ok(vec![ContentPart::Reasoning {
                    text: thinking.to_string(),
                }]),
                (None, MessagesDecodeMode::Strict) => Err(MessagesCodecError::ProtocolViolation {
                    reason: "response content block omitted a required field",
                }),
            }
        }
        "redacted_thinking" => {
            required_non_empty_string(object, "data")?;
            Ok(vec![ContentPart::ProviderOpaque(retain_native_block(
                block, scope, model,
            )?)])
        }
        "compaction" => {
            super::compaction::validate_compaction_block(block)?;
            Ok(vec![ContentPart::ProviderOpaque(retain_native_block(
                block, scope, model,
            )?)])
        }
        "tool_use" => {
            let id = required_non_empty_string(object, "id")?.to_string();
            let name = required_non_empty_string(object, "name")?.to_string();
            let input =
                object
                    .get("input")
                    .cloned()
                    .ok_or(MessagesCodecError::ProtocolViolation {
                        reason: "tool_use block omitted its input",
                    })?;
            let caller = validate_caller(object)?;
            let toolset = super::native_content::toolset_name(object)?;
            let mut parts = Vec::new();
            if toolset.is_none() && caller_is_replayable(caller) {
                parts.push(ContentPart::ToolCall(
                    ToolCall::local(id, name, input)
                        .map_err(MessagesCodecError::InvalidToolCall)?,
                ));
            }
            if caller.is_some() || toolset.is_some() {
                parts.push(ContentPart::ProviderOpaque(retain_native_block(
                    block, scope, model,
                )?));
            }
            Ok(parts)
        }
        "refusal" => Ok(vec![ContentPart::Refusal {
            reason: object
                .get("refusal")
                .or_else(|| object.get("reason"))
                .and_then(Value::as_str)
                .map(ToString::to_string),
        }]),
        "image" | "document" => Ok(vec![ContentPart::Media(decode_media_block(kind, object)?)]),
        _ => Ok(vec![ContentPart::ProviderOpaque(retain_native_block(
            block, scope, model,
        )?)]),
    }
}

fn decode_text_block(object: &Map<String, Value>) -> Result<Vec<ContentPart>, MessagesCodecError> {
    let text = required_string(object, "text")?;
    let mut parts = vec![ContentPart::Text {
        text: text.to_string(),
    }];
    if let Some(citations) = object.get("citations").filter(|value| !value.is_null()) {
        let citations = citations
            .as_array()
            .ok_or(MessagesCodecError::ProtocolViolation {
                reason: "text citations were not an array",
            })?;
        for (index, citation) in citations.iter().enumerate() {
            parts.push(ContentPart::Citation(decode_citation(citation, index)?));
        }
    }
    Ok(parts)
}

fn decode_citation(value: &Value, index: usize) -> Result<Citation, MessagesCodecError> {
    let object = value
        .as_object()
        .ok_or(MessagesCodecError::ProtocolViolation {
            reason: "citation entry was not an object",
        })?;
    let url = object
        .get("url")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let source_id = url.clone().or_else(|| {
        object
            .get("encrypted_index")
            .and_then(Value::as_str)
            .map(ToString::to_string)
    });
    let source_id = source_id.unwrap_or_else(|| {
        object
            .get("document_index")
            .and_then(Value::as_u64)
            .map_or_else(
                || format!("citation-{index}"),
                |value| format!("document-{value}"),
            )
    });
    let title = object
        .get("title")
        .or_else(|| object.get("document_title"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let start = object
        .get("start_char_index")
        .or_else(|| object.get("start_page_number"))
        .or_else(|| object.get("start_block_index"))
        .and_then(Value::as_u64);
    let end = object
        .get("end_char_index")
        .or_else(|| object.get("end_page_number"))
        .or_else(|| object.get("end_block_index"))
        .and_then(Value::as_u64);
    Ok(Citation {
        source_id,
        title,
        url,
        start,
        end,
        provider: single_namespace_metadata(object.clone().into_iter().collect()),
    })
}

fn decode_media_block(
    block_type: &str,
    object: &Map<String, Value>,
) -> Result<MediaPart, MessagesCodecError> {
    let source = object.get("source").and_then(Value::as_object).ok_or(
        MessagesCodecError::ProtocolViolation {
            reason: "media content block omitted its source",
        },
    )?;
    let source_type = required_non_empty_string(source, "type")?;
    let (media_type, data) = match source_type {
        "base64" => {
            let media_type = required_non_empty_string(source, "media_type")?.to_string();
            let encoded = required_non_empty_string(source, "data")?;
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|_| MessagesCodecError::ProtocolViolation {
                    reason: "media content block contained invalid base64",
                })?;
            (media_type, MediaData::Bytes(decoded.into()))
        }
        "url" => {
            let url = required_non_empty_string(source, "url")?.to_string();
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| {
                    if block_type == "document" {
                        "application/pdf".to_string()
                    } else {
                        "application/octet-stream".to_string()
                    }
                });
            (media_type, MediaData::Url(url))
        }
        _ => {
            return Err(MessagesCodecError::Unsupported {
                feature: "this response media source",
            });
        }
    };
    Ok(MediaPart {
        media_type,
        data,
        name: object
            .get("title")
            .and_then(Value::as_str)
            .map(ToString::to_string),
    })
}

fn retain_native_block(
    block: &Value,
    scope: &ProviderScope,
    model: &ModelId,
) -> Result<OpaqueProviderItem, MessagesCodecError> {
    let provenance = ProviderProvenance::from_scope(scope, model.clone())
        .map_err(MessagesCodecError::InvalidProvenance)?;
    let mut builder =
        OpaqueProviderItem::builder(provenance, OPAQUE_CONTENT_BLOCK_KIND, block.clone());
    if let Some(id) = block.get("id").and_then(Value::as_str) {
        builder = builder.item_id(id);
    }
    if let Some(hosted) = inspect_hosted_tool_value(block)? {
        if let Some(id) = hosted.item_id() {
            builder = builder.item_id(id);
        }
        if let Some(tool_use_id) = hosted.related_tool_use_id() {
            builder = builder.relation(
                ProviderItemRelation::related_item(tool_use_id)
                    .map_err(MessagesCodecError::InvalidOpaqueItem)?,
            );
        }
        if let Some(caller_id) = hosted.caller_tool_id() {
            builder = builder.relation(
                ProviderItemRelation::caller(caller_id)
                    .map_err(MessagesCodecError::InvalidOpaqueItem)?,
            );
        }
    } else if block.get("type").and_then(Value::as_str) == Some("tool_use")
        && let Some(caller) = validate_caller(
            block
                .as_object()
                .expect("retained response block was validated as an object"),
        )?
        && let Some(caller_id) = caller
            .as_object()
            .and_then(|object| object.get("tool_id"))
            .and_then(Value::as_str)
    {
        builder = builder.relation(
            ProviderItemRelation::caller(caller_id)
                .map_err(MessagesCodecError::InvalidOpaqueItem)?,
        );
    }
    builder
        .build()
        .map_err(MessagesCodecError::InvalidOpaqueItem)
}

pub(crate) fn map_stop_reason(
    stop_reason: Option<&str>,
) -> Result<LanguageTermination, MessagesCodecError> {
    let stop_reason = stop_reason.ok_or(MessagesCodecError::ProtocolViolation {
        reason: "terminal response omitted its stop reason",
    })?;
    let mapping = match stop_reason {
        "end_turn" | "stop_sequence" => {
            LanguageTermination::Completed(LanguageCompletionReason::Stop)
        }
        "tool_use" => LanguageTermination::Completed(LanguageCompletionReason::ToolCalls),
        "max_tokens" => LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens),
        "refusal" => LanguageTermination::Completed(LanguageCompletionReason::Refusal),
        "pause_turn"
        | "model_context_window_exceeded"
        | "compaction"
        | "schema_enforcement_failed" => LanguageTermination::Incomplete(
            LanguageIncompleteReason::Other(stop_reason.to_string()),
        ),
        other => {
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(other.to_string()))
        }
    };
    Ok(mapping)
}

pub(crate) fn decode_usage(wire: &UsageWire) -> Usage {
    let served_fallback = wire.served_fallback();
    let executor_iterations = wire
        .iterations
        .as_deref()
        .filter(|iterations| !iterations.is_empty() && served_fallback.is_none());
    let no_cache_input =
        match aggregate_iteration_field(executor_iterations, |iteration| iteration.input_tokens) {
            IterationAggregate::Complete(sum) => UsageValue::from(sum),
            IterationAggregate::PartialMissing => UsageValue::Unknown,
            IterationAggregate::NoneReported => UsageValue::from(wire.input_tokens),
        };
    let output_tokens =
        match aggregate_iteration_field(executor_iterations, |iteration| iteration.output_tokens) {
            IterationAggregate::Complete(sum) => UsageValue::from(sum),
            IterationAggregate::PartialMissing => UsageValue::Unknown,
            IterationAggregate::NoneReported => UsageValue::from(wire.output_tokens),
        };
    let (cache_read_tokens, cache_read_for_total) = resolve_cache_bucket(
        aggregate_iteration_cache_field(
            executor_iterations,
            wire,
            |iteration| iteration.cache_read_input_tokens.map(UsageValue::Known),
            wire.cache_read_input_tokens,
        ),
        wire.cache_read_input_tokens
            .or_else(|| served_fallback.and_then(|iteration| iteration.cache_read_input_tokens)),
    );
    let (cache_write_tokens, cache_write_for_total) = resolve_cache_bucket(
        match served_fallback {
            Some(iteration) if wire.cache_creation_input_tokens.is_none() => {
                iteration_cache_write(iteration).map_or(IterationAggregate::NoneReported, |count| {
                    IterationAggregate::Complete(count.value())
                })
            }
            _ => aggregate_iteration_cache_field(
                executor_iterations,
                wire,
                iteration_cache_write,
                wire.cache_creation_input_tokens,
            ),
        },
        wire.cache_creation_input_tokens,
    );
    let input_tokens = UsageValue::from(
        no_cache_input
            .value()
            .zip(cache_read_for_total)
            .zip(cache_write_for_total)
            .and_then(|((uncached, read), write)| uncached.checked_add(read)?.checked_add(write)),
    );
    let reasoning_tokens = UsageValue::from(
        wire.output_tokens_details
            .as_ref()
            .and_then(|details| details.thinking_tokens),
    );
    let output_breakdown_applies = output_tokens == UsageValue::from(wire.output_tokens)
        && !executor_iterations.is_some_and(|iterations| {
            iterations
                .iter()
                .any(|iteration| iteration.kind == MessagesUsageIterationKind::Compaction)
        });
    let total = input_tokens.checked_add(output_tokens);
    let details = wire.provider_details();
    let mut usage = Usage::default()
        .with_input_tokens(input_tokens)
        .with_no_cache_input_tokens(no_cache_input)
        .with_output_tokens(output_tokens)
        .with_text_output_tokens(
            output_tokens
                .value()
                .zip(reasoning_tokens.value())
                .and_then(|(output, thinking)| output.checked_sub(thinking))
                .filter(|_| output_breakdown_applies),
        )
        .with_total_tokens(total)
        .with_reasoning_tokens(reasoning_tokens)
        .with_cache_read_tokens(cache_read_tokens)
        .with_cache_write_tokens(cache_write_tokens);
    if !details.is_empty() {
        usage = usage.with_provider_value(PROTOCOL_ID, Value::Object(details));
    }
    usage
}

enum IterationAggregate {
    NoneReported,
    PartialMissing,
    Complete(Option<u64>),
}

fn resolve_cache_bucket(
    aggregate: IterationAggregate,
    fallback: Option<u64>,
) -> (UsageValue, Option<u64>) {
    match aggregate {
        IterationAggregate::Complete(Some(sum)) => (UsageValue::Known(sum), Some(sum)),
        IterationAggregate::Complete(None) | IterationAggregate::PartialMissing => {
            (UsageValue::Unknown, None)
        }
        // Omitted cache counters on a non-cached call remain individually Unknown
        // while contributing zero to the aggregate total input tokens.
        IterationAggregate::NoneReported => {
            (UsageValue::from(fallback), Some(fallback.unwrap_or(0)))
        }
    }
}

fn iteration_cache_write(iteration: &MessagesUsageIteration) -> Option<UsageValue> {
    if let Some(count) = iteration.cache_creation_input_tokens {
        return Some(UsageValue::Known(count));
    }
    iteration
        .cache_creation
        .as_ref()
        .filter(|breakdown| !breakdown.is_empty())
        .map(|breakdown| UsageValue::from(breakdown.total()))
}

fn aggregate_iteration_cache_field(
    iterations: Option<&[MessagesUsageIteration]>,
    wire: &UsageWire,
    value: impl Fn(&MessagesUsageIteration) -> Option<UsageValue>,
    wire_value: Option<u64>,
) -> IterationAggregate {
    let Some(iterations) = iterations else {
        return IterationAggregate::NoneReported;
    };
    let message_count = iterations
        .iter()
        .filter(|iteration| iteration.kind == MessagesUsageIterationKind::Message)
        .count();
    let mut saw_present = false;
    let mut saw_unfilled_missing = false;
    let mut saw_fillable_message_missing = false;
    let mut total: Option<u64> = Some(0);
    for iteration in iterations.iter().filter(|iteration| {
        matches!(
            iteration.kind,
            MessagesUsageIterationKind::Compaction | MessagesUsageIterationKind::Message
        )
    }) {
        match value(iteration) {
            Some(current) => {
                saw_present = true;
                total = total.and_then(|sum| sum.checked_add(current.value()?));
            }
            None => {
                // When Anthropic emits compaction + a single message iteration whose
                // input/output match the top-level usage object, the top-level cache
                // field is authoritative for that omitted message iteration.
                let fillable = message_count == 1
                    && iteration.kind == MessagesUsageIterationKind::Message
                    && iteration.input_tokens == wire.input_tokens
                    && iteration.output_tokens == wire.output_tokens
                    && wire_value.is_some();
                if fillable {
                    saw_fillable_message_missing = true;
                } else {
                    saw_unfilled_missing = true;
                }
            }
        }
    }
    if !saw_present {
        return IterationAggregate::NoneReported;
    }
    if saw_unfilled_missing {
        return IterationAggregate::PartialMissing;
    }
    if saw_fillable_message_missing {
        total = total.and_then(|sum| sum.checked_add(wire_value?));
    }
    IterationAggregate::Complete(total)
}

fn aggregate_iteration_field(
    iterations: Option<&[MessagesUsageIteration]>,
    value: impl Fn(&MessagesUsageIteration) -> Option<u64>,
) -> IterationAggregate {
    let Some(iterations) = iterations else {
        return IterationAggregate::NoneReported;
    };
    let mut saw_present = false;
    let mut saw_missing = false;
    let mut total: Option<u64> = Some(0);
    for iteration in iterations.iter().filter(|iteration| {
        matches!(
            iteration.kind,
            MessagesUsageIterationKind::Compaction | MessagesUsageIterationKind::Message
        )
    }) {
        match value(iteration) {
            Some(current) => {
                saw_present = true;
                total = total.and_then(|sum| sum.checked_add(current));
            }
            None => {
                saw_missing = true;
            }
        }
    }
    match (saw_present, saw_missing) {
        (false, _) => IterationAggregate::NoneReported,
        (true, true) => IterationAggregate::PartialMissing,
        (true, false) => IterationAggregate::Complete(total),
    }
}

pub(crate) fn decode_refusal_reason(
    stop_details: Option<&Value>,
) -> Result<Option<String>, MessagesCodecError> {
    let Some(stop_details) = stop_details else {
        return Ok(None);
    };
    let object = stop_details
        .as_object()
        .ok_or(MessagesCodecError::ProtocolViolation {
            reason: "stop_details was not an object",
        })?;
    for field in ["type", "category", "explanation", "recommended_model"] {
        if object
            .get(field)
            .is_some_and(|value| !value.is_null() && !value.is_string())
        {
            return Err(MessagesCodecError::ProtocolViolation {
                reason: "stop_details contained a non-string known field",
            });
        }
    }
    Ok(object
        .get("explanation")
        .and_then(Value::as_str)
        .map(ToString::to_string))
}

fn refusal_content(reason: Option<String>) -> Vec<ContentPart> {
    vec![ContentPart::Refusal { reason }]
}

fn response_metadata(
    mut values: BTreeMap<String, Value>,
    stop_sequence: Option<String>,
    stop_details: Option<Value>,
    usage: &UsageWire,
) -> BTreeMap<String, Value> {
    if let Some(stop_sequence) = stop_sequence {
        values.insert("stop_sequence".to_string(), Value::String(stop_sequence));
    }
    if let Some(stop_details) = stop_details {
        values.insert("stop_details".to_string(), stop_details);
    }
    let raw_usage = usage.provider_details();
    if let Some(iterations) = raw_usage.get("iterations").cloned() {
        values.insert("iterations".to_string(), iterations);
    }
    if !raw_usage.is_empty() {
        values.insert("usage".to_string(), Value::Object(raw_usage));
    }
    values
}

fn single_namespace_metadata(values: BTreeMap<String, Value>) -> BTreeMap<String, Value> {
    if values.is_empty() {
        BTreeMap::new()
    } else {
        BTreeMap::from([(
            PROTOCOL_ID.to_string(),
            Value::Object(values.into_iter().collect()),
        )])
    }
}

fn required_string<'a>(
    object: &'a Map<String, Value>,
    field: &'static str,
) -> Result<&'a str, MessagesCodecError> {
    object
        .get(field)
        .and_then(Value::as_str)
        .ok_or(MessagesCodecError::ProtocolViolation {
            reason: "content block omitted a required string field",
        })
}

fn required_non_empty_string<'a>(
    object: &'a Map<String, Value>,
    field: &'static str,
) -> Result<&'a str, MessagesCodecError> {
    required_string(object, field).and_then(|value| {
        if value.is_empty() {
            Err(MessagesCodecError::ProtocolViolation {
                reason: "content block contained an empty required string field",
            })
        } else {
            Ok(value)
        }
    })
}
