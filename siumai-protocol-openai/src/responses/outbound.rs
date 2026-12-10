//! Downstream OpenAI Responses JSON projection.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};
use siumai_core::{
    Citation, ContentPart, Error, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageResponse, LanguageTermination, ModelId, Usage,
};

use crate::bounds::is_http_url;
use crate::outbound::{
    MAX_OUTPUT_BYTES, MAX_TOOL_CALLS, charge_bytes, generated_identity, json_size,
    protocol_violation, response_limit, serialize_tool_arguments, unsupported, validate_identifier,
};

const MAX_OUTPUT_ITEMS: usize = siumai_core::DEFAULT_OPAQUE_ITEM_COUNT_LIMIT;
const MAX_ITEM_BYTES: usize = siumai_core::DEFAULT_OPAQUE_ITEM_LIMIT - 8 * 1024;

pub(super) struct ResponseIdentity {
    pub(super) id: String,
    pub(super) model: ModelId,
    pub(super) created_at: u64,
}

pub(super) fn response_id(id: &str) -> Result<String, Error> {
    validate_identifier(id)?;
    if id.starts_with("resp_") {
        Ok(id.to_owned())
    } else {
        Ok(format!("resp_{id}"))
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) enum Output {
    Text {
        text: String,
        annotations: Vec<Value>,
    },
    Reasoning(String),
    Refusal(String),
    Function {
        call_id: String,
        name: String,
        arguments: String,
    },
}

impl Output {
    pub(super) fn text(text: String) -> Self {
        Self::Text {
            text,
            annotations: Vec::new(),
        }
    }

    pub(super) fn id(&self, response_id: &str, index: usize) -> String {
        let prefix = match self {
            Self::Text { .. } | Self::Refusal(_) => "msg",
            Self::Reasoning(_) => "rs",
            Self::Function { .. } => "fc",
        };
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut scope = DefaultHasher::new();
        response_id.hash(&mut scope);
        format!("{prefix}_{:016x}_{index}", scope.finish())
    }

    pub(super) fn part(&self) -> Option<Value> {
        match self {
            Self::Text { text, annotations } => Some(json!({
                "type": "output_text", "text": text, "annotations": annotations, "logprobs": [],
            })),
            Self::Reasoning(text) => Some(json!({"type": "summary_text", "text": text})),
            Self::Refusal(reason) => Some(json!({"type": "refusal", "refusal": reason})),
            Self::Function { .. } => None,
        }
    }

    pub(super) fn item(&self, id: &str, status: &str, added: bool) -> Value {
        match self {
            Self::Text { .. } | Self::Refusal(_) => json!({
                "id": id, "type": "message", "role": "assistant", "status": status,
                "content": if added { None } else { self.part() }.into_iter().collect::<Vec<_>>(),
            }),
            Self::Reasoning(_) => json!({
                "id": id, "type": "reasoning", "status": status,
                "summary": if added { None } else { self.part() }.into_iter().collect::<Vec<_>>(),
            }),
            Self::Function {
                call_id,
                name,
                arguments,
            } => json!({
                "id": id, "type": "function_call", "status": status, "call_id": call_id, "name": name,
                "arguments": if added { "" } else { arguments.as_str() },
            }),
        }
    }

    pub(super) fn value(&self) -> &str {
        match self {
            Self::Text { text, .. } | Self::Reasoning(text) | Self::Refusal(text) => text,
            Self::Function { arguments, .. } => arguments,
        }
    }

    pub(super) fn byte_size(&self) -> Result<usize, Error> {
        json_size(&self.item("", "completed", false), MAX_ITEM_BYTES)
    }
}

pub(super) fn check_item_count(count: usize) -> Result<(), Error> {
    if count > MAX_OUTPUT_ITEMS {
        return Err(response_limit(
            "OpenAI Responses output exceeded its item count limit",
        ));
    }
    Ok(())
}

pub(super) fn annotation(citation: &Citation) -> Result<Option<Value>, Error> {
    let Some(url) = citation.url.as_deref() else {
        return Ok(None);
    };
    if url.len() > 16 * 1024
        || citation
            .title
            .as_ref()
            .is_some_and(|title| title.len() > 16 * 1024)
    {
        return Err(response_limit(
            "OpenAI Responses annotation exceeded its field byte limit",
        ));
    }
    if !is_http_url(url) {
        return Err(protocol_violation(
            "OpenAI Responses citation URL was invalid",
        ));
    }
    if citation
        .start
        .zip(citation.end)
        .is_some_and(|(start, end)| start > end)
    {
        return Err(protocol_violation(
            "OpenAI Responses citation range was inverted",
        ));
    }
    let start = citation.start.or(citation.end).unwrap_or(0);
    Ok(Some(json!({
        "type": "url_citation", "url": url, "title": citation.title.as_deref().unwrap_or(""),
        "start_index": start, "end_index": citation.end.unwrap_or(start),
    })))
}

pub(super) fn project_output(content: &[ContentPart]) -> Result<Vec<Output>, Error> {
    let mut output = Vec::<Output>::new();
    let mut tools = BTreeSet::new();
    let mut bytes = 0;
    let mut last_text = None;
    let mut leading_annotations = Vec::new();
    for part in content {
        let item = match part {
            ContentPart::ProviderOpaque(_) => continue,
            ContentPart::Text { text } => {
                charge_bytes(bytes, text.len(), MAX_OUTPUT_BYTES)?;
                last_text = Some(output.len());
                Output::Text {
                    text: text.clone(),
                    annotations: std::mem::take(&mut leading_annotations),
                }
            }
            ContentPart::Reasoning { text } => {
                charge_bytes(bytes, text.len(), MAX_OUTPUT_BYTES)?;
                Output::Reasoning(text.clone())
            }
            ContentPart::Refusal { reason } => {
                let reason = reason.as_deref().unwrap_or("");
                charge_bytes(bytes, reason.len(), MAX_OUTPUT_BYTES)?;
                Output::Refusal(reason.to_owned())
            }
            ContentPart::ToolCall(call) => {
                if !tools.insert(call.id()) {
                    return Err(protocol_violation(
                        "OpenAI Responses output contained a duplicate function call ID",
                    ));
                }
                if tools.len() > MAX_TOOL_CALLS {
                    return Err(response_limit(
                        "OpenAI Responses output exceeded its function call limit",
                    ));
                }
                Output::Function {
                    call_id: call.id().to_owned(),
                    name: call.name().to_owned(),
                    arguments: serialize_tool_arguments(call)?,
                }
            }
            ContentPart::Citation(citation) => {
                if let Some(annotation) = annotation(citation)? {
                    bytes = charge_bytes(
                        bytes,
                        json_size(&annotation, MAX_ITEM_BYTES)?,
                        MAX_OUTPUT_BYTES,
                    )?;
                    if let Some(Output::Text { annotations, .. }) =
                        last_text.and_then(|index| output.get_mut(index))
                    {
                        annotations.push(annotation);
                    } else {
                        leading_annotations.push(annotation);
                    }
                }
                continue;
            }
            _ => {
                return Err(unsupported(
                    "canonical content has no OpenAI Responses output projection",
                ));
            }
        };
        check_item_count(output.len() + 1)?;
        bytes = charge_bytes(bytes, item.value().len(), MAX_OUTPUT_BYTES)?;
        output.push(item);
    }
    if !leading_annotations.is_empty() {
        return Err(unsupported(
            "OpenAI Responses citations require an output text item",
        ));
    }
    Ok(output)
}

pub(super) struct ResponseStatus {
    pub(super) status: &'static str,
    pub(super) incomplete_reason: Option<&'static str>,
    pub(super) error: Option<Value>,
}

impl ResponseStatus {
    pub(super) fn success(
        termination: &LanguageTermination,
        has_tool_call: bool,
    ) -> Result<Self, Error> {
        let incomplete_reason = match termination {
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens) => {
                Some("max_output_tokens")
            }
            LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter) => {
                Some("content_filter")
            }
            LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
                if !has_tool_call =>
            {
                return Err(protocol_violation(
                    "OpenAI Responses tool termination omitted its function call",
                ));
            }
            LanguageTermination::Completed(LanguageCompletionReason::Refusal) if has_tool_call => {
                return Err(protocol_violation(
                    "OpenAI Responses refusal cannot also complete a function call",
                ));
            }
            LanguageTermination::Completed(_) => None,
            _ => {
                return Err(unsupported(
                    "the incomplete outcome has no OpenAI Responses reason",
                ));
            }
        };
        Ok(if incomplete_reason.is_some() {
            Self {
                status: "incomplete",
                incomplete_reason,
                error: None,
            }
        } else {
            Self::plain("completed")
        })
    }

    pub(super) fn plain(status: &'static str) -> Self {
        Self {
            status,
            incomplete_reason: None,
            error: None,
        }
    }
}

pub(super) fn response_value(
    identity: &ResponseIdentity,
    status: &ResponseStatus,
    output: Vec<Value>,
    usage: &Usage,
) -> Value {
    let mut response = json!({
        "id": identity.id,
        "object": "response",
        "created_at": identity.created_at,
        "model": identity.model.as_str(),
        "status": status.status,
        "output": output,
        "parallel_tool_calls": true,
        "tool_choice": "auto",
        "tools": [],
        "incomplete_details": status.incomplete_reason.map(|reason| json!({"reason": reason})),
        "error": status.error,
    });
    let mut counts = Map::new();
    for (field, count) in [
        ("input_tokens", usage.input_tokens_opt()),
        ("output_tokens", usage.output_tokens_opt()),
        ("total_tokens", usage.total_tokens_opt()),
        ("orchestration_tokens", usage.orchestration_tokens.value()),
    ] {
        if let Some(count) = count {
            counts.insert(field.to_owned(), count.into());
        }
    }
    let mut input_details = Map::new();
    for (field, count) in [
        ("cached_tokens", usage.cache_read_tokens_opt()),
        ("cache_write_tokens", usage.cache_write_tokens_opt()),
    ] {
        if let Some(count) = count {
            input_details.insert(field.to_owned(), count.into());
        }
    }
    if !input_details.is_empty() {
        counts.insert(
            "input_tokens_details".to_owned(),
            Value::Object(input_details),
        );
    }
    if let Some(reasoning_tokens) = usage.reasoning_tokens_opt() {
        counts.insert(
            "output_tokens_details".to_owned(),
            json!({"reasoning_tokens": reasoning_tokens}),
        );
    }
    if !counts.is_empty() {
        response["usage"] = Value::Object(counts);
    }
    response
}

/// Encode a terminal language response as an OpenAI Responses JSON resource.
///
/// The `model` argument is the downstream wire model. Native replay items are skipped. URL
/// citations attach to the preceding text item, or the next text item if none precedes them.
/// A citation without offsets gets a point anchor at the beginning of the item.
/// Use [`super::ResponsesSseEncoder`] to project failed and cancelled call outcomes.
pub fn encode_responses_response(response: &LanguageResponse, model: &str) -> Result<Value, Error> {
    let (fallback_id, created_at) = generated_identity("resp_");
    let identity = ResponseIdentity {
        id: response
            .id()
            .map(response_id)
            .transpose()?
            .unwrap_or(fallback_id),
        model: crate::outbound::model(model)?,
        created_at,
    };
    let mut output = project_output(response.content())?;
    if matches!(
        response.termination(),
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    ) && !output.iter().any(|item| matches!(item, Output::Refusal(_)))
    {
        check_item_count(output.len() + 1)?;
        output.push(Output::Refusal(String::new()));
    }
    let status = ResponseStatus::success(
        response.termination(),
        output
            .iter()
            .any(|item| matches!(item, Output::Function { .. })),
    )?;
    let mut bytes = 0;
    let output = output
        .iter()
        .enumerate()
        .map(|(index, item)| {
            bytes = charge_bytes(bytes, item.byte_size()?, MAX_OUTPUT_BYTES)?;
            Ok(item.item(&item.id(&identity.id, index), "completed", false))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let value = response_value(&identity, &status, output, response.usage());
    json_size(&value, MAX_OUTPUT_BYTES)?;
    Ok(value)
}
