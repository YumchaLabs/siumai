use std::collections::BTreeMap;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use siumai_core::{
    ContentPart, DEFAULT_OPAQUE_ITEM_LIMIT, Error, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageResponse, LanguageTermination, ModelDescriptor,
    OpaqueProviderItem, ProviderProvenance, ToolCall, Usage, UsageValue,
};

use super::request::valid_tool_name;

pub(super) const REASONING_ITEM: &str = "bedrock-reasoning";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConverseResponse {
    output: Output,
    stop_reason: String,
    usage: Option<TokenUsage>,
    additional_model_response_fields: Option<Value>,
}

#[derive(Deserialize)]
struct Output {
    message: OutputMessage,
}

#[derive(Deserialize)]
struct OutputMessage {
    role: String,
    content: Vec<Value>,
}

pub(super) fn decode(
    descriptor: &ModelDescriptor,
    request_id: Option<String>,
    bytes: &[u8],
) -> Result<LanguageResponse, Error> {
    let wire: ConverseResponse = crate::http::decode_json(bytes)?;
    if wire.output.message.role != "assistant" {
        return Err(Error::protocol_violation(
            "Bedrock Converse output must be an assistant message",
        ));
    }
    let mut content = Vec::new();
    for block in wire.output.message.content {
        let (kind, value) = one_member(&block)?;
        match kind {
            "text" => {
                let text = value
                    .as_str()
                    .ok_or_else(|| Error::protocol_violation("invalid Bedrock text block"))?;
                content.push(ContentPart::text(text));
            }
            "toolUse" => {
                let tool: ToolUse = serde_json::from_value(value.clone()).map_err(|source| {
                    Error::protocol_violation("invalid Bedrock tool use").with_source(source)
                })?;
                content.push(ContentPart::ToolCall(tool.call()?));
            }
            "reasoningContent" => content.extend(Reasoning::parse(value)?.into_parts(descriptor)?),
            _ => {
                return Err(Error::protocol_violation(
                    "unsupported Bedrock response content block",
                ));
            }
        }
    }
    finish_response(
        descriptor,
        request_id,
        &wire.stop_reason,
        content,
        wire.usage
            .map_or_else(Usage::default, TokenUsage::into_usage),
        wire.additional_model_response_fields,
    )
}

pub(super) fn finish_response(
    descriptor: &ModelDescriptor,
    request_id: Option<String>,
    stop_reason: &str,
    content: Vec<ContentPart>,
    usage: Usage,
    additional_fields: Option<Value>,
) -> Result<LanguageResponse, Error> {
    use LanguageCompletionReason as Complete;
    use LanguageIncompleteReason as Incomplete;
    use LanguageTermination::{Completed, Incomplete as Truncated};

    let termination = match stop_reason {
        "end_turn" | "stop_sequence" => Completed(Complete::Stop),
        "tool_use" => Completed(Complete::ToolCalls),
        "max_tokens" | "model_context_window_exceeded" => Truncated(Incomplete::MaxOutputTokens),
        "content_filtered" | "guardrail_intervened" => Truncated(Incomplete::ContentFilter),
        "" => {
            return Err(Error::protocol_violation(
                "Bedrock returned an empty stop reason",
            ));
        }
        _ => Completed(Complete::Other("unrecognized-bedrock-stop-reason".into())),
    };
    let mut response = LanguageResponse::new(termination, content, usage)
        .map_err(|source| {
            Error::protocol_violation("invalid Bedrock language response").with_source(source)
        })?
        .with_model(descriptor.model().clone());
    if let Some(id) = request_id {
        response = response.with_id(id);
    }
    if let Some(fields) = additional_fields {
        response = response.with_provider_metadata(BTreeMap::from([(
            "bedrock".to_owned(),
            json!({"additionalModelResponseFields": fields}),
        )]));
    }
    Ok(response)
}

pub(super) fn one_member(value: &Value) -> Result<(&str, &Value), Error> {
    value
        .as_object()
        .filter(|members| members.len() == 1)
        .and_then(|members| members.iter().next())
        .map(|(key, value)| (key.as_str(), value))
        .ok_or_else(|| {
            Error::protocol_violation("Bedrock tagged content must contain exactly one member")
        })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolUse {
    tool_use_id: String,
    name: String,
    input: Value,
}

impl ToolUse {
    fn call(self) -> Result<ToolCall, Error> {
        tool_call(self.tool_use_id, self.name, self.input)
    }
}

pub(super) fn valid_tool_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
}

pub(super) fn tool_call(id: String, name: String, input: Value) -> Result<ToolCall, Error> {
    if !valid_tool_id(&id) || !valid_tool_name(&name) || !input.is_object() {
        return Err(Error::protocol_violation(
            "invalid Bedrock tool ID, name, or JSON input",
        ));
    }
    ToolCall::local(id, name, input).map_err(|source| {
        Error::protocol_violation("invalid Bedrock tool call").with_source(source)
    })
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Reasoning {
    ReasoningText {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    RedactedContent(String),
}

impl Reasoning {
    pub(super) fn parse(value: &Value) -> Result<Self, Error> {
        let parsed: Self = serde_json::from_value(value.clone()).map_err(|source| {
            Error::protocol_violation("invalid Bedrock reasoning content").with_source(source)
        })?;
        match &parsed {
            Self::RedactedContent(value) => {
                decode_redacted(value)?;
            }
            Self::ReasoningText {
                signature: Some(signature),
                ..
            } if signature.is_empty() => {
                return Err(Error::protocol_violation(
                    "Bedrock reasoning signature is empty",
                ));
            }
            _ => {}
        }
        Ok(parsed)
    }

    pub(super) fn is_replayable(&self) -> bool {
        !matches!(
            self,
            Self::ReasoningText {
                signature: None,
                ..
            }
        )
    }

    pub(super) fn into_parts(
        self,
        descriptor: &ModelDescriptor,
    ) -> Result<Vec<ContentPart>, Error> {
        let mut parts = Vec::new();
        if let Self::ReasoningText { text, .. } = &self {
            parts.push(ContentPart::Reasoning { text: text.clone() });
        }
        if self.is_replayable() {
            let provenance =
                ProviderProvenance::from_scope(descriptor.scope(), descriptor.model().clone())
                    .map_err(|source| {
                        Error::protocol_violation("Bedrock reasoning has no replay scope")
                            .with_source(source)
                    })?;
            let value = serde_json::to_value(self).map_err(|source| {
                Error::protocol_violation("could not retain Bedrock reasoning state")
                    .with_source(source)
            })?;
            let item =
                OpaqueProviderItem::new(provenance, REASONING_ITEM, value).map_err(|source| {
                    Error::protocol_violation("Bedrock reasoning state exceeds its bounds")
                        .with_source(source)
                })?;
            parts.push(ContentPart::ProviderOpaque(item));
        }
        Ok(parts)
    }
}

pub(super) fn decode_redacted(value: &str) -> Result<Vec<u8>, Error> {
    if value.len() > DEFAULT_OPAQUE_ITEM_LIMIT || value.is_empty() {
        return Err(Error::protocol_violation(
            "Bedrock redacted reasoning has invalid length",
        ));
    }
    STANDARD.decode(value).map_err(|source| {
        Error::protocol_violation("invalid base64 in Bedrock redacted reasoning")
            .with_source(source)
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct TokenUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    total_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    cache_write_input_tokens: Option<u64>,
}

impl TokenUsage {
    pub(super) fn into_usage(self) -> Usage {
        // AWS reports disjoint input buckets. Omitted cache counters contribute
        // nothing to the reported aggregate but remain individually unknown.
        let input = self.input_tokens.and_then(|input| {
            input
                .checked_add(self.cache_read_input_tokens.unwrap_or_default())?
                .checked_add(self.cache_write_input_tokens.unwrap_or_default())
        });
        let total = if self.input_tokens.is_some() && self.output_tokens.is_some() {
            UsageValue::from(input).checked_add(self.output_tokens.into())
        } else {
            self.total_tokens.into()
        };
        Usage::default()
            .with_input_tokens(input)
            .with_no_cache_input_tokens(self.input_tokens)
            .with_output_tokens(self.output_tokens)
            .with_total_tokens(total)
            .with_cache_read_tokens(self.cache_read_input_tokens)
            .with_cache_write_tokens(self.cache_write_input_tokens)
    }
}
