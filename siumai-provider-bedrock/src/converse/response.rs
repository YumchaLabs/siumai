use std::collections::{BTreeMap, BTreeSet};

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    Citation, ContentPart, DEFAULT_OPAQUE_ITEM_LIMIT, Error, ErrorKind, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageResponse, LanguageTermination, ModelDescriptor,
    OpaqueProviderItem, ProviderProvenance, ToolCall, Usage, UsageValue,
};

use super::request::valid_tool_name;

pub(super) const REASONING_ITEM: &str = "bedrock-reasoning";
const TRACE_ITEM: &str = "bedrock-converse-trace";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConverseResponse {
    output: Output,
    stop_reason: String,
    usage: Option<TokenUsage>,
    #[serde(flatten)]
    fields: ResponseFields,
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
    let termination = decode_termination(&wire.stop_reason)?;
    let mut content = Vec::new();
    let mut tool_ids = BTreeSet::new();
    for (index, block) in wire.output.message.content.into_iter().enumerate() {
        let (kind, value) = one_member(&block)?;
        if wire.stop_reason == "schema_enforcement_failed" && kind != "reasoningContent" {
            continue;
        }
        match kind {
            "text" => {
                let text = value
                    .as_str()
                    .ok_or_else(|| Error::protocol_violation("invalid Bedrock text block"))?;
                if !text.is_empty() {
                    content.push(ContentPart::text(text));
                }
            }
            "toolUse" => {
                if matches!(termination, LanguageTermination::Incomplete(_)) {
                    continue;
                }
                let tool: ToolUse = serde_json::from_value(value.clone()).map_err(|source| {
                    Error::protocol_violation("invalid Bedrock tool use").with_source(source)
                })?;
                tool.identity.validate(&mut tool_ids)?;
                content.push(ContentPart::ToolCall(tool.identity.call(tool.input)?));
            }
            "reasoningContent" => content.extend(Reasoning::parse(value)?.into_parts(descriptor)?),
            "citationsContent" => content.extend(cited_content(value, index)?),
            kind => {
                let kind = native_block_kind(kind).ok_or_else(|| {
                    Error::protocol_violation("unknown Bedrock response content block")
                })?;
                content.push(ContentPart::ProviderOpaque(opaque(
                    descriptor,
                    kind,
                    value.clone(),
                )?));
            }
        }
    }
    finish_response(
        descriptor,
        request_id,
        termination,
        content,
        wire.usage
            .map_or_else(Usage::default, TokenUsage::into_usage),
        wire.fields,
    )
}

pub(super) fn decode_termination(stop_reason: &str) -> Result<LanguageTermination, Error> {
    use LanguageCompletionReason as Complete;
    use LanguageIncompleteReason as Incomplete;
    use LanguageTermination::{Completed, Incomplete as Truncated};

    Ok(match stop_reason {
        "end_turn" | "stop_sequence" => Completed(Complete::Stop),
        "tool_use" => Completed(Complete::ToolCalls),
        "max_tokens" => Truncated(Incomplete::MaxOutputTokens),
        "model_context_window_exceeded"
        | "malformed_tool_use"
        | "malformed_model_output"
        | "schema_enforcement_failed" => Truncated(Incomplete::Other(stop_reason.to_owned())),
        "content_filtered" | "guardrail_intervened" => Truncated(Incomplete::ContentFilter),
        "" => {
            return Err(Error::protocol_violation(
                "Bedrock returned an empty stop reason",
            ));
        }
        _ => Completed(Complete::Other("unrecognized-bedrock-stop-reason".into())),
    })
}

pub(super) fn finish_response(
    descriptor: &ModelDescriptor,
    request_id: Option<String>,
    termination: LanguageTermination,
    mut content: Vec<ContentPart>,
    usage: Usage,
    fields: ResponseFields,
) -> Result<LanguageResponse, Error> {
    let provider = fields.project(descriptor, &mut content)?;
    let mut response = LanguageResponse::new(termination, content, usage)
        .map_err(|source| {
            Error::protocol_violation("invalid Bedrock language response").with_source(source)
        })?
        .with_model(descriptor.model().clone());
    if let Some(id) = request_id {
        response = response.with_id(id);
    }
    if !provider.is_empty() {
        response = response.with_provider_metadata(BTreeMap::from([(
            "bedrock".to_owned(),
            Value::Object(provider),
        )]));
    }
    Ok(response)
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ResponseFields {
    pub(super) additional_model_response_fields: Option<Value>,
    metrics: Option<Value>,
    performance_config: Option<Value>,
    service_tier: Option<Value>,
    trace: Option<Value>,
}

impl ResponseFields {
    fn project(
        self,
        descriptor: &ModelDescriptor,
        content: &mut Vec<ContentPart>,
    ) -> Result<Map<String, Value>, Error> {
        let mut metadata: Map<_, _> = [
            (
                "additionalModelResponseFields",
                self.additional_model_response_fields,
            ),
            ("metrics", self.metrics),
            ("performanceConfig", self.performance_config),
            ("serviceTier", self.service_tier),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_owned(), value?)))
        .collect();
        if let Some(trace) = self.trace {
            // Canonical JSON metadata is printed by Debug. Opaque items redact their data.
            content.push(ContentPart::ProviderOpaque(opaque(
                descriptor, TRACE_ITEM, trace,
            )?));
            metadata.insert("trace".into(), json!({"opaqueItemKind": TRACE_ITEM}));
        }
        crate::http::json_len(&metadata, DEFAULT_OPAQUE_ITEM_LIMIT).map_err(|source| {
            Error::new(
                ErrorKind::ResponseLimit,
                "Bedrock response metadata exceeds its size limit",
            )
            .with_source(source)
        })?;
        Ok(metadata)
    }
}

pub(super) fn native_block_kind(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "audio" => "bedrock-audio",
        "cachePoint" => "bedrock-cache-point",
        "document" => "bedrock-document",
        "guardContent" => "bedrock-guard-content",
        "image" => "bedrock-image",
        "searchResult" => "bedrock-search-result",
        "toolAddition" => "bedrock-tool-addition",
        "toolRemoval" => "bedrock-tool-removal",
        "toolResult" => "bedrock-tool-result",
        "video" => "bedrock-video",
        _ => return None,
    })
}

pub(super) fn opaque(
    descriptor: &ModelDescriptor,
    kind: &'static str,
    value: Value,
) -> Result<OpaqueProviderItem, Error> {
    let provenance = ProviderProvenance::from_scope(descriptor.scope(), descriptor.model().clone())
        .map_err(|source| {
            Error::protocol_violation("Bedrock native output has no replay scope")
                .with_source(source)
        })?;
    crate::http::json_len(&value, DEFAULT_OPAQUE_ITEM_LIMIT).map_err(|source| {
        Error::new(
            ErrorKind::ResponseLimit,
            "Bedrock native output exceeds its size limit",
        )
        .with_source(source)
    })?;
    OpaqueProviderItem::new(provenance, kind, value).map_err(|source| {
        Error::new(
            ErrorKind::ResponseLimit,
            "Bedrock native output exceeds its bounds",
        )
        .with_source(source)
    })
}

#[derive(Deserialize)]
struct CitedContent {
    content: Option<Vec<GeneratedText>>,
    citations: Option<Vec<CitationWire>>,
}

#[derive(Deserialize)]
struct GeneratedText {
    text: String,
}

fn cited_content(value: &Value, index: usize) -> Result<Vec<ContentPart>, Error> {
    let wire = CitedContent::deserialize(value).map_err(|source| {
        Error::protocol_violation("invalid Bedrock citations content").with_source(source)
    })?;
    let mut content: Vec<_> = wire
        .content
        .into_iter()
        .flatten()
        .filter(|value| !value.text.is_empty())
        .map(|value| ContentPart::text(value.text))
        .collect();
    for (offset, citation) in wire.citations.into_iter().flatten().enumerate() {
        content.push(ContentPart::Citation(citation.project(index, offset)?));
    }
    Ok(content)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct CitationWire {
    source: Option<String>,
    source_content: Option<Value>,
    title: Option<String>,
    location: Option<Value>,
}

impl CitationWire {
    pub(super) fn project(self, block: usize, offset: usize) -> Result<Citation, Error> {
        let location = self.location.as_ref().map(one_member).transpose()?;
        let url = location
            .filter(|(kind, _)| *kind == "web")
            .and_then(|(_, value)| value.get("url")?.as_str())
            .map(str::to_owned);
        let start = location.and_then(|(_, value)| value.get("start")?.as_u64());
        let end = location.and_then(|(_, value)| value.get("end")?.as_u64());
        let source_id = self
            .source
            .or_else(|| url.clone())
            .or_else(|| {
                let (kind, value) = location?;
                if kind == "searchResultLocation" {
                    Some(format!(
                        "search-result-{}",
                        value.get("searchResultIndex")?.as_u64()?
                    ))
                } else {
                    Some(format!(
                        "document-{}",
                        value.get("documentIndex")?.as_u64()?
                    ))
                }
            })
            .unwrap_or_else(|| format!("bedrock-citation-{block}-{offset}"));
        let mut fields = Map::new();
        if let Some(location) = self.location {
            fields.insert("location".into(), location);
        }
        if let Some(source_content) = self.source_content {
            fields.insert("sourceContent".into(), source_content);
        }
        let provider = if fields.is_empty() {
            BTreeMap::new()
        } else {
            BTreeMap::from([("bedrock".to_owned(), Value::Object(fields))])
        };
        Ok(Citation {
            source_id,
            title: self.title,
            url,
            start,
            end,
            provider,
        })
    }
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
struct ToolUse {
    #[serde(flatten)]
    identity: ToolIdentity,
    input: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ToolIdentity {
    pub(super) tool_use_id: String,
    pub(super) name: String,
    #[serde(rename = "type")]
    kind: Option<String>,
}

impl ToolIdentity {
    pub(super) fn validate(&self, seen: &mut BTreeSet<String>) -> Result<(), Error> {
        // AWS uses an absent type for client tools. Never authorize a typed tool as local.
        if self.kind.is_some() {
            return Err(Error::unsupported(
                "Bedrock server-side tool execution is unsupported",
            ));
        }
        if !valid_tool_id(&self.tool_use_id)
            || !valid_tool_name(&self.name)
            || !seen.insert(self.tool_use_id.clone())
        {
            return Err(Error::protocol_violation(
                "Bedrock returned a tool with an invalid or duplicate ID or name",
            ));
        }
        Ok(())
    }

    pub(super) fn call(self, input: Value) -> Result<ToolCall, Error> {
        if !input.is_object() {
            return Err(Error::protocol_violation("invalid Bedrock tool JSON input"));
        }
        ToolCall::local(self.tool_use_id, self.name, input).map_err(|source| {
            Error::protocol_violation("invalid Bedrock tool call").with_source(source)
        })
    }
}

pub(super) fn valid_tool_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
}

#[derive(Deserialize, Serialize)]
pub(super) enum Reasoning {
    #[serde(rename = "reasoningText")]
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    #[serde(rename = "redactedContent")]
    RedactedContent(String),
    #[serde(rename = "redactedReasoning")]
    RedactedBlock { data: String },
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
            Self::RedactedBlock { data } => {
                validate_redacted_reasoning_data(data)?;
            }
            Self::Text {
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
            Self::Text {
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
        if let Self::Text { text, .. } = &self
            && !text.is_empty()
        {
            parts.push(ContentPart::Reasoning { text: text.clone() });
        }
        if self.is_replayable() {
            let value = serde_json::to_value(self).map_err(|source| {
                Error::protocol_violation("could not retain Bedrock reasoning state")
                    .with_source(source)
            })?;
            let item = opaque(descriptor, REASONING_ITEM, value)?;
            parts.push(ContentPart::ProviderOpaque(item));
        }
        Ok(parts)
    }
}

pub(super) fn validate_redacted_reasoning_data(data: &str) -> Result<(), Error> {
    if data.is_empty()
        || data.len() > DEFAULT_OPAQUE_ITEM_LIMIT
        || data.chars().any(char::is_control)
    {
        return Err(Error::protocol_violation(
            "Bedrock redactedReasoning data is invalid",
        ));
    }
    Ok(())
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
