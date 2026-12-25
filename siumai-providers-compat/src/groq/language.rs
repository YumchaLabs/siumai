//! Groq Chat Completions and Responses profiles with provider-owned codec policy.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::internal::compat_delegate::chat_and_responses_profile;
use crate::internal::language_codec::{
    ProjectedStreamDecoder, StreamProjection, apply_raw_chat_body_overlay,
    apply_raw_responses_body_overlay, chat_call, invalid, option_header, parse_options,
    project_serialized_effort, responses_call,
};
use crate::internal::support::{chat_and_responses_scopes, language_model_profile};
use crate::openai_compatible::extension::v1::{
    ChatCodecPolicy, CompatibleStreamDecoder, PreparedChatCall, PreparedResponsesCall,
    ResponsesCodecPolicy,
};
use crate::openai_compatible::{OpenAiCompatibleConfigError, OpenAiCompatibleProfile};
use http::header::{HeaderName, HeaderValue};
use jiff::Timestamp;
use jiff::civil::Date;
use serde_json::{Map, Value};
use siumai_compat_core::support::{protocol_evidence, verified_profile as build_verified_profile};
use siumai_core::{
    ApiStability, CatalogError, Error, ErrorKind, InvalidId, LanguageRequest, LanguageResponse,
    LanguageStreamEvent, ModelCatalog, ModelId, ModelLifecycle, ModelProfile, PlatformId,
    ProfileError, ProfileId, ProviderId, ProviderScope, PublicDiagnosticText, ReplayDomain,
    StreamTerminal, SupportScope, VerificationDate, VerificationEvidence, VerifiedFidelity,
};
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsDialect, ChatCompletionsStreamDecoder, DialectError, WireFieldName,
    decode_response as decode_chat_response,
};
use siumai_protocol_openai::responses::{
    OPENAI_RESPONSES_PROTOCOL, ResponsesStreamDecoder, ResponsesWireDialect,
    decode_response as decode_responses_response,
};
use siumai_transport::{EndpointConfig, ResponseHeaders};
use thiserror::Error as ThisError;

use crate::groq::models;
use crate::groq::options::{GroqLanguageOptions, GroqReasoningFormat, GroqResponsesOptions};

pub const PROVIDER_ID: &str = "groq";
pub const PLATFORM_ID: &str = "groq-cloud";
pub const DEFAULT_BASE_URL: &str = "https://api.groq.com/openai/v1";
pub const CHAT_SOURCE: &str = "https://console.groq.com/docs/openai";
pub const RESPONSES_SOURCE: &str = "https://console.groq.com/docs/responses-api";
pub const MODEL_CATALOG_SOURCE: &str = "https://console.groq.com/docs/models";
pub const DEPRECATIONS_SOURCE: &str = "https://console.groq.com/docs/deprecations";
pub const VERIFIED_ON: &str = "2026-12-07";

const BROWSER_SEARCH_MARKER: &str = "__siumai_groq_browser_search";
const CODE_EXECUTION_MARKER: &str = "__siumai_groq_code_execution";
const STRICT_JSON_SCHEMA_MARKER: &str = "__siumai_groq_strict_json_schema";

pub(crate) fn profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<OpenAiCompatibleProfile, GroqProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let dialect = groq_dialect()?;
    let profile = chat_and_responses_profile(
        provider,
        endpoint,
        replay_domain,
        dialect,
        verified_endpoint.then_some(verified_profile),
    )?;
    Ok(profile
        .with_tool_suppression(true)
        .with_chat_codec_policy(Arc::new(GroqChatCodecPolicy))
        .with_responses_codec_policy(Arc::new(GroqResponsesCodecPolicy))
        .with_responses_wire_dialect(ResponsesWireDialect::compatible()))
}

fn verified_profile(
    provider: ProviderId,
) -> Result<siumai_core::ProviderProfile, GroqProfileError> {
    let platform = PlatformId::new(PLATFORM_ID)?;
    let (chat_scope, responses_scope) = chat_and_responses_scopes(provider, platform)?;
    let verified_at = VerificationDate::new(
        Date::strptime("%Y-%m-%d", VERIFIED_ON)
            .map_err(|_| GroqProfileError::InvalidVerificationDate)?,
    );
    let chat_evidence = protocol_evidence::<GroqProfileError>(
        CHAT_SOURCE,
        verified_at,
        "groq-openai-chat-2026-12",
    )?;
    let responses_evidence = protocol_evidence::<GroqProfileError>(
        RESPONSES_SOURCE,
        verified_at,
        "groq-openai-responses-2026-12",
    )?;
    let model_evidence = protocol_evidence::<GroqProfileError>(
        MODEL_CATALOG_SOURCE,
        verified_at,
        "groq-model-catalog-2026-12",
    )?;
    let deprecation_evidence = protocol_evidence::<GroqProfileError>(
        DEPRECATIONS_SOURCE,
        verified_at,
        "groq-model-deprecations-2026-12",
    )?;
    let catalog = model_catalog(
        &chat_scope,
        &responses_scope,
        &model_evidence,
        &deprecation_evidence,
    )?;
    Ok(build_verified_profile(
        ProfileId::new(PROVIDER_ID)?,
        VerifiedFidelity::Compatible,
        ApiStability::Stable,
        [
            (chat_scope, chat_evidence),
            (responses_scope, responses_evidence),
        ],
        catalog,
    )?)
}

fn model_profile(
    model: &str,
    scope: &SupportScope,
    evidence: &VerificationEvidence,
    lifecycle: ModelLifecycle,
) -> Result<ModelProfile, GroqProfileError> {
    language_model_profile(model, scope, lifecycle, evidence.clone())
}

fn model_catalog(
    chat_scope: &SupportScope,
    responses_scope: &SupportScope,
    model_evidence: &VerificationEvidence,
    deprecation_evidence: &VerificationEvidence,
) -> Result<ModelCatalog, GroqProfileError> {
    let replacement = |model: &str| ModelId::new(model).map(Some);
    let mut entries = Vec::new();
    for scope in [chat_scope, responses_scope] {
        entries.extend([
            model_profile(
                models::language::LLAMA_3_1_8B_INSTANT,
                scope,
                deprecation_evidence,
                ModelLifecycle::Deprecated {
                    replacement: replacement(models::language::GPT_OSS_20B)?,
                },
            )?,
            model_profile(
                models::language::LLAMA_3_3_70B_VERSATILE,
                scope,
                deprecation_evidence,
                ModelLifecycle::Deprecated {
                    replacement: replacement(models::language::GPT_OSS_120B)?,
                },
            )?,
            model_profile(
                models::language::GPT_OSS_20B,
                scope,
                model_evidence,
                ModelLifecycle::Active,
            )?,
            model_profile(
                models::language::GPT_OSS_120B,
                scope,
                model_evidence,
                ModelLifecycle::Active,
            )?,
            model_profile(
                models::language::COMPOUND,
                scope,
                deprecation_evidence,
                ModelLifecycle::Retired { replacement: None },
            )?,
            model_profile(
                models::language::COMPOUND_MINI,
                scope,
                deprecation_evidence,
                ModelLifecycle::Retired { replacement: None },
            )?,
            model_profile(
                models::language::QWEN3_32B,
                scope,
                deprecation_evidence,
                ModelLifecycle::Deprecated {
                    replacement: replacement(models::language::GPT_OSS_120B)?,
                },
            )?,
            model_profile(
                models::preview::QWEN3_6_27B,
                scope,
                deprecation_evidence,
                ModelLifecycle::Deprecated { replacement: None },
            )?,
        ]);
    }
    Ok(ModelCatalog::new(entries)?)
}

fn groq_dialect() -> Result<ChatCompletionsDialect, DialectError> {
    let reasoning = WireFieldName::new("reasoning")?;
    Ok(ChatCompletionsDialect::generic()
        .with_reasoning_input_field(reasoning.clone())
        .with_reasoning_output_field(reasoning)
        .with_stream_usage(false))
}

#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum GroqProfileError {
    #[error("invalid Groq identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid Groq support evidence: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid Groq model catalog: {0}")]
    Catalog(#[from] CatalogError),
    #[error("invalid Groq Chat dialect: {0}")]
    Dialect(#[from] DialectError),
    #[error("invalid Groq compatible profile: {0}")]
    Compatible(#[from] OpenAiCompatibleConfigError),
    #[error("Groq verification date is invalid")]
    InvalidVerificationDate,
}

#[derive(Debug, Default)]
struct GroqChatCodecPolicy;

impl ChatCodecPolicy for GroqChatCodecPolicy {
    fn name(&self) -> &'static str {
        "groq-chat-2026-12"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        _dialect: ChatCompletionsDialect,
        extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        let options: GroqLanguageOptions = parse_options(
            &extra,
            "Groq language options have an invalid shape",
            "Groq language options are invalid",
        )?;
        let browser_search = options.browser_search == Some(true);
        let code_execution = options.code_execution == Some(true);
        if browser_search && request.structured_output.is_some() {
            return Err(invalid(
                "Groq browser search cannot be combined with structured output",
            ));
        }
        if options.reasoning_format == Some(GroqReasoningFormat::Raw)
            && (browser_search
                || code_execution
                || !request.tools.is_empty()
                || request.structured_output.is_some())
        {
            return Err(invalid(
                "Groq raw reasoning cannot be combined with tools or structured output",
            ));
        }
        if options.structured_outputs == Some(false) && request.structured_output.is_some() {
            return Err(invalid(
                "Groq structured_outputs=false cannot represent portable JSON Schema output",
            ));
        }

        let mut wire = language_wire_options(&options)?;
        if browser_search {
            wire.insert(BROWSER_SEARCH_MARKER.to_string(), Value::Bool(true));
        }
        if code_execution {
            wire.insert(CODE_EXECUTION_MARKER.to_string(), Value::Bool(true));
        }
        if let Some(enabled) = options.strict_json_schema {
            wire.insert(STRICT_JSON_SCHEMA_MARKER.to_string(), Value::Bool(enabled));
        }
        Ok(chat_call(
            request,
            groq_dialect().map_err(dialect_error)?,
            wire,
        ))
    }

    fn encode_request(
        &self,
        scope: &ProviderScope,
        model: &ModelId,
        prepared: &PreparedChatCall,
        stream: bool,
    ) -> Result<Value, Error> {
        let mut body = prepared.encode(scope, model, stream)?;
        let object = body.as_object_mut().ok_or_else(|| {
            Error::new(
                ErrorKind::Internal,
                "Groq Chat encoder did not produce an object",
            )
        })?;
        let strict_json_schema = take_marker(object, STRICT_JSON_SCHEMA_MARKER);
        for (marker, tool_type) in [
            (BROWSER_SEARCH_MARKER, "browser_search"),
            (CODE_EXECUTION_MARKER, "code_interpreter"),
        ] {
            if take_marker(object, marker) != Some(true) {
                continue;
            }
            let tools = object
                .entry("tools".to_string())
                .or_insert_with(|| Value::Array(Vec::new()))
                .as_array_mut()
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Internal,
                        "Groq Chat encoder produced a non-array tools field",
                    )
                })?;
            if !tools
                .iter()
                .any(|tool| tool.get("type").and_then(Value::as_str) == Some(tool_type))
            {
                tools.push(serde_json::json!({"type": tool_type}));
            }
        }
        if let Some(strict) = strict_json_schema
            && let Some(schema) = object
                .get_mut("response_format")
                .and_then(Value::as_object_mut)
                .filter(|format| format.get("type").and_then(Value::as_str) == Some("json_schema"))
                .and_then(|format| format.get_mut("json_schema"))
                .and_then(Value::as_object_mut)
        {
            schema.insert("strict".to_string(), Value::Bool(strict));
        }
        Ok(body)
    }

    fn decode_response(
        &self,
        scope: &siumai_core::ProviderScope,
        model: &ModelId,
        headers: &ResponseHeaders,
        body: &[u8],
        dialect: &ChatCompletionsDialect,
    ) -> Result<LanguageResponse, Error> {
        decode_groq_response(scope, model, Some(headers), body, dialect)
    }

    fn stream_decoder(
        &self,
        scope: siumai_core::ProviderScope,
        model: ModelId,
        dialect: ChatCompletionsDialect,
    ) -> CompatibleStreamDecoder {
        Box::new(ProjectedStreamDecoder::new(
            ChatCompletionsStreamDecoder::new(scope, model, dialect),
            GroqChatMetadata::default(),
        ))
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_chat_body_overlay(body, raw, &[])
    }
}

#[derive(Debug, Default)]
struct GroqResponsesCodecPolicy;

impl ResponsesCodecPolicy for GroqResponsesCodecPolicy {
    fn name(&self) -> &'static str {
        "groq-responses-2026-12"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedResponsesCall, Error> {
        reject_unsupported_responses_fields(&extra)?;
        let options: GroqResponsesOptions = parse_options(
            &extra,
            "Groq Responses options have an invalid shape",
            "Groq Responses options are invalid",
        )?;
        let browser_search = options.browser_search == Some(true);
        let code_execution = options.code_execution == Some(true);
        if browser_search && request.structured_output.is_some() {
            return Err(invalid(
                "Groq browser search cannot be combined with structured output",
            ));
        }

        for field in [
            "background",
            "browser_search",
            "code_execution",
            "inference_metrics",
            "remote_mcp_tools",
            "reasoning_effort",
        ] {
            extra.remove(field);
        }
        project_serialized_effort(
            &mut extra,
            options.reasoning_effort,
            "Groq reasoning effort could not be serialized",
        )?;

        let mut native_tools = Vec::new();
        if browser_search {
            native_tools.push(serde_json::json!({"type": "browser_search"}));
        }
        if code_execution {
            native_tools.push(serde_json::json!({
                "type": "code_interpreter",
                "container": {"type": "auto"}
            }));
        }
        for tool in &options.remote_mcp_tools {
            native_tools.push(tool.as_value().map_err(|source| {
                Error::new(
                    ErrorKind::Internal,
                    "Groq remote-MCP tool could not be serialized",
                )
                .with_source(source)
            })?);
        }
        let mut prepared = responses_call(request, extra, native_tools);
        if options.inference_metrics == Some(true) {
            prepared.headers = option_header(
                prepared.headers,
                HeaderName::from_static("groq-beta"),
                HeaderValue::from_static("inference-metrics"),
                "Groq inference-metrics header is invalid",
            )?;
        }
        Ok(prepared)
    }

    fn decode_response(
        &self,
        scope: &siumai_core::ProviderScope,
        model: &ModelId,
        headers: &ResponseHeaders,
        body: &[u8],
    ) -> Result<LanguageResponse, Error> {
        decode_groq_responses_response(scope, model, Some(headers), body)
    }

    fn stream_decoder(
        &self,
        scope: siumai_core::ProviderScope,
        model: ModelId,
        wire_dialect: ResponsesWireDialect,
    ) -> CompatibleStreamDecoder {
        Box::new(ProjectedStreamDecoder::new(
            ResponsesStreamDecoder::new(scope, model).with_wire_dialect(wire_dialect),
            GroqResponsesMetadata::default(),
        ))
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_responses_body_overlay(
            body,
            raw,
            &[
                "previous_response_id",
                "store",
                "truncation",
                "include",
                "safety_identifier",
                "prompt_cache_key",
                "prompt",
            ],
        )
    }
}

fn decode_groq_responses_response(
    scope: &siumai_core::ProviderScope,
    model: &ModelId,
    headers: Option<&ResponseHeaders>,
    body: &[u8],
) -> Result<LanguageResponse, Error> {
    let value = serde_json::from_slice::<Value>(body).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "Groq returned malformed Responses JSON",
        )
        .with_source(source)
    })?;
    let mut metadata = extract_responses_metadata(&value);
    add_request_id(&mut metadata, headers)?;
    decode_responses_response(body, scope, model)?
        .into_result()
        .map(|response| with_groq_responses_metadata(response, &metadata))
}

#[derive(Default)]
struct GroqResponsesMetadata(Map<String, Value>);

impl StreamProjection<ResponsesStreamDecoder> for GroqResponsesMetadata {
    fn decode_frame(
        &mut self,
        decoder: &mut ResponsesStreamDecoder,
        frame: &str,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        if let Ok(value) = serde_json::from_str::<Value>(frame) {
            self.0.extend(extract_responses_metadata(&value));
        }
        let mut events = decoder.decode(frame)?;
        self.project_events(&mut events)?;
        Ok(events)
    }

    fn project_events(&self, events: &mut [LanguageStreamEvent]) -> Result<(), Error> {
        annotate_events(events, &self.0, with_groq_responses_metadata);
        Ok(())
    }
}

fn decode_groq_response(
    scope: &siumai_core::ProviderScope,
    model: &ModelId,
    headers: Option<&ResponseHeaders>,
    body: &[u8],
    dialect: &ChatCompletionsDialect,
) -> Result<LanguageResponse, Error> {
    let mut value = serde_json::from_slice::<Value>(body).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "Groq returned malformed Chat Completions JSON",
        )
        .with_source(source)
    })?;
    let mut metadata = extract_metadata(&value);
    add_request_id(&mut metadata, headers)?;
    normalize_usage(&mut value);
    let normalized = serde_json::to_vec(&value).map_err(|source| {
        Error::new(ErrorKind::Internal, "Groq response normalization failed").with_source(source)
    })?;
    let response = decode_chat_response(scope, model, &normalized, dialect)?;
    Ok(with_groq_metadata(response, &metadata))
}

#[derive(Default)]
struct GroqChatMetadata(Map<String, Value>);

impl StreamProjection<ChatCompletionsStreamDecoder> for GroqChatMetadata {
    fn decode_frame(
        &mut self,
        decoder: &mut ChatCompletionsStreamDecoder,
        frame: &str,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let normalized;
        let frame = if frame.trim() == "[DONE]" {
            frame
        } else {
            let Ok(mut value) = serde_json::from_str::<Value>(frame) else {
                return decoder.decode(frame);
            };
            self.0.extend(extract_metadata(&value));
            normalize_usage(&mut value);
            normalized = serde_json::to_string(&value).map_err(|source| {
                Error::new(ErrorKind::Internal, "Groq stream normalization failed")
                    .with_source(source)
            })?;
            normalized.as_str()
        };
        let mut events = decoder.decode(frame)?;
        self.project_events(&mut events)?;
        Ok(events)
    }

    fn project_events(&self, events: &mut [LanguageStreamEvent]) -> Result<(), Error> {
        if !self.0.is_empty() {
            annotate_events(events, &self.0, with_groq_metadata);
        }
        Ok(())
    }
}

fn reject_unsupported_responses_fields(extra: &BTreeMap<String, Value>) -> Result<(), Error> {
    for (field, message) in [
        (
            "previous_response_id",
            "Groq Responses does not support previous_response_id",
        ),
        ("store", "Groq Responses does not support stored responses"),
        (
            "truncation",
            "Groq Responses does not support truncation control",
        ),
        (
            "include",
            "Groq Responses does not support include expansion",
        ),
        (
            "safety_identifier",
            "Groq Responses does not support safety_identifier",
        ),
        (
            "prompt_cache_key",
            "Groq Responses prompt caching is automatic and does not accept prompt_cache_key",
        ),
        ("prompt", "Groq Responses does not support prompt templates"),
    ] {
        if extra.contains_key(field) {
            return Err(Error::new(ErrorKind::Unsupported, message));
        }
    }
    Ok(())
}

fn language_wire_options(options: &GroqLanguageOptions) -> Result<BTreeMap<String, Value>, Error> {
    let mut value = serde_json::to_value(options).map_err(|source| {
        Error::new(
            ErrorKind::Internal,
            "Groq language options could not be serialized",
        )
        .with_source(source)
    })?;
    let object = value.as_object_mut().ok_or_else(|| {
        Error::new(
            ErrorKind::Internal,
            "Groq language options did not serialize to an object",
        )
    })?;
    for control in [
        "browser_search",
        "code_execution",
        "structured_outputs",
        "strict_json_schema",
    ] {
        object.remove(control);
    }
    Ok(std::mem::take(object).into_iter().collect())
}

fn take_marker(object: &mut Map<String, Value>, name: &str) -> Option<bool> {
    object.remove(name).and_then(|value| value.as_bool())
}

fn normalize_usage(value: &mut Value) {
    let x_groq_usage = value
        .get("x_groq")
        .and_then(|value| value.get("usage"))
        .cloned();
    if let Some(object) = value.as_object_mut()
        && object.get("usage").is_none_or(Value::is_null)
        && let Some(usage) = x_groq_usage
    {
        object.insert("usage".to_string(), usage);
    }
}

fn extract_metadata(value: &Value) -> Map<String, Value> {
    let mut metadata = Map::new();
    copy_string(value, "id", &mut metadata, "id");
    copy_string(value, "model", &mut metadata, "modelId");
    copy_string(value, "service_tier", &mut metadata, "serviceTier");
    copy_string(
        value,
        "system_fingerprint",
        &mut metadata,
        "systemFingerprint",
    );
    copy_timestamp(value, "created", &mut metadata);
    if let Some(x_groq) = bounded_x_groq_metadata(value.get("x_groq")) {
        metadata.insert("xGroq".to_string(), x_groq);
    }
    let choice = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|values| values.first());
    if choice
        .and_then(|choice| choice.get("logprobs"))
        .is_some_and(|value| !value.is_null())
    {
        metadata.insert("hasLogprobs".to_string(), Value::Bool(true));
    }
    let message = choice.and_then(|choice| choice.get("message"));
    if message
        .and_then(|message| message.get("executed_tools"))
        .is_some_and(|value| !value.is_null())
    {
        metadata.insert("hasExecutedTools".to_string(), Value::Bool(true));
    }
    if message
        .and_then(|message| message.get("citations"))
        .or_else(|| value.get("citations"))
        .is_some_and(|value| !value.is_null())
    {
        metadata.insert("hasCitations".to_string(), Value::Bool(true));
    }
    metadata
}

fn extract_responses_metadata(value: &Value) -> Map<String, Value> {
    let response = value
        .get("response")
        .filter(|value| value.is_object())
        .unwrap_or(value);
    let mut metadata = Map::new();
    copy_string(response, "id", &mut metadata, "id");
    copy_string(response, "model", &mut metadata, "modelId");
    copy_string(response, "status", &mut metadata, "status");
    copy_string(response, "service_tier", &mut metadata, "serviceTier");
    copy_timestamp(response, "created_at", &mut metadata);
    if let Some(value) = response.get("metadata") {
        metadata.insert("hasMetadata".to_string(), Value::Bool(!value.is_null()));
        if let Some(object) = value.as_object() {
            metadata.insert(
                "metadataFieldCount".to_string(),
                Value::from(object.len().min(64) as u64),
            );
        }
    }
    for (field, flag) in [
        ("reasoning", "hasReasoning"),
        ("incomplete_details", "hasIncompleteDetails"),
        ("error", "hasError"),
    ] {
        if response.get(field).is_some_and(|value| !value.is_null()) {
            metadata.insert(flag.to_string(), Value::Bool(true));
        }
    }
    for (source, target) in [
        ("parallel_tool_calls", "parallelToolCalls"),
        ("background", "background"),
    ] {
        if let Some(value) = response.get(source).and_then(Value::as_bool) {
            metadata.insert(target.to_string(), Value::Bool(value));
        }
    }
    if let Some(value) = response.get("max_tool_calls").and_then(Value::as_u64) {
        metadata.insert("maxToolCalls".to_string(), Value::from(value.min(4096)));
    }
    if let Some(x_groq) = bounded_x_groq_metadata(response.get("x_groq")) {
        metadata.insert("xGroq".to_string(), x_groq);
    }
    metadata
}

fn bounded_x_groq_metadata(value: Option<&Value>) -> Option<Value> {
    let usage = value
        .and_then(Value::as_object)
        .and_then(|object| object.get("usage"))
        .and_then(Value::as_object)?;
    let mut bounded = Map::new();
    for (name, value) in usage.iter().take(32) {
        if name.len() <= 64 && (value.is_u64() || value.is_i64() || value.is_f64()) {
            bounded.insert(name.clone(), value.clone());
        }
    }
    (!bounded.is_empty()).then(|| {
        Value::Object(Map::from_iter([(
            "usage".to_string(),
            Value::Object(bounded),
        )]))
    })
}

fn copy_string(
    source: &Value,
    source_name: &str,
    target: &mut Map<String, Value>,
    target_name: &str,
) {
    if let Some(value) = source
        .get(source_name)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
    {
        target.insert(target_name.to_string(), Value::String(value.to_string()));
    }
}

fn copy_timestamp(source: &Value, field: &str, target: &mut Map<String, Value>) {
    if let Some(created) = source.get(field).and_then(Value::as_i64)
        && let Ok(timestamp) = Timestamp::from_second(created)
    {
        target.insert(
            "createdAt".to_string(),
            Value::String(timestamp.to_string()),
        );
    }
}

fn add_request_id(
    metadata: &mut Map<String, Value>,
    headers: Option<&ResponseHeaders>,
) -> Result<(), Error> {
    if let Some(value) = headers.and_then(super::raw_request_id) {
        PublicDiagnosticText::new(value.clone()).map_err(|source| {
            Error::protocol_violation("Groq response contains an invalid request ID")
                .with_source(source)
        })?;
        metadata.insert("requestId".to_string(), Value::String(value));
    }
    Ok(())
}

fn with_groq_metadata(
    response: LanguageResponse,
    metadata: &Map<String, Value>,
) -> LanguageResponse {
    if metadata.is_empty() {
        return response;
    }
    let mut provider = response.provider_metadata().clone();
    let mut merged = metadata.clone();
    if let Some(Value::Object(openai)) = provider.remove("openai") {
        merge_missing(&mut merged, openai);
    }
    provider.insert("groq".to_string(), Value::Object(merged));
    response.with_provider_metadata(provider)
}

fn with_groq_responses_metadata(
    response: LanguageResponse,
    metadata: &Map<String, Value>,
) -> LanguageResponse {
    let mut provider = response.provider_metadata().clone();
    let mut merged = metadata.clone();
    if let Some(native) = provider.remove(OPENAI_RESPONSES_PROTOCOL) {
        merged.insert("responses".to_string(), native);
    }
    if let Some(Value::Object(existing)) = provider.remove("groq") {
        merge_missing(&mut merged, existing);
    }
    provider.insert("groq".to_string(), Value::Object(merged));
    response.with_provider_metadata(provider)
}

fn merge_missing(target: &mut Map<String, Value>, fallback: Map<String, Value>) {
    for (name, value) in fallback {
        target.entry(name).or_insert(value);
    }
}

fn annotate_events(
    events: &mut [LanguageStreamEvent],
    metadata: &Map<String, Value>,
    project: impl Fn(LanguageResponse, &Map<String, Value>) -> LanguageResponse,
) {
    for event in events {
        if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event {
            **response = project((**response).clone(), metadata);
        }
    }
}

fn dialect_error(source: DialectError) -> Error {
    Error::new(ErrorKind::Internal, "Groq Chat dialect is invalid").with_source(source)
}

#[cfg(test)]
mod tests {
    use siumai_core::{
        ApiModeId, CallOptions, ContentPart, LanguageModel, LanguageStreamEvent, Message,
        MessageRole, ProtocolId, ProviderOptions, ReplayDomainId,
    };
    use siumai_protocol_openai::chat_completions::{
        API_MODE_ID as CHAT_API_MODE_ID, PROTOCOL_ID as CHAT_PROTOCOL_ID,
    };
    use siumai_protocol_openai::responses::API_MODE_ID as RESPONSES_API_MODE_ID;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::groq::{
        GroqCredential, GroqLanguageResponseExt, GroqProvider, GroqReasoningEffort, GroqServiceTier,
    };

    fn request() -> LanguageRequest {
        LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")])
    }

    fn chat_scope() -> ProviderScope {
        ProviderScope::new(ProviderId::new(PROVIDER_ID).expect("provider"))
            .with_protocol(ProtocolId::new(CHAT_PROTOCOL_ID).expect("protocol"))
            .with_api_mode(ApiModeId::new(CHAT_API_MODE_ID).expect("api mode"))
            .with_replay_domain(test_replay_domain())
    }

    fn test_replay_domain() -> ReplayDomain {
        ReplayDomain::official(ReplayDomainId::new("groq-public-api").expect("replay domain"))
    }

    #[test]
    fn verified_catalog_distinguishes_known_and_future_models() {
        let endpoint = siumai_transport::EndpointConfig::official(
            DEFAULT_BASE_URL,
            siumai_transport::OfficialOrigin::new("https://api.groq.com").unwrap(),
        )
        .unwrap();
        let profile = profile(endpoint, test_replay_domain(), true).unwrap();
        let claims = profile.provider_profile().verified_claims().unwrap();
        assert_eq!(claims.len(), 2);
        let support_scope = claims[0].scope().clone();
        let responses_scope = claims
            .iter()
            .find(|claim| claim.scope().api_mode().as_str() == RESPONSES_API_MODE_ID)
            .unwrap()
            .scope()
            .clone();
        let catalog = profile.provider_profile().catalog().unwrap();

        for scope in [&support_scope, &responses_scope] {
            for model in [models::language::COMPOUND, models::language::COMPOUND_MINI] {
                assert_eq!(
                    catalog
                        .get(scope, &ModelId::new(model).unwrap())
                        .unwrap()
                        .lifecycle(),
                    &ModelLifecycle::Retired { replacement: None }
                );
            }
        }
        assert!(
            catalog
                .get(
                    &support_scope,
                    &ModelId::new(models::language::GPT_OSS_20B).unwrap()
                )
                .is_some()
        );
        assert!(
            catalog
                .get(&support_scope, &ModelId::new("future-groq-model").unwrap())
                .is_none()
        );
        assert!(
            catalog
                .get(
                    &responses_scope,
                    &ModelId::new(models::language::GPT_OSS_120B).unwrap()
                )
                .is_some()
        );
        assert!(matches!(
            catalog
                .get(
                    &support_scope,
                    &ModelId::new(models::language::LLAMA_3_3_70B_VERSATILE).unwrap()
                )
                .unwrap()
                .lifecycle(),
            ModelLifecycle::Deprecated { .. }
        ));
        assert!(matches!(
            catalog
                .get(
                    &support_scope,
                    &ModelId::new(models::language::QWEN3_32B).unwrap()
                )
                .unwrap()
                .lifecycle(),
            ModelLifecycle::Deprecated { .. }
        ));
    }

    #[tokio::test]
    async fn chat_projects_hosted_tools_and_keeps_processing_controls_when_suppressed() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id":"chat-groq", "choices":[{"index":0, "finish_reason":"stop",
                    "message":{"role":"assistant", "content":"answer"}}]
            })))
            .expect(2)
            .mount(&server)
            .await;
        let model = GroqProvider::builder(GroqCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("groq-test").unwrap(),
            ))
            .with_chat_completions_defaults(
                GroqLanguageOptions::new()
                    .with_reasoning_effort(GroqReasoningEffort::Low)
                    .with_service_tier(GroqServiceTier::OnDemand)
                    .with_browser_search(true)
                    .with_code_execution(true),
            )
            .build()
            .unwrap()
            .language(models::language::GPT_OSS_20B)
            .unwrap();
        for disabled in [false, true] {
            let response = model
                .generate(
                    request(),
                    CallOptions::default().with_tools_disabled(disabled),
                )
                .await
                .unwrap();
            assert_eq!(response.output_text().as_deref(), Some("answer"));
        }
        let requests = server.received_requests().await.unwrap();
        for (index, request) in requests.iter().enumerate() {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            assert_eq!(body["reasoning_effort"], "low");
            assert_eq!(body["service_tier"], "on_demand");
            assert!(body.get("code_execution").is_none());
            assert!(body.get("browser_search").is_none());
            if index == 0 {
                assert_eq!(
                    body["tools"],
                    serde_json::json!([{"type":"browser_search"}, {"type":"code_interpreter"}])
                );
            } else {
                assert!(body.get("tools").is_none());
            }
        }
    }

    #[test]
    fn responses_options_build_hosted_tools_reasoning_and_metrics_header() {
        let options = GroqResponsesOptions::new()
            .with_background(false)
            .with_service_tier(crate::groq::GroqResponsesServiceTier::Flex)
            .with_reasoning_effort(crate::groq::GroqReasoningEffort::Low)
            .with_browser_search(true)
            .with_code_execution(true)
            .with_remote_mcp_tool(
                crate::groq::GroqRemoteMcpTool::new("docs", "https://mcp.example.com/sse")
                    .with_header("Authorization", "Bearer secret")
                    .with_require_approval(crate::groq::GroqMcpApproval::Always),
            )
            .with_inference_metrics(true)
            .with_metadata([("trace", "test")]);
        let erased = ProviderOptions::typed(&options).unwrap();
        let extra = erased
            .value()
            .clone()
            .into_iter()
            .collect::<BTreeMap<_, _>>();
        let prepared = GroqResponsesCodecPolicy
            .prepare(
                &ModelId::new(models::language::GPT_OSS_20B).unwrap(),
                request(),
                extra,
            )
            .unwrap();

        assert!(!prepared.extra.contains_key("background"));
        assert_eq!(prepared.extra["service_tier"], "flex");
        assert_eq!(prepared.extra["reasoning"]["effort"], "low");
        assert_eq!(prepared.extra["metadata"]["trace"], "test");
        assert_eq!(
            prepared.native_tools,
            vec![
                serde_json::json!({"type":"browser_search"}),
                serde_json::json!({
                    "type":"code_interpreter",
                    "container":{"type":"auto"}
                }),
                serde_json::json!({
                    "type":"mcp",
                    "server_label":"docs",
                    "server_url":"https://mcp.example.com/sse",
                    "headers":{"Authorization":"Bearer secret"},
                    "require_approval":"always"
                }),
            ]
        );
        assert_eq!(
            prepared
                .headers
                .get(&HeaderName::from_static("groq-beta"))
                .unwrap()
                .to_str()
                .unwrap(),
            "inference-metrics"
        );
    }

    #[test]
    fn responses_reject_unsupported_stateful_fields_before_encoding() {
        let error = GroqResponsesCodecPolicy
            .prepare(
                &ModelId::new("future-groq-model").unwrap(),
                request(),
                BTreeMap::from([(
                    "previous_response_id".to_string(),
                    Value::String("resp-1".to_string()),
                )]),
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);

        let error = GroqResponsesCodecPolicy
            .prepare(
                &ModelId::new("future-groq-model").unwrap(),
                request(),
                BTreeMap::from([("background".to_string(), Value::Bool(true))]),
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn responses_decode_preserves_usage_and_rebrands_metadata() {
        let scope = siumai_core::ProviderScope::new(ProviderId::new(PROVIDER_ID).unwrap())
            .with_platform(PlatformId::new(PLATFORM_ID).unwrap())
            .with_protocol(ProtocolId::new(OPENAI_RESPONSES_PROTOCOL).unwrap())
            .with_api_mode(ApiModeId::new(RESPONSES_API_MODE_ID).unwrap())
            .with_replay_domain(test_replay_domain());
        let body = serde_json::json!({
            "id": "resp-groq-1",
            "object": "response",
            "created_at": 1_786_080_000,
            "model": models::language::GPT_OSS_20B,
            "status": "completed",
            "output": [{
                "id":"mcp-approval-1",
                "type":"mcp_approval_request",
                "server_label":"docs",
                "name":"search",
                "arguments":"{\"query\":\"siumai\"}"
            }],
            "usage": {
                "input_tokens": 4,
                "input_tokens_details": {"cached_tokens": 2},
                "output_tokens": 3,
                "output_tokens_details": {"reasoning_tokens": 1},
                "total_tokens": 7
            },
            "error": null,
            "incomplete_details": null,
            "reasoning": {"effort":"low"},
            "service_tier": "flex",
            "background": false,
            "metadata": {"trace":"test"}
        });
        let response = decode_groq_responses_response(
            &scope,
            &ModelId::new(models::language::GPT_OSS_20B).unwrap(),
            None,
            &serde_json::to_vec(&body).unwrap(),
        )
        .unwrap();

        assert_eq!(response.usage().cache_read_tokens.value(), Some(2));
        assert_eq!(response.usage().reasoning_tokens.value(), Some(1));
        assert_eq!(response.provider_metadata()["groq"]["serviceTier"], "flex");
        assert!(
            response
                .provider_metadata()
                .get(OPENAI_RESPONSES_PROTOCOL)
                .is_none()
        );
        assert_eq!(response.provider_metadata()["groq"]["hasMetadata"], true);
        assert_eq!(
            response.provider_metadata()["groq"]["metadataFieldCount"],
            1
        );
        assert!(!format!("{response:?}").contains("test"));
        let mcp = response.groq_mcp_outputs();
        assert_eq!(mcp.len(), 1);
        assert_eq!(
            mcp[0].kind(),
            crate::groq::GroqMcpOutputKind::ApprovalRequest
        );
        assert_eq!(mcp[0].item_id(), Some("mcp-approval-1"));
        assert_eq!(mcp[0].data()["server_label"], "docs");
    }

    #[test]
    fn browser_search_is_codec_owned() {
        let options = GroqLanguageOptions::new().with_browser_search(true);
        let erased = ProviderOptions::typed(&options).unwrap();
        let extra = erased
            .value()
            .clone()
            .into_iter()
            .collect::<BTreeMap<_, _>>();
        let prepared = GroqChatCodecPolicy
            .prepare(
                &ModelId::new(models::language::GPT_OSS_20B).unwrap(),
                request(),
                ChatCompletionsDialect::generic(),
                extra,
            )
            .unwrap();
        let body = GroqChatCodecPolicy
            .encode_request(
                &chat_scope(),
                &ModelId::new(models::language::GPT_OSS_20B).unwrap(),
                &prepared,
                false,
            )
            .unwrap();

        assert_eq!(
            body["tools"],
            serde_json::json!([{"type":"browser_search"}])
        );
        assert!(body.get(BROWSER_SEARCH_MARKER).is_none());
    }

    #[test]
    fn x_groq_usage_and_reasoning_are_preserved() {
        let scope = siumai_core::ProviderScope::new(ProviderId::new(PROVIDER_ID).unwrap())
            .with_protocol(ProtocolId::new(CHAT_PROTOCOL_ID).unwrap())
            .with_api_mode(ApiModeId::new(CHAT_API_MODE_ID).unwrap())
            .with_replay_domain(test_replay_domain());
        let body = serde_json::json!({
            "id": "chatcmpl-groq-1",
            "created": 1_741_392_000,
            "model": "future-groq-model",
            "choices": [{
                "index": 0,
                "message": {"role":"assistant", "content":"answer", "reasoning":"work"},
                "finish_reason": "stop",
                "logprobs": {"content": []}
            }],
            "x_groq": {"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}
        });
        let response = decode_groq_response(
            &scope,
            &ModelId::new("future-groq-model").unwrap(),
            None,
            &serde_json::to_vec(&body).unwrap(),
            &groq_dialect().unwrap(),
        )
        .unwrap();

        assert_eq!(response.usage().input_tokens.value(), Some(3));
        assert!(
            response
                .content()
                .iter()
                .any(|part| matches!(part, ContentPart::Reasoning { text } if text == "work"))
        );
        assert_eq!(
            response.provider_metadata()["groq"]["xGroq"]["usage"]["total_tokens"],
            5
        );
    }

    #[test]
    fn streamed_x_groq_usage_reaches_usage_and_terminal_metadata() {
        let scope = siumai_core::ProviderScope::new(ProviderId::new(PROVIDER_ID).unwrap())
            .with_protocol(ProtocolId::new(CHAT_PROTOCOL_ID).unwrap())
            .with_api_mode(ApiModeId::new(CHAT_API_MODE_ID).unwrap())
            .with_replay_domain(test_replay_domain());
        let mut decoder = GroqChatCodecPolicy.stream_decoder(
            scope,
            ModelId::new("future-groq-model").unwrap(),
            groq_dialect().unwrap(),
        );
        let events = decoder
            .decode(
                r#"{"id":"chat-1","model":"future-groq-model","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}],"x_groq":{"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}}"#,
            )
            .unwrap();
        assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::Usage(update) if update.usage().total_tokens.value() == Some(3))));
        let terminal = decoder.decode("[DONE]").unwrap();
        let response = terminal
            .iter()
            .find_map(|event| match event {
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    Some(response.as_ref())
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(
            response.provider_metadata()["groq"]["xGroq"]["usage"]["total_tokens"],
            3
        );
    }
}
