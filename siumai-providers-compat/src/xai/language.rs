//! xAI language profiles and provider-owned codec policy.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::internal::compat_delegate::chat_and_responses_profile;
use crate::internal::language_codec::{
    chat_call, encode_native_tools, invalid, option_header, parse_options, project_typed_reasoning,
    responses_call,
};
use crate::internal::support::{
    chat_and_responses_scopes, language_model_profile, protocol_evidence,
    verified_profile as build_verified_profile,
};
use crate::openai_compatible::extension::v1::{
    ChatCodecPolicy, PreparedChatCall, PreparedResponsesCall, ResponsesCodecPolicy,
};
use crate::openai_compatible::{OpenAiCompatibleConfigError, OpenAiCompatibleProfile};
use chrono::NaiveDate;
use http::header::{HeaderName, HeaderValue};
use serde_json::{Map, Value};
use siumai_core::{
    ApiStability, CatalogError, Error, InvalidId, LanguageRequest, ModelCatalog, ModelId,
    ModelLifecycle, ModelProfile, PlatformId, ProfileError, ProfileId, ProviderId, ReplayDomain,
    SupportScope, VerificationDate, VerificationEvidence, VerifiedFidelity,
};
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsDialect, DialectError, WireFieldName,
};
use siumai_protocol_openai::responses::ResponsesWireDialect;
use siumai_transport::EndpointConfig;
use thiserror::Error as ThisError;

use crate::xai::provider_options::{XaiChatOptions, XaiResponsesOptions};

use super::models;

pub const PROVIDER_ID: &str = "xai";
pub const PLATFORM_ID: &str = "xai-public-api";
pub const DEFAULT_BASE_URL: &str = "https://api.x.ai/v1";
pub const OFFICIAL_ORIGIN: &str = "https://api.x.ai";
pub const CHAT_SOURCE: &str = "https://docs.x.ai/developers/rest-api-reference/inference/chat";
pub const RESPONSES_SOURCE: &str =
    "https://docs.x.ai/developers/rest-api-reference/inference/responses";
pub const VERIFIED_ON: &str = "2026-08-06";
const XAI_CONVERSATION_ID_HEADER: HeaderName = HeaderName::from_static("x-grok-conv-id");

pub(crate) fn profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<OpenAiCompatibleProfile, XaiProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let reasoning = WireFieldName::new("reasoning_content")?;
    let dialect = ChatCompletionsDialect::generic()
        .with_reasoning_input_field(reasoning.clone())
        .with_reasoning_output_field(reasoning);

    let profile = chat_and_responses_profile(
        provider,
        endpoint,
        replay_domain,
        dialect,
        verified_endpoint.then_some(verified_profile),
    )?;

    Ok(profile
        .with_tool_suppression(true)
        .with_chat_codec_policy(Arc::new(XaiChatCodecPolicy))
        .with_responses_codec_policy(Arc::new(XaiResponsesCodecPolicy))
        .with_responses_wire_dialect(ResponsesWireDialect::compatible()))
}

fn verified_profile(provider: ProviderId) -> Result<siumai_core::ProviderProfile, XaiProfileError> {
    let platform = PlatformId::new(PLATFORM_ID)?;
    let (chat_scope, responses_scope) = chat_and_responses_scopes(provider, platform)?;
    let verified_at = VerificationDate::new(
        NaiveDate::parse_from_str(VERIFIED_ON, "%Y-%m-%d")
            .map_err(|_| XaiProfileError::InvalidVerificationDate)?,
    );
    let models_verified_at = VerificationDate::new(
        NaiveDate::parse_from_str(models::VERIFIED_ON, "%Y-%m-%d")
            .map_err(|_| XaiProfileError::InvalidVerificationDate)?,
    );
    let chat_evidence = protocol_evidence::<XaiProfileError>(
        CHAT_SOURCE,
        verified_at,
        "xai-chat-completions-2026-08",
    )?;
    let responses_evidence = protocol_evidence::<XaiProfileError>(
        RESPONSES_SOURCE,
        verified_at,
        "xai-responses-2026-08",
    )?;
    let chat_model_evidence = protocol_evidence::<XaiProfileError>(
        models::OFFICIAL_SOURCE,
        models_verified_at,
        "xai-chat-model-catalog-2026-08",
    )?;
    let responses_model_evidence = protocol_evidence::<XaiProfileError>(
        models::OFFICIAL_SOURCE,
        models_verified_at,
        "xai-responses-model-catalog-2026-08",
    )?;
    let catalog = model_catalog(
        &chat_scope,
        &responses_scope,
        &chat_model_evidence,
        &responses_model_evidence,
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

fn model_catalog(
    chat_scope: &SupportScope,
    responses_scope: &SupportScope,
    chat_evidence: &VerificationEvidence,
    responses_evidence: &VerificationEvidence,
) -> Result<ModelCatalog, XaiProfileError> {
    let mut entries = Vec::new();
    add_model_profiles(
        &mut entries,
        models::catalog::CHAT_EXACT_IDS,
        chat_scope,
        ModelLifecycle::Active,
        chat_evidence,
    )?;
    add_model_profiles(
        &mut entries,
        models::catalog::CHAT_ROLLING_ALIASES,
        chat_scope,
        ModelLifecycle::RollingAlias,
        chat_evidence,
    )?;
    add_model_profiles(
        &mut entries,
        models::catalog::RESPONSES_EXACT_IDS,
        responses_scope,
        ModelLifecycle::Active,
        responses_evidence,
    )?;
    add_model_profiles(
        &mut entries,
        models::catalog::RESPONSES_ROLLING_ALIASES,
        responses_scope,
        ModelLifecycle::RollingAlias,
        responses_evidence,
    )?;
    Ok(ModelCatalog::new(entries)?)
}

fn add_model_profiles(
    entries: &mut Vec<ModelProfile>,
    models: &[&str],
    scope: &SupportScope,
    lifecycle: ModelLifecycle,
    evidence: &VerificationEvidence,
) -> Result<(), XaiProfileError> {
    for model in models {
        entries.push(language_model_profile::<XaiProfileError>(
            model,
            scope,
            lifecycle.clone(),
            evidence.clone(),
        )?);
    }
    Ok(())
}

#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum XaiProfileError {
    #[error("invalid xAI identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid xAI support evidence: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid xAI model catalog: {0}")]
    Catalog(#[from] CatalogError),
    #[error("invalid xAI Chat dialect: {0}")]
    Dialect(#[from] DialectError),
    #[error("invalid xAI compatible profile: {0}")]
    Compatible(#[from] OpenAiCompatibleConfigError),
    #[error("xAI verification date is invalid")]
    InvalidVerificationDate,
}

#[derive(Debug, Default)]
struct XaiChatCodecPolicy;

impl ChatCodecPolicy for XaiChatCodecPolicy {
    fn name(&self) -> &'static str {
        "xai-chat-completions-2026-08"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        normalize_language_aliases(&mut extra);
        normalize_alias(&mut extra, "searchParameters", "search_parameters");
        if let Some(search) = extra.get_mut("search_parameters") {
            normalize_search_parameters(search)?;
        }
        let options: XaiChatOptions = parse_options(
            &extra,
            "xAI Chat Completions options have an invalid shape",
            "xAI provider options are invalid",
        )?;
        let mut prepared = chat_call(request, dialect, extra);
        if let Some(prompt_cache_key) = options.prompt_cache_key.as_deref() {
            let value = HeaderValue::from_str(prompt_cache_key).map_err(|source| {
                invalid("xAI prompt cache key is not a valid HTTP header value").with_source(source)
            })?;
            prepared.headers = option_header(
                prepared.headers,
                XAI_CONVERSATION_ID_HEADER,
                value,
                "xAI prompt cache header could not be constructed",
            )?;
        }
        prepared.extra.remove("prompt_cache_key");
        if options.top_logprobs.is_some() {
            prepared
                .extra
                .insert("logprobs".to_string(), Value::Bool(true));
        }
        Ok(prepared)
    }
}

#[derive(Debug, Default)]
struct XaiResponsesCodecPolicy;

impl ResponsesCodecPolicy for XaiResponsesCodecPolicy {
    fn name(&self) -> &'static str {
        "xai-responses-2026-08"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedResponsesCall, Error> {
        normalize_language_aliases(&mut extra);
        normalize_alias(&mut extra, "reasoningSummary", "reasoning_summary");
        normalize_alias(&mut extra, "previousResponseId", "previous_response_id");
        let options: XaiResponsesOptions = parse_options(
            &extra,
            "xAI Responses options have an invalid shape",
            "xAI provider options are invalid",
        )?;

        project_typed_reasoning(
            &mut extra,
            options
                .reasoning_effort
                .as_ref()
                .map(|effort| effort.as_str()),
            options
                .reasoning_summary
                .as_ref()
                .map(|summary| summary.as_str()),
            "xAI typed reasoning options cannot be combined with a raw reasoning object",
        )?;
        if options.top_logprobs.is_some() {
            extra.insert("logprobs".to_string(), Value::Bool(true));
        }
        for field in ["reasoning_effort", "reasoning_summary", "native_tools"] {
            extra.remove(field);
        }
        let native_tools = encode_native_tools(
            &options.native_tools,
            crate::xai::tools::XaiResponsesTool::as_value,
            "xAI hosted tool could not be serialized",
        )?;
        Ok(responses_call(request, extra, native_tools))
    }
}

fn normalize_language_aliases(extra: &mut BTreeMap<String, Value>) {
    for (alias, wire) in [
        ("reasoningEffort", "reasoning_effort"),
        ("topLogprobs", "top_logprobs"),
        ("parallelToolCalls", "parallel_tool_calls"),
        ("promptCacheKey", "prompt_cache_key"),
    ] {
        normalize_alias(extra, alias, wire);
    }
}

fn normalize_alias(extra: &mut BTreeMap<String, Value>, alias: &str, wire: &str) {
    if let Some(value) = extra.remove(alias) {
        extra.entry(wire.to_string()).or_insert(value);
    }
}

fn normalize_search_parameters(value: &mut Value) -> Result<(), Error> {
    let object = value
        .as_object_mut()
        .ok_or_else(|| invalid("xAI search_parameters must be an object"))?;
    for (alias, wire) in [
        ("returnCitations", "return_citations"),
        ("maxSearchResults", "max_search_results"),
        ("fromDate", "from_date"),
        ("toDate", "to_date"),
    ] {
        normalize_map_alias(object, alias, wire);
    }
    if let Some(sources) = object.get_mut("sources").and_then(Value::as_array_mut) {
        for source in sources {
            let source = source
                .as_object_mut()
                .ok_or_else(|| invalid("xAI search source must be an object"))?;
            for (alias, wire) in [
                ("allowedWebsites", "allowed_websites"),
                ("excludedWebsites", "excluded_websites"),
                ("safeSearch", "safe_search"),
                ("excludedXHandles", "excluded_x_handles"),
                ("includedXHandles", "included_x_handles"),
                ("postFavoriteCount", "post_favorite_count"),
                ("postViewCount", "post_view_count"),
            ] {
                normalize_map_alias(source, alias, wire);
            }
        }
    }
    Ok(())
}

fn normalize_map_alias(object: &mut Map<String, Value>, alias: &str, wire: &str) {
    if let Some(value) = object.remove(alias) {
        object.entry(wire.to_string()).or_insert(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xai::provider_options::{
        XaiReasoningSummary, XaiResponsesReasoningEffort, XaiSearchParameters,
    };
    use crate::xai::tools::XaiResponsesTool;

    fn model() -> ModelId {
        ModelId::new("future-grok-model").expect("valid future model id")
    }

    #[test]
    fn responses_options_become_native_reasoning_and_hosted_tools() {
        let options = XaiResponsesOptions::new()
            .with_reasoning_effort(XaiResponsesReasoningEffort::High)
            .with_reasoning_summary(XaiReasoningSummary::Detailed)
            .with_native_tool(XaiResponsesTool::web_search());
        let extra = serde_json::to_value(options)
            .expect("serialize options")
            .as_object()
            .expect("options object")
            .clone()
            .into_iter()
            .collect();
        let prepared = XaiResponsesCodecPolicy
            .prepare(&model(), LanguageRequest::new(Vec::new()), extra)
            .expect("prepare Responses request");
        assert_eq!(
            prepared.extra["reasoning"],
            serde_json::json!({"effort": "high", "summary": "detailed"})
        );
        assert_eq!(
            prepared.native_tools,
            vec![serde_json::json!({"type": "web_search"})]
        );
    }

    #[test]
    fn chat_options_normalize_search_fields_without_model_allowlisting() {
        let options = XaiChatOptions::new()
            .with_search(XaiSearchParameters::default())
            .with_prompt_cache_key("cache-123");
        let extra = serde_json::to_value(options)
            .expect("serialize options")
            .as_object()
            .expect("options object")
            .clone()
            .into_iter()
            .collect();
        let prepared = XaiChatCodecPolicy
            .prepare(
                &model(),
                LanguageRequest::new(Vec::new()),
                ChatCompletionsDialect::generic(),
                extra,
            )
            .expect("prepare Chat request");
        assert_eq!(prepared.extra["search_parameters"], serde_json::json!({}));
        assert!(!prepared.extra.contains_key("prompt_cache_key"));
        assert_eq!(
            prepared
                .headers
                .get(&XAI_CONVERSATION_ID_HEADER)
                .expect("prompt-cache header")
                .to_str()
                .expect("ASCII prompt-cache key"),
            "cache-123"
        );
    }
}
