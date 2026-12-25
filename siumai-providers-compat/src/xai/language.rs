//! xAI language profiles and provider-owned codec policy.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::internal::compat_delegate::chat_and_responses_profile;
use crate::internal::language_codec::{
    apply_raw_chat_body_overlay, apply_raw_responses_body_overlay, chat_call, encode_native_tools,
    invalid, option_header, parse_options, project_typed_reasoning, responses_call,
};
use crate::internal::support::{chat_and_responses_scopes, language_model_profile};
use crate::openai_compatible::extension::v1::{
    ChatCodecPolicy, PreparedChatCall, PreparedResponsesCall, ResponsesCodecPolicy,
};
use crate::openai_compatible::{OpenAiCompatibleConfigError, OpenAiCompatibleProfile};
use http::header::{HeaderName, HeaderValue};
use jiff::civil::Date;
use serde_json::{Map, Value};
use siumai_compat_core::support::{protocol_evidence, verified_profile as build_verified_profile};
use siumai_core::{
    ApiStability, CatalogError, Error, InvalidId, LanguageRequest, ModelCatalog, ModelId,
    ModelLifecycle, ModelProfile, PlatformId, ProfileError, ProfileId, ProviderId, ProviderScope,
    ReplayDomain, SupportScope, VerificationDate, VerificationEvidence, VerifiedFidelity, Warning,
};
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsDialect, DialectError, WireFieldName,
};
use siumai_protocol_openai::responses::ResponsesWireDialect;
use siumai_transport::{EndpointConfig, RequestHeaders};
use thiserror::Error as ThisError;

use crate::xai::provider_options::{XaiChatOptions, XaiResponsesOptions};
use crate::xai::tools::XaiResponsesTool;

use super::models;

pub const PROVIDER_ID: &str = "xai";
pub const PLATFORM_ID: &str = "xai-public-api";
pub const DEFAULT_BASE_URL: &str = "https://api.x.ai/v1";
pub const OFFICIAL_ORIGIN: &str = "https://api.x.ai";
pub const CHAT_SOURCE: &str =
    "https://docs.grok.com/developers/rest-api-reference/inference/chat-completions";
pub const RESPONSES_SOURCE: &str =
    "https://docs.grok.com/developers/rest-api-reference/inference/responses";
pub const VERIFIED_ON: &str = "2026-12-07";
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
        Date::strptime("%Y-%m-%d", VERIFIED_ON)
            .map_err(|_| XaiProfileError::InvalidVerificationDate)?,
    );
    let models_verified_at = VerificationDate::new(
        Date::strptime("%Y-%m-%d", models::VERIFIED_ON)
            .map_err(|_| XaiProfileError::InvalidVerificationDate)?,
    );
    let chat_evidence = protocol_evidence::<XaiProfileError>(
        CHAT_SOURCE,
        verified_at,
        "xai-chat-completions-2026-12",
    )?;
    let responses_evidence = protocol_evidence::<XaiProfileError>(
        RESPONSES_SOURCE,
        verified_at,
        "xai-responses-2026-12",
    )?;
    let model_evidence = protocol_evidence::<XaiProfileError>(
        models::OFFICIAL_SOURCE,
        models_verified_at,
        "xai-model-catalog-2026-12",
    )?;
    let retirement_evidence = protocol_evidence::<XaiProfileError>(
        models::RETIREMENTS_SOURCE,
        models_verified_at,
        "xai-may-retirements-2026-12",
    )?;
    let build_evidence = protocol_evidence::<XaiProfileError>(
        models::RELEASE_NOTES_SOURCE,
        models_verified_at,
        "xai-code-model-retirement-2026-12",
    )?;
    let catalog = model_catalog(
        &chat_scope,
        &responses_scope,
        &model_evidence,
        &retirement_evidence,
        &build_evidence,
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
    model_evidence: &VerificationEvidence,
    retirement_evidence: &VerificationEvidence,
    build_evidence: &VerificationEvidence,
) -> Result<ModelCatalog, XaiProfileError> {
    let mut entries = Vec::new();
    for scope in [chat_scope, responses_scope] {
        add_model_profiles(
            &mut entries,
            models::catalog::CHAT_EXACT_IDS,
            scope,
            ModelLifecycle::Active,
            model_evidence,
        )?;
        add_model_profiles(
            &mut entries,
            models::catalog::CHAT_ROLLING_ALIASES,
            scope,
            ModelLifecycle::RollingAlias,
            model_evidence,
        )?;
        add_model_profiles(
            &mut entries,
            &[
                models::language::GROK_4_1_FAST_REASONING,
                models::language::GROK_4_1_FAST_NON_REASONING,
            ],
            scope,
            ModelLifecycle::Retired {
                replacement: Some(ModelId::new(models::language::GROK_4_3)?),
            },
            retirement_evidence,
        )?;
        add_model_profiles(
            &mut entries,
            &[models::code::GROK_CODE_FAST_1],
            scope,
            ModelLifecycle::Retired { replacement: None },
            retirement_evidence,
        )?;
        add_model_profiles(
            &mut entries,
            &[models::code::GROK_BUILD_0_1],
            scope,
            ModelLifecycle::Retired { replacement: None },
            build_evidence,
        )?;
    }
    add_model_profiles(
        &mut entries,
        &[models::language::GROK_4_20_MULTI_AGENT_0309],
        responses_scope,
        ModelLifecycle::Active,
        model_evidence,
    )?;
    add_model_profiles(
        &mut entries,
        &[models::language::GROK_4_20_MULTI_AGENT],
        responses_scope,
        ModelLifecycle::RollingAlias,
        model_evidence,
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
        "xai-chat-completions-2026-12"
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

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_chat_body_overlay(body, raw, &[])
    }
}

#[derive(Debug, Default)]
struct XaiResponsesCodecPolicy;

impl XaiResponsesCodecPolicy {
    fn prepare_typed(
        request: LanguageRequest,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedResponsesCall<XaiResponsesTool>, Error> {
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
        Ok(PreparedResponsesCall {
            request,
            extra,
            headers: RequestHeaders::new(),
            native_tools: options.native_tools,
            function_tools: BTreeMap::new(),
            warnings: Vec::new(),
        })
    }
}

impl ResponsesCodecPolicy for XaiResponsesCodecPolicy {
    fn name(&self) -> &'static str {
        "xai-responses-2026-12"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        extra: BTreeMap<String, Value>,
    ) -> Result<PreparedResponsesCall, Error> {
        let prepared = Self::prepare_typed(request, extra)?;
        let tools = encode_xai_native_tools(&prepared.native_tools)?;
        Ok(responses_call(prepared.request, prepared.extra, tools))
    }

    fn prepare_and_encode(
        &self,
        scope: &ProviderScope,
        model: &ModelId,
        request: LanguageRequest,
        extra: BTreeMap<String, Value>,
        stream: bool,
        tools_disabled: bool,
    ) -> Result<(Value, RequestHeaders, Vec<Warning>), Error> {
        let mut prepared = Self::prepare_typed(request, extra)?;
        if tools_disabled {
            prepared.suppress_tools();
        }
        let tools = encode_xai_native_tools(&prepared.native_tools)?;
        let body = prepared.encode_with_native_tools(scope, model, stream, tools)?;
        Ok((body, prepared.headers, prepared.warnings))
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_responses_body_overlay(body, raw, &[])
    }
}

fn encode_xai_native_tools(tools: &[XaiResponsesTool]) -> Result<Vec<Value>, Error> {
    encode_native_tools(
        tools,
        XaiResponsesTool::as_value,
        "xAI hosted tool could not be serialized",
    )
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
    use serde_json::json;
    use siumai_core::{
        CallOptions, ErrorKind, LanguageModel, Message, ReplayDomainId, ToolChoice, ToolSpec,
        WarningKind,
    };
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::xai::provider_options::{
        XaiChatReasoningEffort, XaiReasoningSummary, XaiResponseInclude,
        XaiResponsesReasoningEffort, XaiSearchParameters, XaiServiceTier,
    };
    use crate::xai::tools::{
        XaiFileSearchTool, XaiImageGenerationAction, XaiMcpTool, XaiResponsesTool,
        XaiWebSearchLocation, XaiWebSearchTool, XaiXSearchTool,
    };
    use crate::xai::{XaiCredential, XaiProvider};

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
        let prepared =
            XaiResponsesCodecPolicy::prepare_typed(LanguageRequest::new(Vec::new()), extra)
                .expect("prepare Responses request");
        assert_eq!(
            prepared.extra["reasoning"],
            serde_json::json!({"effort": "high", "summary": "detailed"})
        );
        assert_eq!(prepared.native_tools, vec![XaiResponsesTool::web_search()]);
    }

    #[test]
    fn chat_options_normalize_search_fields_without_model_allowlisting() {
        let options = XaiChatOptions::new()
            .with_search(XaiSearchParameters::default())
            .with_service_tier(XaiServiceTier::Priority)
            .with_safety_identifier("test-user-hash")
            .with_reasoning_effort(XaiChatReasoningEffort::XHigh)
            .with_prompt_cache_key("cache-123");
        let debug = format!("{options:?}");
        assert!(!debug.contains("test-user-hash"));
        assert!(!debug.contains("cache-123"));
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
        assert_eq!(prepared.extra["service_tier"], "priority");
        assert_eq!(prepared.extra["safety_identifier"], "test-user-hash");
        assert_eq!(prepared.extra["reasoning_effort"], "xhigh");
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

    #[tokio::test]
    async fn mcp_credentials_are_redacted_in_debug_and_preserved_on_the_wire() {
        const SECRET: &str = "xai-mcp-credential-canary";
        let url = format!("https://mcp.example.test/mcp?token={SECRET}");
        let authorization = format!("token-{SECRET}");
        let header = format!("header-{SECRET}");
        let tool = XaiMcpTool::new(&url)
            .with_authorization(&authorization)
            .with_header("X-Private-Key", &header);
        let options =
            XaiResponsesOptions::new().with_native_tool(XaiResponsesTool::mcp_with(tool.clone()));

        for debug in [
            format!("{tool:?}"),
            format!("{:?}", tool.server_url),
            format!("{options:?}"),
        ] {
            assert!(!debug.contains(SECRET));
        }

        // As with OpenAI MCP tools, Serde is the typed-options codec, so the options JSON is sensitive.
        let serialized_tool = serde_json::to_string(&tool).unwrap();
        let serialized_options = serde_json::to_string(&options).unwrap();
        let tool_json = json!({"server_url": url, "authorization": authorization,
            "headers": {"x-private-key": header}});
        let options_json: Value = serde_json::from_str(&serialized_options).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&serialized_tool).unwrap(),
            tool_json
        );
        assert_eq!(options_json["native_tools"][0]["options"], tool_json);
        assert_eq!(
            serde_json::from_str::<XaiMcpTool>(&serialized_tool).unwrap(),
            tool
        );
        assert_eq!(
            serde_json::from_str::<XaiResponsesOptions>(&serialized_options).unwrap(),
            options
        );
        let extra = serde_json::from_str(&serialized_options).unwrap();
        let mut prepared = XaiResponsesCodecPolicy::prepare_typed(
            LanguageRequest::new(vec![Message::user(SECRET)]),
            extra,
        )
        .unwrap();
        prepared.extra.insert("private".to_owned(), json!(SECRET));
        prepared.headers = RequestHeaders::new()
            .try_insert(
                HeaderName::from_static("x-private-key"),
                HeaderValue::from_static(SECRET),
            )
            .unwrap();
        prepared
            .warnings
            .push(Warning::new(WarningKind::IgnoredOption, SECRET));
        assert!(!format!("{prepared:?}").contains(SECRET));
        assert!(!format!("{:?}", prepared.native_tools).contains(SECRET));
        assert!(!prepared.extra.contains_key("native_tools"));

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp-mcp", "model": "future-grok-model", "status": "completed", "output": []
            })))
            .expect(1)
            .mount(&server)
            .await;
        let model = XaiProvider::builder(XaiCredential::unauthenticated())
            .with_local_base_url(format!("{}/v1", server.uri()))
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("xai-test").unwrap(),
            ))
            .build()
            .unwrap()
            .responses(model().to_string())
            .unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        assert!(!format!("{call:?}").contains(SECRET));
        model
            .generate(LanguageRequest::new(vec![Message::user("lookup")]), call)
            .await
            .unwrap();

        let requests = server.received_requests().await.unwrap();
        let wire: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(
            wire["tools"],
            json!([{
                "type": "mcp", "server_label": "mcp", "server_url": url,
                "authorization": authorization, "headers": {"x-private-key": header}
            }])
        );
    }

    #[test]
    fn mcp_labels_must_be_distinct_after_applying_the_default() {
        let prepare = |labels: [Option<&str>; 2]| {
            let tools = labels.into_iter().enumerate().map(|(index, label)| {
                let mut tool = XaiMcpTool::new(format!("https://mcp.example.test/server-{index}"));
                if let Some(label) = label {
                    tool = tool.with_server_label(label);
                }
                XaiResponsesTool::mcp_with(tool)
            });
            let options = XaiResponsesOptions::new().with_native_tools(tools);
            let extra = serde_json::from_value(serde_json::to_value(options).unwrap()).unwrap();
            XaiResponsesCodecPolicy::prepare_typed(LanguageRequest::new(Vec::new()), extra)
        };
        for labels in [
            [None, None],
            [None, Some("mcp")],
            [Some("docs"), Some("docs")],
        ] {
            let error = prepare(labels).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
        let prepared = prepare([None, Some("docs")]).unwrap();
        let tools = encode_xai_native_tools(&prepared.native_tools).unwrap();
        assert_eq!(tools[0]["server_label"], "mcp");
        assert_eq!(tools[1]["server_label"], "docs");
    }

    #[tokio::test]
    async fn responses_projects_hosted_tools_and_suppresses_default_and_call_tools() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp-xai",
                "model": "future-grok-model",
                "status": "completed",
                "output": [{"type": "message", "id": "msg-xai", "role": "assistant",
                    "content": [{"type": "output_text", "text": "answer", "annotations": []}]}]
            })))
            .expect(3)
            .mount(&server)
            .await;
        let defaults = XaiResponsesOptions::new()
            .with_service_tier(XaiServiceTier::Priority)
            .with_safety_identifier("test-user-hash")
            .with_include([XaiResponseInclude::FileSearchCallResults])
            .with_native_tools([
                XaiResponsesTool::web_search_with(
                    XaiWebSearchTool::new()
                        .with_allowed_domains(["example.test"])
                        .with_user_location(XaiWebSearchLocation {
                            country: Some("US".to_owned()),
                            city: Some("Seattle".to_owned()),
                            ..Default::default()
                        }),
                ),
                XaiResponsesTool::x_search_with(
                    XaiXSearchTool::new().with_allowed_x_handles(["example"]),
                ),
                XaiResponsesTool::code_execution(),
                XaiResponsesTool::file_search_with(
                    XaiFileSearchTool::new(["collection-test"]).with_max_num_results(3),
                ),
                XaiResponsesTool::mcp_with(
                    XaiMcpTool::new("https://mcp.example.test/mcp")
                        .with_authorization("test-mcp-token")
                        .with_header("X-Test-Key", "test-header-value")
                        .with_allowed_tools(["lookup"]),
                ),
                XaiResponsesTool::image_generation_with(XaiImageGenerationAction::Generate),
            ]);
        let debug = format!("{defaults:?}");
        for private in [
            "test-user-hash",
            "Seattle",
            "test-mcp-token",
            "test-header-value",
        ] {
            assert!(!debug.contains(private));
        }
        let model = XaiProvider::builder(XaiCredential::unauthenticated())
            .with_local_base_url(format!("{}/v1", server.uri()))
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("xai-test").unwrap(),
            ))
            .with_responses_defaults(defaults)
            .build()
            .unwrap()
            .responses(model().to_string())
            .unwrap();
        assert!(model.supports_tool_suppression());

        let request = LanguageRequest::new(vec![Message::user("lookup")]);
        let response = model
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("answer"));

        let request_with_tools = request
            .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()])
            .with_tool_choice(ToolChoice::Required);
        let disabled = CallOptions::default().with_tools_disabled(true);
        model
            .generate(request_with_tools.clone(), disabled.clone())
            .await
            .unwrap();
        let disabled = disabled
            .with_provider_options_for(
                &model,
                &XaiResponsesOptions::new().with_native_tool(XaiResponsesTool::x_search()),
            )
            .unwrap();
        model.generate(request_with_tools, disabled).await.unwrap();

        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["model"], "future-grok-model");
        assert_eq!(body["service_tier"], "priority");
        assert_eq!(body["safety_identifier"], "test-user-hash");
        assert_eq!(body["include"], json!(["file_search_call.results"]));
        assert_eq!(
            body["tools"],
            json!([
                {"type": "web_search", "allowed_domains": ["example.test"],
                    "user_location": {"type": "approximate", "country": "US", "city": "Seattle"}},
                {"type": "x_search", "allowed_x_handles": ["example"]},
                {"type": "code_interpreter"},
                {"type": "file_search", "vector_store_ids": ["collection-test"], "max_num_results": 3},
                {"type": "mcp", "server_url": "https://mcp.example.test/mcp", "server_label": "mcp",
                    "authorization": "test-mcp-token", "headers": {"x-test-key": "test-header-value"},
                    "allowed_tools": ["lookup"]},
                {"type": "image_generation", "action": "generate"}
            ])
        );
        for request in &requests[1..] {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            assert_eq!(body["service_tier"], "priority");
            for field in ["tools", "tool_choice", "native_tools"] {
                assert!(body.get(field).is_none(), "unexpected {field}");
            }
        }
    }
}
