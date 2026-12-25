//! Alibaba Qwen language profiles backed by the shared OpenAI-compatible runtime.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::anthropic_compatible::{
    AnthropicCompatibleConfigError, AnthropicCompatibleProfile, MessagesCallOptions,
    MessagesRequestPolicy, MessagesRequestRequirements,
};
use crate::internal::compat_delegate::chat_and_responses_profile;
use crate::internal::language_codec::{
    apply_raw_chat_body_overlay, apply_raw_responses_body_overlay, chat_call, encode_native_tools,
    has_unverified_messages_options, invalid, option_header, parse_options,
    project_typed_reasoning, responses_call,
};
use crate::internal::support::chat_and_responses_scopes;
use crate::openai_compatible::extension::v1::{
    ChatCodecPolicy, PreparedChatCall, PreparedResponsesCall, ResponsesCodecPolicy,
};
use crate::openai_compatible::{OpenAiCompatibleConfigError, OpenAiCompatibleProfile};
use http::header::{HeaderName, HeaderValue};
use jiff::civil::Date;
use serde_json::Value;
use siumai_compat_core::support::{
    model_profile, protocol_evidence, scope as support_scope,
    verified_profile as build_verified_profile,
};
use siumai_core::{
    ApiStability, CatalogError, Error, ErrorKind, InvalidId, LanguageRequest, Message,
    ModelCatalog, ModelFamily, ModelId, ModelLifecycle, ModelOperation, PlatformId, ProfileError,
    ProfileId, ProviderId, ProviderScope, ReasoningEffort, ReplayDomain, SupportScope,
    VerificationDate, VerifiedFidelity,
};
use siumai_protocol_anthropic::messages::{
    API_MODE_ID as MESSAGES_API_MODE_ID, CacheControlWireStyle, MessagesEncodingRules,
    PROTOCOL_ID as MESSAGES_PROTOCOL_ID,
};
use siumai_protocol_openai::PromptCacheAnnotationResolver;
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsAudioInput, ChatCompletionsDialect, DialectError, MaxOutputTokensField,
    WireFieldName,
};
use siumai_protocol_openai::responses::{
    RequestEncodingOptions, ResponsesWireDialect, encode_request_with_options_and_resolver,
};
use siumai_transport::EndpointConfig;
use thiserror::Error as ThisError;

use crate::alibaba::annotations::{
    AlibabaAnnotationResolver, AlibabaContentCache, AlibabaPromptCacheResolver,
};
use crate::alibaba::models;
use crate::alibaba::options::{
    ALIBABA_SESSION_CACHE_HEADER, AlibabaChatOptions, AlibabaPromptCacheBreakpoint,
    AlibabaResponsesOptions, AlibabaResponsesTool, MAX_CHAT_CACHE_BREAKPOINTS,
};

pub const PROVIDER_ID: &str = "alibaba";
pub const PLATFORM_ID: &str = "alibaba-model-studio";
pub const LEGACY_SINGAPORE_LANGUAGE_BASE_URL: &str =
    "https://dashscope-intl.aliyuncs.com/compatible-mode/v1";
pub const LEGACY_SINGAPORE_MESSAGES_BASE_URL: &str =
    "https://dashscope-intl.aliyuncs.com/apps/anthropic";
pub const CHAT_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions";
pub const RESPONSES_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-responses";
pub const VERIFIED_ON: &str = "2026-12-07";
const RESPONSES_VERIFIED_ON: &str = "2026-12-07";
pub const MESSAGES_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/anthropic-api-messages";
pub const MESSAGES_VERIFIED_ON: &str = "2026-12-07";

pub(crate) const MESSAGES_API_VERSION: &str = "2023-06-01";

pub(crate) fn messages_profile(
    endpoint: EndpointConfig,
    verified_endpoint: bool,
    replay_domain: ReplayDomain,
) -> Result<AnthropicCompatibleProfile, AlibabaProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let platform = PlatformId::new(PLATFORM_ID)?;
    let scope = support_scope(
        provider.clone(),
        platform.clone(),
        ModelFamily::Language,
        MESSAGES_PROTOCOL_ID,
        MESSAGES_API_MODE_ID,
    )?;
    let profile = if verified_endpoint {
        let verified_at = VerificationDate::new(
            Date::strptime("%Y-%m-%d", MESSAGES_VERIFIED_ON)
                .map_err(|_| AlibabaProfileError::InvalidVerificationDate)?,
        );
        let evidence = protocol_evidence::<AlibabaProfileError>(
            MESSAGES_SOURCE,
            verified_at,
            "alibaba-anthropic-messages-2026-12",
        )?;
        let catalog = language_catalog(&scope, &evidence)?;
        let provider_profile = build_verified_profile(
            ProfileId::new("alibaba-messages")?,
            VerifiedFidelity::Compatible,
            ApiStability::Stable,
            [(scope, evidence)],
            ModelCatalog::new(catalog)?,
        )?;
        AnthropicCompatibleProfile::verified(provider_profile, endpoint, MESSAGES_API_VERSION)?
            .with_replay_domain(replay_domain)?
    } else {
        AnthropicCompatibleProfile::custom(
            ProfileId::new("alibaba-messages")?,
            provider,
            platform,
            endpoint,
            replay_domain,
            MESSAGES_API_VERSION,
        )?
    };
    Ok(profile
        .with_messages_target("v1/messages")?
        .with_annotation_resolver(Arc::new(AlibabaAnnotationResolver))
        .with_encoding_rules(
            MessagesEncodingRules::compatible_baseline()
                .with_cache_control(CacheControlWireStyle::FiveMinutesImplicit)
                .with_video_input(true),
        )
        .with_request_policy(Arc::new(AlibabaMessagesPolicy)))
}

#[derive(Debug, Clone, Copy, Default)]
struct AlibabaMessagesPolicy;

impl MessagesRequestPolicy for AlibabaMessagesPolicy {
    fn prepare(
        &self,
        _model: &ModelId,
        _request: &LanguageRequest,
        options: &mut MessagesCallOptions,
    ) -> Result<MessagesRequestRequirements, Error> {
        if options.metadata().is_some() || has_unverified_messages_options(options) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Alibaba Messages accepts only verified Alibaba request controls",
            ));
        }
        Ok(MessagesRequestRequirements::new())
    }
}

pub(crate) fn profile(
    endpoint: EndpointConfig,
    verified_endpoint: bool,
    replay_domain: ReplayDomain,
) -> Result<OpenAiCompatibleProfile, AlibabaProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let reasoning = WireFieldName::new("reasoning_content")?;
    let cache_read = WireFieldName::new("cache_read_input_tokens")?;
    let cache_write = WireFieldName::new("cache_creation_input_tokens")?;
    let dialect = ChatCompletionsDialect::generic()
        .with_video_input(true)
        .with_audio_input(ChatCompletionsAudioInput::DataUrlOrRemote)
        .with_reasoning_input_field(reasoning.clone())
        .with_reasoning_output_field(reasoning)
        .with_cache_read_tokens_field(cache_read)
        .with_cache_write_tokens_field(cache_write)
        .with_max_output_tokens_field(MaxOutputTokensField::MaxCompletionTokens);

    let profile = chat_and_responses_profile(
        provider,
        endpoint,
        replay_domain,
        dialect,
        verified_endpoint.then_some(verified_profile),
    )?;

    Ok(profile
        .with_tool_suppression(true)
        .with_chat_codec_policy(Arc::new(AlibabaChatCodecPolicy))
        .with_responses_codec_policy(Arc::new(AlibabaResponsesCodecPolicy))
        .with_responses_wire_dialect(ResponsesWireDialect::openai()))
}

fn verified_profile(
    provider: ProviderId,
) -> Result<siumai_core::ProviderProfile, AlibabaProfileError> {
    let platform = PlatformId::new(PLATFORM_ID)?;
    let (chat_scope, responses_scope) = chat_and_responses_scopes(provider, platform)?;
    let verified_at = VerificationDate::new(
        Date::strptime("%Y-%m-%d", VERIFIED_ON)
            .map_err(|_| AlibabaProfileError::InvalidVerificationDate)?,
    );
    let chat_evidence = protocol_evidence::<AlibabaProfileError>(
        CHAT_SOURCE,
        verified_at,
        "alibaba-openai-chat-2026-12",
    )?;
    let responses_evidence = protocol_evidence::<AlibabaProfileError>(
        RESPONSES_SOURCE,
        VerificationDate::new(
            Date::strptime("%Y-%m-%d", RESPONSES_VERIFIED_ON)
                .map_err(|_| AlibabaProfileError::InvalidVerificationDate)?,
        ),
        "alibaba-openai-responses-2026-12",
    )?;
    let mut catalog = language_catalog(&chat_scope, &chat_evidence)?;
    catalog.extend(language_catalog(&responses_scope, &responses_evidence)?);
    Ok(build_verified_profile(
        ProfileId::new(PROVIDER_ID)?,
        VerifiedFidelity::Compatible,
        ApiStability::Stable,
        [
            (chat_scope, chat_evidence),
            (responses_scope, responses_evidence),
        ],
        ModelCatalog::new(catalog)?,
    )?)
}

fn language_catalog(
    scope: &SupportScope,
    evidence: &siumai_core::VerificationEvidence,
) -> Result<Vec<siumai_core::ModelProfile>, AlibabaProfileError> {
    let lifecycle_evidence = protocol_evidence::<AlibabaProfileError>(
        models::MODEL_LIFECYCLE_SOURCE,
        VerificationDate::new(
            Date::strptime("%Y-%m-%d", models::MODEL_VERIFIED_ON)
                .map_err(|_| AlibabaProfileError::InvalidVerificationDate)?,
        ),
        "alibaba-model-lifecycle-2026-12",
    )?;
    let mut catalog = Vec::new();
    for model in models::CURRENT_LANGUAGE {
        catalog.push(model_profile::<AlibabaProfileError>(
            model,
            scope,
            [ModelOperation::Generate, ModelOperation::Stream],
            ModelLifecycle::Active,
            evidence.clone(),
        )?);
    }
    for (model, lifecycle) in [
        (
            models::QWEN_PLUS,
            ModelLifecycle::Deprecated { replacement: None },
        ),
        (
            models::QWEN_FLASH,
            ModelLifecycle::Deprecated { replacement: None },
        ),
        (
            models::QWEN3_MAX,
            ModelLifecycle::Retired { replacement: None },
        ),
        (
            models::QWEN_MAX,
            ModelLifecycle::Deprecated { replacement: None },
        ),
    ] {
        catalog.push(model_profile::<AlibabaProfileError>(
            model,
            scope,
            [ModelOperation::Generate, ModelOperation::Stream],
            lifecycle,
            lifecycle_evidence.clone(),
        )?);
    }
    Ok(catalog)
}

#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum AlibabaProfileError {
    #[error("invalid Alibaba identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid Alibaba model catalog: {0}")]
    Catalog(#[from] CatalogError),
    #[error("invalid Alibaba support evidence: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid Alibaba Chat dialect: {0}")]
    Dialect(#[from] DialectError),
    #[error("invalid Alibaba compatible profile: {0}")]
    Compatible(#[from] OpenAiCompatibleConfigError),
    #[error("invalid Alibaba Anthropic Messages profile: {0}")]
    MessagesCompatible(#[from] AnthropicCompatibleConfigError),
    #[error("Alibaba verification date is invalid")]
    InvalidVerificationDate,
}

#[derive(Debug)]
struct AlibabaChatCodecPolicy;

impl ChatCodecPolicy for AlibabaChatCodecPolicy {
    fn name(&self) -> &'static str {
        "alibaba-qwen-chat-2026-12"
    }

    fn prepare(
        &self,
        model: &ModelId,
        request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        let options: AlibabaChatOptions = parse_options(
            &extra,
            "Alibaba Chat options have an invalid wire shape",
            "Alibaba Chat options are invalid",
        )?;
        validate_chat_reasoning(model, &request, &options)?;
        let dialect = if options.preserve_thinking == Some(false) {
            dialect.without_reasoning_input_field()
        } else {
            dialect
        };
        let request = attach_chat_cache_annotations(request, &options.prompt_cache_breakpoints)?;
        extra.remove("prompt_cache_breakpoints");
        Ok(PreparedChatCall {
            prompt_cache_resolver: Some(Arc::new(AlibabaPromptCacheResolver)),
            ..chat_call(request, dialect, extra)
        })
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&serde_json::Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_chat_body_overlay(body, raw, &[])
    }

    fn encode_request(
        &self,
        scope: &ProviderScope,
        model: &ModelId,
        prepared: &PreparedChatCall,
        stream: bool,
    ) -> Result<Value, Error> {
        let mut body = prepared.encode(scope, model, stream)?;
        let messages = body
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Internal,
                    "Alibaba Chat encoder omitted the messages array",
                )
            })?;
        for message in messages {
            let Some(content) = message.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            for block in content {
                let Some(block) = block.as_object_mut() else {
                    continue;
                };
                if !prepared.extra.contains_key("prompt_cache_options")
                    && block.remove("prompt_cache_breakpoint").is_some()
                {
                    block.insert(
                        "cache_control".to_string(),
                        serde_json::json!({"type": "ephemeral"}),
                    );
                }
            }
        }
        Ok(body)
    }
}

#[derive(Debug)]
struct AlibabaResponsesCodecPolicy;

impl ResponsesCodecPolicy for AlibabaResponsesCodecPolicy {
    fn name(&self) -> &'static str {
        "alibaba-qwen-responses-2026-12"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedResponsesCall, Error> {
        let options: AlibabaResponsesOptions = parse_options(
            &extra,
            "Alibaba Responses options have an invalid wire shape",
            "Alibaba Responses options are invalid",
        )?;
        if options.previous_response_id.is_some() && options.conversation.is_some() {
            return Err(invalid(
                "Alibaba Responses previous_response_id and conversation are mutually exclusive",
            ));
        }
        prepare_reasoning_options(&options, &mut extra)?;
        if extra.contains_key("background") {
            return Err(invalid(
                "Alibaba Responses does not support background execution",
            ));
        }
        for field in ["enable_source", "enable_citation", "citation_format"] {
            if extra.contains_key(field) {
                return Err(invalid(
                    "Alibaba citation controls belong to the native search API",
                ));
            }
        }
        let native_tools = encode_native_tools(
            &options.native_tools,
            AlibabaResponsesTool::as_value,
            "Alibaba Responses tool options are invalid",
        )?;
        let has_web_extractor = native_tools
            .iter()
            .any(|tool| tool.get("type").and_then(Value::as_str) == Some("web_extractor"));
        if has_web_extractor
            && !native_tools
                .iter()
                .any(|tool| tool.get("type").and_then(Value::as_str) == Some("web_search"))
        {
            return Err(invalid(
                "Alibaba web_extractor requires a web_search tool in the same request",
            ));
        }
        extra.remove("native_tools");
        extra.remove("reasoning_effort");
        extra.remove("session_cache");
        let mut prepared = responses_call(request, extra, native_tools);
        if options.session_cache == Some(true) {
            prepared.headers = option_header(
                prepared.headers,
                HeaderName::from_static(ALIBABA_SESSION_CACHE_HEADER),
                HeaderValue::from_static("enable"),
                "Alibaba session-cache header is invalid",
            )?;
        }
        Ok(prepared)
    }

    fn encode_request(
        &self,
        scope: &ProviderScope,
        model: &ModelId,
        prepared: &PreparedResponsesCall,
        stream: bool,
    ) -> Result<Value, Error> {
        let mut encoding = RequestEncodingOptions::new(stream).with_extra(prepared.extra.clone());
        for tool in &prepared.native_tools {
            encoding = encoding.with_native_tool(tool.clone());
        }
        for (name, options) in &prepared.function_tools {
            encoding = encoding.with_function_tool_options(name, options.clone());
        }
        encode_request_with_options_and_resolver(
            scope,
            model,
            &prepared.request,
            &encoding,
            &AlibabaPromptCacheResolver,
        )
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&serde_json::Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_responses_body_overlay(
            body,
            raw,
            &[
                "background",
                "enable_source",
                "enable_citation",
                "citation_format",
            ],
        )
    }
}

fn validate_chat_reasoning(
    model: &ModelId,
    request: &LanguageRequest,
    options: &AlibabaChatOptions,
) -> Result<(), Error> {
    if model.as_str() == models::QWEN4_MAX
        && options
            .thinking_budget
            .is_some_and(|budget| budget > 262_144)
    {
        return Err(invalid("Qwen4 Max thinking_budget must not exceed 262144"));
    }
    if let Some(effort) = request.generation.reasoning {
        if options
            .reasoning_effort
            .is_some_and(|native| native.as_str() != effort.as_str())
            || options.thinking_budget.is_some()
        {
            return Err(invalid(
                "Alibaba portable reasoning conflicts with provider reasoning controls",
            ));
        }
        if options
            .enable_thinking
            .is_some_and(|enabled| enabled == (effort == ReasoningEffort::None))
        {
            return Err(invalid(
                "Alibaba portable reasoning conflicts with enable_thinking",
            ));
        }
    }
    Ok(())
}

fn attach_chat_cache_annotations(
    mut request: LanguageRequest,
    breakpoints: &[AlibabaPromptCacheBreakpoint],
) -> Result<LanguageRequest, Error> {
    let resolver = AlibabaPromptCacheResolver;
    for breakpoint in breakpoints {
        let part = request
            .messages
            .get_mut(breakpoint.message_index)
            .and_then(|message| message.content_mut().get_mut(breakpoint.content_index))
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "Alibaba prompt-cache breakpoint did not identify a request content node",
                )
            })?;
        if resolver
            .resolve_content(part.annotations())?
            .explicit_breakpoint()
        {
            continue;
        }
        *part = part
            .clone()
            .with_provider_annotation(&AlibabaContentCache::new())
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "Alibaba prompt-cache breakpoint conflicts with an existing annotation",
                )
                .with_source(source)
            })?;
    }
    let mut marked = 0;
    for part in request.messages.iter().flat_map(Message::content) {
        if resolver
            .resolve_content(part.annotations())?
            .explicit_breakpoint()
        {
            marked += 1;
            if marked > MAX_CHAT_CACHE_BREAKPOINTS {
                return Err(invalid(
                    "Alibaba accepts at most four explicit prompt-cache breakpoints",
                ));
            }
        }
    }
    Ok(request)
}

fn prepare_reasoning_options(
    options: &AlibabaResponsesOptions,
    extra: &mut BTreeMap<String, Value>,
) -> Result<(), Error> {
    if let Some(effort) = options.reasoning_effort {
        return project_typed_reasoning(
            extra,
            Some(effort.as_str()),
            None,
            "Alibaba reasoning_effort cannot be combined with a raw reasoning object",
        );
    }
    if let Some(reasoning) = extra.get("reasoning") {
        if !reasoning.is_object() {
            return Err(invalid("Alibaba reasoning must be an object"));
        }
        if let Some(effort) = reasoning.get("effort") {
            match effort.as_str() {
                Some("none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max") => {}
                Some(_) | None => {
                    return Err(invalid("Alibaba reasoning.effort is invalid"));
                }
            }
        }
    }
    Ok(())
}
