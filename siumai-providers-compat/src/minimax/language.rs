use std::collections::BTreeMap;
use std::sync::Arc;

use crate::anthropic_compatible::{
    AnthropicCompatibleConfigError, AnthropicCompatibleProfile, MessagesCallOptions,
    MessagesRequestPolicy, MessagesRequestProjection, MessagesRequestProjectionContext,
    MessagesRequestRequirements, ProjectedMessagesRequest,
};
use crate::internal::compat_delegate::chat_and_responses_profile;
use crate::internal::language_codec::{
    apply_raw_chat_body_overlay, apply_raw_responses_body_overlay, chat_call,
    has_extended_messages_options, invalid, media_parts, responses_call,
};
use crate::internal::support::{chat_and_responses_scopes, language_model_profile};
use crate::openai_compatible::extension::v1::{
    ChatCodecPolicy, PreparedChatCall, PreparedResponsesCall, ResponsesCodecPolicy,
};
use crate::openai_compatible::{OpenAiCompatibleConfigError, OpenAiCompatibleProfile};
use jiff::civil::Date;
use serde_json::Value;
use siumai_compat_core::support::{
    protocol_evidence, scope as support_scope, verified_profile as build_verified_profile,
};
use siumai_core::{
    ApiStability, CatalogError, Error, ErrorKind, InvalidId, LanguageRequest, MessageRole,
    ModelCatalog, ModelFamily, ModelId, ModelLifecycle, ModelProfile, PlatformId, ProfileError,
    ProfileId, ProviderId, ReasoningEffort, ReplayDomain, SupportScope, ToolChoice,
    VerificationDate, VerificationEvidence, VerifiedFidelity,
};
use siumai_protocol_anthropic::messages::{
    API_MODE_ID as MESSAGES_API_MODE_ID, CacheControlWireStyle, MessagesEncodingRules,
    OutputEffort, PROTOCOL_ID as MESSAGES_PROTOCOL_ID, TemperatureEncodingRule, ThinkingConfig,
};
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsDialect, ChatCompletionsStreamEndPolicy, DialectError, MaxOutputTokensField,
    WireFieldName,
};
use siumai_protocol_openai::responses::{
    RequestEncodingOptions, ResponsesMediaDialect, ResponsesWireDialect,
    encode_request_with_options as encode_responses_request,
};
use siumai_transport::{EndpointConfig, RequestHeaders};
use thiserror::Error as ThisError;

use crate::minimax::MinimaxAnnotationResolver;
use crate::minimax::models::{
    ALL_LANGUAGE, MINIMAX_M3, MINIMAX_M3_1_FLASH, MINIMAX_M4, MODEL_CATALOG_VERIFIED_ON,
};
use crate::minimax::options::{
    MINIMAX_MESSAGES_SERVICE_TIER_OPTION, MinimaxReasoningEffort, MinimaxResponsesReasoning,
    MinimaxThinking,
};

pub(crate) const PROVIDER_ID: &str = "minimax";
pub(crate) const PLATFORM_ID: &str = "minimax-api";
pub(crate) const MESSAGES_PROFILE_ID: &str = "minimax.messages";
pub(crate) const OPENAI_PROFILE_ID: &str = "minimax.openai-compatible";
pub(crate) const MESSAGES_BASE_URL: &str = "https://api.minimax.io/anthropic/v1/";
pub(crate) const OPENAI_BASE_URL: &str = "https://api.minimax.io/v1/";
pub(crate) const OFFICIAL_ORIGIN: &str = "https://api.minimax.io";

const MESSAGES_SOURCE: &str = "https://platform.minimax.io/docs/api-reference/text-chat-anthropic";
const CHAT_SOURCE: &str = "https://platform.minimax.io/docs/api-reference/text-chat-openai";
const RESPONSES_SOURCE: &str = "https://platform.minimax.io/docs/api-reference/responses-create";
const VERIFIED_ON: &str = "2026-12-07";
const COMPATIBLE_API_VERSION: &str = "2023-06-01";

pub(crate) fn messages_profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<AnthropicCompatibleProfile, MinimaxLanguageProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let platform = PlatformId::new(PLATFORM_ID)?;
    let profile = if verified_endpoint {
        verified_messages_profile(provider, platform, endpoint)?
            .with_replay_domain(replay_domain)?
    } else {
        AnthropicCompatibleProfile::custom(
            ProfileId::new(MESSAGES_PROFILE_ID)?,
            provider,
            platform,
            endpoint,
            replay_domain,
            COMPATIBLE_API_VERSION,
        )?
    };
    let rules = MessagesEncodingRules::compatible_baseline()
        .with_temperature(TemperatureEncodingRule::new(2.0)?)
        .with_cache_control(CacheControlWireStyle::FiveMinutesImplicit)
        .with_video_input(true);
    Ok(profile
        .with_annotation_resolver(Arc::new(MinimaxAnnotationResolver))
        .with_encoding_rules(rules)
        .with_request_policy(Arc::new(MinimaxMessagesPolicy))
        .with_request_projection(Arc::new(MinimaxMessagesProjection)))
}

pub(crate) fn openai_profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<OpenAiCompatibleProfile, MinimaxLanguageProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let reasoning_content = WireFieldName::new("reasoning_content")?;
    let reasoning_details = WireFieldName::new("reasoning_details")?;
    let dialect = ChatCompletionsDialect::generic()
        .with_video_input(true)
        .with_reasoning_input_field(reasoning_content.clone())
        .with_reasoning_output_field(reasoning_content)
        .with_max_output_tokens_field(MaxOutputTokensField::MaxCompletionTokens)
        .with_stream_usage(true)
        .with_stream_end_policy(ChatCompletionsStreamEndPolicy::DoneOrCleanEofAfterFinishReason);
    let profile = chat_and_responses_profile(
        provider,
        endpoint,
        replay_domain,
        dialect,
        verified_endpoint.then_some(verified_openai_profile),
    )?;
    Ok(profile
        .with_tool_suppression(true)
        .with_chat_codec_policy(Arc::new(MinimaxChatPolicy { reasoning_details }))
        .with_responses_codec_policy(Arc::new(MinimaxResponsesPolicy))
        .with_responses_wire_dialect(ResponsesWireDialect::openai()))
}

fn verified_messages_profile(
    provider: ProviderId,
    platform: PlatformId,
    endpoint: EndpointConfig,
) -> Result<AnthropicCompatibleProfile, MinimaxLanguageProfileError> {
    let scope = support_scope(
        provider,
        platform,
        ModelFamily::Language,
        MESSAGES_PROTOCOL_ID,
        MESSAGES_API_MODE_ID,
    )?;
    let evidence = evidence(MESSAGES_SOURCE, "minimax-messages-2026-12")?;
    let catalog = ModelCatalog::new(
        ALL_LANGUAGE
            .iter()
            .map(|model| model_profile(model, &scope, &evidence))
            .collect::<Result<Vec<_>, _>>()?,
    )?;
    let provider_profile = build_verified_profile(
        ProfileId::new(MESSAGES_PROFILE_ID)?,
        VerifiedFidelity::Compatible,
        ApiStability::Stable,
        [(scope, evidence)],
        catalog,
    )?;
    Ok(AnthropicCompatibleProfile::verified(
        provider_profile,
        endpoint,
        COMPATIBLE_API_VERSION,
    )?)
}

fn verified_openai_profile(
    provider: ProviderId,
) -> Result<siumai_core::ProviderProfile, MinimaxLanguageProfileError> {
    let platform = PlatformId::new(PLATFORM_ID)?;
    let (chat_scope, responses_scope) = chat_and_responses_scopes(provider, platform)?;
    let chat_evidence = evidence(CHAT_SOURCE, "minimax-openai-chat-2026-12")?;
    let responses_evidence = evidence(RESPONSES_SOURCE, "minimax-responses-2026-12")?;
    let mut profiles = Vec::with_capacity(ALL_LANGUAGE.len() * 2);
    for model in ALL_LANGUAGE {
        profiles.push(model_profile(model, &chat_scope, &chat_evidence)?);
        profiles.push(model_profile(model, &responses_scope, &responses_evidence)?);
    }
    Ok(build_verified_profile(
        ProfileId::new(OPENAI_PROFILE_ID)?,
        VerifiedFidelity::Compatible,
        ApiStability::Experimental,
        [
            (chat_scope, chat_evidence),
            (responses_scope, responses_evidence),
        ],
        ModelCatalog::new(profiles)?,
    )?)
}

fn evidence(
    source: &str,
    contract: &str,
) -> Result<VerificationEvidence, MinimaxLanguageProfileError> {
    evidence_on(source, VERIFIED_ON, contract)
}

fn evidence_on(
    source: &str,
    verified_on: &str,
    contract: &str,
) -> Result<VerificationEvidence, MinimaxLanguageProfileError> {
    let verified_at = VerificationDate::new(
        Date::strptime("%Y-%m-%d", verified_on)
            .map_err(MinimaxLanguageProfileError::VerificationDate)?,
    );
    protocol_evidence::<MinimaxLanguageProfileError>(source, verified_at, contract)
}

fn model_profile(
    model: &str,
    scope: &SupportScope,
    evidence: &VerificationEvidence,
) -> Result<ModelProfile, MinimaxLanguageProfileError> {
    let evidence = if matches!(model, MINIMAX_M4 | MINIMAX_M3_1_FLASH | MINIMAX_M3) {
        evidence_on(
            evidence.source().as_str(),
            MODEL_CATALOG_VERIFIED_ON,
            "minimax-current-language-models-2026-12",
        )?
    } else {
        // Older identifiers retain the evidence of their earlier protocol verification.
        let (date, contract) = match scope.api_mode().as_str() {
            "chat-completions" => ("2026-09-03", "minimax-openai-chat-2026-09"),
            "messages" => ("2026-08-06", "minimax-messages-2026-08"),
            _ => ("2026-08-06", "minimax-responses-2026-08"),
        };
        evidence_on(evidence.source().as_str(), date, contract)?
    };
    language_model_profile(model, scope, ModelLifecycle::Active, evidence)
}

#[derive(Debug, Clone, Copy)]
struct MinimaxMessagesProjection;

impl MessagesRequestProjection for MinimaxMessagesProjection {
    fn project(
        &self,
        context: &MessagesRequestProjectionContext<'_>,
        mut body: Value,
    ) -> Result<ProjectedMessagesRequest, Error> {
        let object = body.as_object_mut().ok_or_else(|| {
            Error::new(
                ErrorKind::Protocol,
                "MiniMax Messages request projection expected an object",
            )
        })?;
        if let Some(service_tier) = object.remove(MINIMAX_MESSAGES_SERVICE_TIER_OPTION) {
            validate_service_tier(&service_tier)?;
            object.insert("service_tier".to_string(), service_tier);
        }
        ProjectedMessagesRequest::new(
            context.default_target().clone(),
            body,
            RequestHeaders::new(),
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct MinimaxMessagesPolicy;

impl MessagesRequestPolicy for MinimaxMessagesPolicy {
    fn prepare(
        &self,
        model: &ModelId,
        request: &LanguageRequest,
        options: &mut MessagesCallOptions,
    ) -> Result<MessagesRequestRequirements, Error> {
        validate_common_request(request)?;
        if options.top_k().is_some() {
            return Err(unsupported("MiniMax Messages does not support top_k"));
        }
        let thinking = options.thinking();
        let effort = options.output_effort();
        if effort.is_some() && !supports_tunable_thinking(model) {
            return Err(unsupported(
                "MiniMax Messages model does not support output effort",
            ));
        }
        if matches!(thinking, Some(ThinkingConfig::Disabled)) {
            if always_thinks(model) {
                return Err(unsupported(
                    "MiniMax M4 and M3.1 Flash always enable thinking",
                ));
            }
            if effort.is_some() {
                return Err(invalid(
                    "MiniMax output effort conflicts with disabled thinking",
                ));
            }
        }
        if let Some(portable) = request.generation.reasoning {
            let consistent = match portable {
                ReasoningEffort::None => {
                    matches!(thinking, Some(ThinkingConfig::Disabled)) && effort.is_none()
                }
                _ => effort.is_some_and(|effort| {
                    matches!(
                        (portable, effort),
                        (ReasoningEffort::Low, OutputEffort::Low)
                            | (ReasoningEffort::Medium, OutputEffort::Medium)
                            | (ReasoningEffort::High, OutputEffort::High)
                            | (ReasoningEffort::XHigh, OutputEffort::XHigh)
                            | (ReasoningEffort::Max, OutputEffort::Max)
                    )
                }),
            };
            if !consistent {
                return Err(invalid(
                    "MiniMax Messages provider reasoning conflicts with portable reasoning",
                ));
            }
        }
        if options.fallbacks().is_some() {
            return Err(unsupported(
                "MiniMax Messages does not support server-side fallback chains",
            ));
        }
        if options.metadata().is_some() {
            return Err(unsupported("MiniMax Messages does not support metadata"));
        }
        for (name, value) in options.extra() {
            if name == MINIMAX_MESSAGES_SERVICE_TIER_OPTION {
                validate_service_tier(value)?;
            } else {
                return Err(unsupported(
                    "MiniMax Messages accepts only typed MiniMax request options",
                ));
            }
        }
        if options.service_tier().is_some() {
            return Err(unsupported(
                "Anthropic service-tier preferences are not MiniMax service tiers",
            ));
        }
        if has_extended_messages_options(options) {
            return Err(unsupported(
                "MiniMax Messages does not support Anthropic request controls",
            ));
        }
        validate_thinking(options.thinking())?;
        if !request.generation.stop_sequences.is_empty() {
            return Err(unsupported(
                "MiniMax Messages does not support stop_sequences",
            ));
        }
        if request.structured_output.is_some() {
            return Err(unsupported(
                "MiniMax Messages does not support structured output",
            ));
        }
        validate_tool_choice(request.tool_choice.as_ref(), true)?;
        Ok(MessagesRequestRequirements::new())
    }
}

#[derive(Debug, Clone)]
struct MinimaxChatPolicy {
    reasoning_details: WireFieldName,
}

impl ChatCodecPolicy for MinimaxChatPolicy {
    fn name(&self) -> &'static str {
        "minimax-chat-completions"
    }

    fn prepare(
        &self,
        model: &ModelId,
        mut request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        validate_common_request(&request)?;
        if request
            .generation
            .temperature
            .is_some_and(|value| value > 2.0)
        {
            return Err(invalid("MiniMax Chat temperature must be between 0 and 2"));
        }
        if request.generation.seed.is_some() || !request.generation.stop_sequences.is_empty() {
            return Err(unsupported(
                "MiniMax Chat does not support seed or stop-sequence controls",
            ));
        }
        if request.structured_output.is_some() {
            return Err(unsupported(
                "MiniMax Chat does not support structured output",
            ));
        }
        validate_tool_choice(request.tool_choice.as_ref(), false)?;
        validate_openai_extra(&extra, false)?;
        prepare_chat_reasoning(model, &mut request, &mut extra)?;
        extra.insert("reasoning_split".to_string(), Value::Bool(true));
        let dialect = dialect
            .with_replayable_reasoning_details_field(self.reasoning_details.clone())
            .map_err(|source| {
                Error::new(
                    ErrorKind::Configuration,
                    "MiniMax Chat reasoning replay dialect is invalid",
                )
                .with_source(source)
            })?;
        Ok(chat_call(request, dialect, extra))
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&serde_json::Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_chat_body_overlay(body, raw, &[])
    }
}

#[derive(Debug, Clone, Copy)]
struct MinimaxResponsesPolicy;

impl ResponsesCodecPolicy for MinimaxResponsesPolicy {
    fn name(&self) -> &'static str {
        "minimax-responses"
    }

    fn prepare(
        &self,
        model: &ModelId,
        request: LanguageRequest,
        extra: BTreeMap<String, Value>,
    ) -> Result<PreparedResponsesCall, Error> {
        validate_common_request(&request)?;
        if request
            .generation
            .temperature
            .is_some_and(|value| value > 1.0)
        {
            return Err(invalid(
                "MiniMax Responses temperature must be between 0 and 1",
            ));
        }
        if request.structured_output.is_some() {
            return Err(unsupported(
                "MiniMax Responses supports text output only, not JSON Schema",
            ));
        }
        validate_tool_choice(request.tool_choice.as_ref(), true)?;
        validate_openai_extra(&extra, true)?;
        let effort = extra
            .get("reasoning")
            .and_then(|reasoning| reasoning.get("effort"))
            .and_then(Value::as_str)
            .or_else(|| request.generation.reasoning.map(ReasoningEffort::as_str));
        if always_thinks(model) && matches!(effort, Some("none" | "minimal")) {
            return Err(unsupported(
                "MiniMax M4 and M3.1 Flash require a reasoning effort from low through max",
            ));
        }
        Ok(responses_call(request, extra, Vec::new()))
    }

    fn encode_request(
        &self,
        scope: &siumai_core::ProviderScope,
        model: &ModelId,
        prepared: &PreparedResponsesCall,
        stream: bool,
    ) -> Result<Value, Error> {
        let media = ResponsesMediaDialect::native()
            .with_video_input(true)
            .with_file_input(false);
        let options = RequestEncodingOptions::new(stream)
            .with_extra(prepared.extra.clone())
            .with_media_dialect(media);
        encode_responses_request(scope, model, &prepared.request, &options)
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&serde_json::Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_responses_body_overlay(body, raw, &[])
    }
}

pub(crate) fn encode_responses_input_token_request(
    scope: &siumai_core::ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    reasoning: Option<MinimaxResponsesReasoning>,
) -> Result<Value, Error> {
    if request.generation != siumai_core::GenerationConfig::default() {
        return Err(invalid(
            "MiniMax Responses input-token counting does not accept output-generation controls",
        ));
    }
    let mut extra = BTreeMap::new();
    if let Some(reasoning) = reasoning {
        extra.insert(
            "reasoning".to_string(),
            serde_json::to_value(reasoning).map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "MiniMax input-token reasoning options are invalid",
                )
                .with_source(source)
            })?,
        );
    }
    let policy = MinimaxResponsesPolicy;
    let prepared = policy.prepare(model, request.clone(), extra)?;
    let encoded = policy.encode_request(scope, model, &prepared, false)?;
    let Value::Object(mut body) = encoded else {
        return Err(Error::new(
            ErrorKind::Protocol,
            "MiniMax Responses request encoder returned a non-object body",
        ));
    };
    body.remove("stream");
    body.retain(|key, _| {
        matches!(
            key.as_str(),
            "model" | "input" | "instructions" | "tools" | "tool_choice" | "text" | "reasoning"
        )
    });
    Ok(Value::Object(body))
}

fn validate_common_request(request: &LanguageRequest) -> Result<(), Error> {
    let has_developer = request
        .messages
        .iter()
        .any(|message| message.role() == MessageRole::Developer);
    if has_developer {
        return Err(unsupported(
            "MiniMax language APIs do not support developer messages",
        ));
    }
    for media in media_parts(request) {
        if !media.media_type.starts_with("image/") && !media.media_type.starts_with("video/") {
            return Err(unsupported(
                "MiniMax language APIs accept image or video media input only",
            ));
        }
    }
    Ok(())
}

fn validate_thinking(thinking: Option<ThinkingConfig>) -> Result<(), Error> {
    match thinking {
        Some(ThinkingConfig::Enabled { .. }) => Err(unsupported(
            "MiniMax hosted Messages supports adaptive or disabled thinking, not enabled",
        )),
        _ => Ok(()),
    }
}

fn validate_tool_choice(choice: Option<&ToolChoice>, auto_and_none: bool) -> Result<(), Error> {
    match choice {
        None => Ok(()),
        Some(ToolChoice::Auto | ToolChoice::None) if auto_and_none => Ok(()),
        Some(_) => Err(unsupported(if auto_and_none {
            "MiniMax supports only auto or none tool choice in this API mode"
        } else {
            "MiniMax Chat Completions does not support explicit tool_choice"
        })),
    }
}

fn validate_openai_extra(extra: &BTreeMap<String, Value>, responses: bool) -> Result<(), Error> {
    for (name, value) in extra {
        match name.as_str() {
            "thinking" if !responses => {
                serde_json::from_value::<MinimaxThinking>(value.clone()).map_err(|source| {
                    invalid("invalid MiniMax thinking option").with_source(source)
                })?;
            }
            "reasoning_effort" if !responses => {
                let effort: MinimaxReasoningEffort = serde_json::from_value(value.clone())
                    .map_err(|source| {
                        invalid("invalid MiniMax reasoning_effort option").with_source(source)
                    })?;
                if effort.output_effort().is_none() {
                    return Err(invalid(
                        "MiniMax Chat reasoning_effort must be low, medium, high, xhigh, or max",
                    ));
                }
            }
            "reasoning" if responses => {
                serde_json::from_value::<MinimaxResponsesReasoning>(value.clone()).map_err(
                    |source| invalid("invalid MiniMax reasoning option").with_source(source),
                )?;
            }
            "service_tier" => validate_service_tier(value)?,
            "prompt_cache_key" if responses => validate_cache_key(value)?,
            "metadata" if responses => validate_metadata(value)?,
            _ => {
                return Err(unsupported(
                    "MiniMax accepts only typed, mode-specific provider options",
                ));
            }
        }
    }
    Ok(())
}

fn always_thinks(model: &ModelId) -> bool {
    matches!(model.as_str(), MINIMAX_M4 | MINIMAX_M3_1_FLASH)
}

fn supports_tunable_thinking(model: &ModelId) -> bool {
    always_thinks(model) || !ALL_LANGUAGE.contains(&model.as_str())
}

fn prepare_chat_reasoning(
    model: &ModelId,
    request: &mut LanguageRequest,
    extra: &mut BTreeMap<String, Value>,
) -> Result<(), Error> {
    let thinking = extra
        .get("thinking")
        .and_then(|thinking| thinking.get("type"))
        .and_then(Value::as_str);
    let native_effort = extra.get("reasoning_effort").and_then(Value::as_str);
    let portable = request.generation.reasoning;
    if let (Some(native), Some(portable)) = (native_effort, portable)
        && native != portable.as_str()
    {
        return Err(invalid(
            "MiniMax Chat provider reasoning conflicts with portable reasoning",
        ));
    }
    let disabled = thinking == Some("disabled") || portable == Some(ReasoningEffort::None);
    let effort = native_effort.or_else(|| {
        portable
            .filter(|effort| *effort != ReasoningEffort::None)
            .map(ReasoningEffort::as_str)
    });
    if disabled && always_thinks(model) {
        return Err(unsupported(
            "MiniMax M4 and M3.1 Flash always enable thinking",
        ));
    }
    if disabled && (effort.is_some() || thinking == Some("adaptive")) {
        return Err(invalid(
            "MiniMax reasoning effort conflicts with the selected thinking mode",
        ));
    }
    if let Some(effort) = effort {
        if !matches!(effort, "low" | "medium" | "high" | "xhigh" | "max") {
            return Err(unsupported(
                "MiniMax Chat reasoning effort must be low, medium, high, xhigh, or max",
            ));
        }
        if !supports_tunable_thinking(model) {
            return Err(unsupported(
                "MiniMax Chat model does not support tuning thinking depth",
            ));
        }
    }
    if portable == Some(ReasoningEffort::None) {
        request.generation.reasoning = None;
        extra.insert(
            "thinking".to_string(),
            serde_json::json!({"type": "disabled"}),
        );
    }
    Ok(())
}

fn validate_service_tier(value: &Value) -> Result<(), Error> {
    if matches!(value.as_str(), Some("standard" | "priority")) {
        Ok(())
    } else {
        Err(invalid("MiniMax service_tier must be standard or priority"))
    }
}

fn validate_cache_key(value: &Value) -> Result<(), Error> {
    if value.as_str().is_some_and(|value| !value.is_empty()) {
        Ok(())
    } else {
        Err(invalid(
            "MiniMax prompt_cache_key must be a non-empty string",
        ))
    }
}

fn validate_metadata(value: &Value) -> Result<(), Error> {
    let Some(object) = value.as_object() else {
        return Err(invalid(
            "MiniMax metadata must be a string-to-string object",
        ));
    };
    if object.values().all(Value::is_string) {
        Ok(())
    } else {
        Err(invalid("MiniMax metadata values must all be strings"))
    }
}

fn unsupported(message: &'static str) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum MinimaxLanguageProfileError {
    #[error("invalid MiniMax identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid MiniMax support evidence: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid MiniMax model catalog: {0}")]
    Catalog(#[from] CatalogError),
    #[error("invalid MiniMax Messages profile: {0}")]
    Messages(#[from] AnthropicCompatibleConfigError),
    #[error("invalid MiniMax OpenAI-compatible profile: {0}")]
    OpenAi(#[from] OpenAiCompatibleConfigError),
    #[error("invalid MiniMax Chat Completions dialect: {0}")]
    ChatDialect(#[from] DialectError),
    #[error("MiniMax OpenAI-compatible profile omitted Chat Completions mode")]
    MissingChatMode,
    #[error("invalid MiniMax verification date: {0}")]
    VerificationDate(#[source] jiff::Error),
    #[error("invalid MiniMax Messages encoding rule: {0}")]
    MessagesRule(#[from] siumai_protocol_anthropic::messages::MessagesEncodingRuleError),
}
