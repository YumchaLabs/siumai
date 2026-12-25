//! DeepSeek language profiles and bounded compatible codec policy.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::anthropic_compatible::{
    AnthropicCompatibleConfigError, AnthropicCompatibleProfile, MessagesCallOptions,
    MessagesRequestPolicy, MessagesRequestRequirements,
};
use crate::internal::compat_delegate::chat_and_responses_profile;
use crate::internal::language_codec::{
    AssistantPrefill, ProjectedStreamDecoder, StreamProjection, apply_raw_chat_body_overlay,
    apply_raw_responses_body_overlay, chat_call, has_unverified_messages_options, invalid,
    media_parts, parse_options, project_serialized_effort, rejected, responses_call,
};
use crate::internal::support::{chat_and_responses_scopes, language_model_profile};
use crate::openai_compatible::extension::v1::{
    ChatCodecPolicy, CompatibleStreamDecoder, PreparedChatCall, PreparedResponsesCall,
    ResponsesCodecPolicy,
};
use crate::openai_compatible::{OpenAiCompatibleConfigError, OpenAiCompatibleProfile};
use jiff::civil::Date;
use serde_json::{Map, Value};
use siumai_compat_core::support::{
    protocol_evidence, scope as support_scope, verified_profile as build_verified_profile,
};
use siumai_core::{
    ApiStability, CatalogError, Error, ErrorKind, InvalidId, LanguageRequest, LanguageResponse,
    LanguageStreamEvent, ModelCatalog, ModelFamily, ModelId, ModelLifecycle, ModelProfile,
    OfficialSource, PartialLanguageOutput, PlatformId, ProfileError, ProfileId, ProtocolContractId,
    ProviderId, ProviderScope, ReasoningEffort, ReplayDomain, StreamTerminal, SupportScope, Usage,
    UsageUpdate, UsageValue, VerificationDate, VerificationEvidence, VerifiedFidelity, Warning,
};
use siumai_protocol_anthropic::messages::{
    API_MODE_ID as MESSAGES_API_MODE_ID, MessagesEncodingRuleError, MessagesEncodingRules,
    OutputEffort, PROTOCOL_ID as MESSAGES_PROTOCOL_ID, TemperatureEncodingRule, ThinkingConfig,
};
use siumai_protocol_openai::chat_completions::{
    API_MODE_ID as CHAT_API_MODE_ID, ChatCompletionsDialect, ChatCompletionsStreamDecoder,
    DialectError, PROTOCOL_ID as CHAT_PROTOCOL_ID, WireFieldName,
    decode_response as decode_chat_response,
};
use siumai_protocol_openai::responses::ResponsesWireDialect;
use siumai_transport::{EndpointConfig, ResponseHeaders};
use thiserror::Error as ThisError;

use crate::deepseek::annotations::DeepSeekAssistantPrefix;
use crate::deepseek::models::{
    DEEPSEEK_CHAT, DEEPSEEK_FLASH, DEEPSEEK_REASONER, DEEPSEEK_V4_FLASH,
    DEEPSEEK_V4_FLASH_VISION_EXP, DEEPSEEK_V4_PRO, LEGACY_MODEL_RETIREMENT_SOURCE,
    MODEL_CATALOG_SOURCE, MODEL_CATALOG_VERIFIED_ON, MODEL_LIFECYCLE_VERIFIED_ON,
};
use crate::deepseek::options::{
    DeepSeekChatOptions, DeepSeekReasoningEffort, DeepSeekResponsesOptions,
};

pub(crate) const PROVIDER_ID: &str = "deepseek";
pub(crate) const PLATFORM_ID: &str = "deepseek-api";
pub(crate) const BETA_PLATFORM_ID: &str = "deepseek-beta-api";
pub(crate) const DEFAULT_BASE_URL: &str = "https://api.deepseek.com/v1";
pub(crate) const BETA_BASE_URL: &str = "https://api.deepseek.com/beta";
pub(crate) const MESSAGES_BASE_URL: &str = "https://api.deepseek.com/anthropic";
pub(crate) const CHAT_SOURCE: &str = "https://api-docs.deepseek.com/api/create-chat-completion";
pub(crate) const RESPONSES_SOURCE: &str = "https://api-docs.deepseek.com/guides/responses_api";
pub(crate) const BETA_SOURCE: &str = "https://api-docs.deepseek.com/guides/tool_calls";
pub(crate) const MESSAGES_SOURCE: &str = "https://api-docs.deepseek.com/guides/anthropic_api";
pub(crate) const CHAT_VERIFIED_ON: &str = "2026-08-05";
pub(crate) const RESPONSES_VERIFIED_ON: &str = "2026-08-14";
pub(crate) const MESSAGES_VERIFIED_ON: &str = "2026-08-08";
pub(crate) const MESSAGES_API_VERSION: &str = "2023-06-01";

pub(crate) fn messages_profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<AnthropicCompatibleProfile, DeepSeekProfileError> {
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
                .map_err(|_| DeepSeekProfileError::InvalidVerificationDate)?,
        );
        let evidence = protocol_evidence::<DeepSeekProfileError>(
            MESSAGES_SOURCE,
            verified_at,
            "deepseek-anthropic-messages-2026-08",
        )?;
        let catalog = ModelCatalog::new(current_models(&scope, &evidence)?)?;
        let provider_profile = build_verified_profile(
            ProfileId::new("deepseek.messages")?,
            VerifiedFidelity::Compatible,
            ApiStability::Stable,
            [(scope, evidence)],
            catalog,
        )?;
        AnthropicCompatibleProfile::verified(provider_profile, endpoint, MESSAGES_API_VERSION)?
            .with_replay_domain(replay_domain)?
    } else {
        AnthropicCompatibleProfile::custom(
            ProfileId::new("deepseek.messages")?,
            provider,
            platform,
            endpoint,
            replay_domain,
            MESSAGES_API_VERSION,
        )?
    };
    Ok(profile
        .with_messages_target("v1/messages")?
        .with_encoding_rules(
            MessagesEncodingRules::compatible_baseline()
                .with_temperature(TemperatureEncodingRule::new(2.0)?),
        )
        .with_request_policy(Arc::new(DeepSeekMessagesPolicy)))
}

pub(crate) fn profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<OpenAiCompatibleProfile, DeepSeekProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let reasoning = WireFieldName::new("reasoning_content")?;
    let cache_read = WireFieldName::new("prompt_cache_hit_tokens")?;
    let dialect = ChatCompletionsDialect::generic()
        .with_reasoning_input_field(reasoning.clone())
        .with_reasoning_output_field(reasoning)
        .with_cache_read_tokens_field(cache_read);

    let profile = chat_and_responses_profile(
        provider,
        endpoint,
        replay_domain,
        dialect,
        verified_endpoint.then_some(verified_profile),
    )?;

    Ok(profile
        .with_tool_suppression(true)
        .with_chat_codec_policy(Arc::new(DeepSeekChatCodecPolicy::stable()))
        .with_responses_codec_policy(Arc::new(DeepSeekResponsesCodecPolicy))
        .with_responses_wire_dialect(ResponsesWireDialect::openai()))
}

pub(crate) fn beta_profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<OpenAiCompatibleProfile, DeepSeekProfileError> {
    let provider = ProviderId::new(PROVIDER_ID)?;
    let reasoning = WireFieldName::new("reasoning_content")?;
    let cache_read = WireFieldName::new("prompt_cache_hit_tokens")?;
    let dialect = ChatCompletionsDialect::generic()
        .with_reasoning_input_field(reasoning.clone())
        .with_reasoning_output_field(reasoning)
        .with_cache_read_tokens_field(cache_read);
    let profile = if verified_endpoint {
        verified_beta_profile(provider, endpoint, dialect)?.with_replay_domain(replay_domain)?
    } else {
        OpenAiCompatibleProfile::custom_chat(provider, endpoint, replay_domain, dialect)?
    };
    Ok(profile
        .with_tool_suppression(true)
        .with_chat_codec_policy(Arc::new(DeepSeekChatCodecPolicy::beta())))
}

#[derive(Debug, Clone, Copy, Default)]
struct DeepSeekMessagesPolicy;

impl MessagesRequestPolicy for DeepSeekMessagesPolicy {
    fn prepare(
        &self,
        model: &ModelId,
        request: &LanguageRequest,
        options: &mut MessagesCallOptions,
    ) -> Result<MessagesRequestRequirements, Error> {
        validate_media(model, request, false)?;
        if request.structured_output.is_some() {
            return Err(unsupported(
                "DeepSeek Messages does not support structured output",
            ));
        }
        let thinking = options.thinking();
        let effort = options.output_effort();
        if let Some(thinking) = thinking {
            match thinking {
                ThinkingConfig::Disabled | ThinkingConfig::Adaptive { display: None } => {}
                ThinkingConfig::Enabled { .. } => {
                    return Err(unsupported(
                        "DeepSeek Messages ignores explicit thinking budgets",
                    ));
                }
                _ => {
                    return Err(unsupported(
                        "DeepSeek Messages received an unverified thinking mode",
                    ));
                }
            }
        }
        // The shared policy helper checks the other Anthropic controls as well as effort.
        // DeepSeek supports effort, so validate the remaining controls independently.
        options.set_reasoning(thinking, None);
        if has_unverified_messages_options(options) {
            return Err(unsupported(
                "DeepSeek Messages does not support the selected Anthropic request control",
            ));
        }
        options.set_reasoning(thinking, effort);
        if matches!(thinking, Some(ThinkingConfig::Disabled)) && effort.is_some() {
            return Err(invalid(
                "DeepSeek Messages output effort conflicts with disabled thinking",
            ));
        }
        if let Some(portable) = request.generation.reasoning {
            let consistent = match portable {
                ReasoningEffort::None => {
                    matches!(thinking, Some(ThinkingConfig::Disabled)) && effort.is_none()
                }
                _ => {
                    !matches!(thinking, Some(ThinkingConfig::Disabled))
                        && effort.is_some_and(|effort| {
                            matches!(
                                (portable, effort),
                                (ReasoningEffort::Low, OutputEffort::Low)
                                    | (ReasoningEffort::Medium, OutputEffort::Medium)
                                    | (ReasoningEffort::High, OutputEffort::High)
                                    | (ReasoningEffort::XHigh, OutputEffort::XHigh)
                                    | (ReasoningEffort::Max, OutputEffort::Max)
                            )
                        })
                }
            };
            if !consistent {
                return Err(invalid(
                    "DeepSeek Messages provider reasoning conflicts with portable reasoning",
                ));
            }
        }
        Ok(MessagesRequestRequirements::new())
    }
}

fn verified_profile(
    provider: ProviderId,
) -> Result<siumai_core::ProviderProfile, DeepSeekProfileError> {
    let platform = PlatformId::new(PLATFORM_ID)?;
    let (chat_scope, responses_scope) = chat_and_responses_scopes(provider, platform)?;
    let chat_verified_at = VerificationDate::new(
        Date::strptime("%Y-%m-%d", CHAT_VERIFIED_ON)
            .map_err(|_| DeepSeekProfileError::InvalidVerificationDate)?,
    );
    let responses_verified_at = VerificationDate::new(
        Date::strptime("%Y-%m-%d", RESPONSES_VERIFIED_ON)
            .map_err(|_| DeepSeekProfileError::InvalidVerificationDate)?,
    );
    let chat_evidence = protocol_evidence::<DeepSeekProfileError>(
        CHAT_SOURCE,
        chat_verified_at,
        "deepseek-v4-openai-chat-2026-08",
    )?;
    let responses_evidence = protocol_evidence::<DeepSeekProfileError>(
        RESPONSES_SOURCE,
        responses_verified_at,
        "deepseek-v4-openai-responses-2026-08",
    )?;
    let mut models = current_models(&chat_scope, &chat_evidence)?;
    models.extend(current_models(&responses_scope, &responses_evidence)?);
    let catalog = ModelCatalog::new(models)?;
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

fn verified_beta_profile(
    provider: ProviderId,
    endpoint: EndpointConfig,
    dialect: ChatCompletionsDialect,
) -> Result<OpenAiCompatibleProfile, DeepSeekProfileError> {
    let scope = support_scope(
        provider,
        PlatformId::new(BETA_PLATFORM_ID)?,
        ModelFamily::Language,
        CHAT_PROTOCOL_ID,
        CHAT_API_MODE_ID,
    )?;
    let verified_at = VerificationDate::new(
        Date::strptime("%Y-%m-%d", MESSAGES_VERIFIED_ON)
            .map_err(|_| DeepSeekProfileError::InvalidVerificationDate)?,
    );
    let evidence = protocol_evidence::<DeepSeekProfileError>(
        BETA_SOURCE,
        verified_at,
        "deepseek-beta-chat-strict-prefix-2026-08",
    )?;
    let catalog = ModelCatalog::new([
        model_profile(DEEPSEEK_V4_FLASH, &scope, &evidence)?,
        model_profile(DEEPSEEK_V4_PRO, &scope, &evidence)?,
    ])?;
    let profile = build_verified_profile(
        ProfileId::new("deepseek.beta")?,
        VerifiedFidelity::Compatible,
        ApiStability::Experimental,
        [(scope, evidence)],
        catalog,
    )?;
    Ok(OpenAiCompatibleProfile::verified_chat(
        profile, endpoint, dialect,
    )?)
}

fn current_models(
    scope: &SupportScope,
    evidence: &VerificationEvidence,
) -> Result<Vec<ModelProfile>, DeepSeekProfileError> {
    let mut models = vec![
        model_profile(DEEPSEEK_FLASH, scope, evidence)?,
        model_profile(DEEPSEEK_V4_PRO, scope, evidence)?,
    ];
    let verified_at = VerificationDate::new(
        Date::strptime("%Y-%m-%d", MODEL_LIFECYCLE_VERIFIED_ON)
            .map_err(|_| DeepSeekProfileError::InvalidVerificationDate)?,
    );
    let aliases = protocol_evidence::<DeepSeekProfileError>(
        MODEL_CATALOG_SOURCE,
        verified_at,
        "deepseek-flash-compatibility-ids-2026-12",
    )?;
    for model in [DEEPSEEK_V4_FLASH, DEEPSEEK_V4_FLASH_VISION_EXP] {
        models.push(language_model_profile::<DeepSeekProfileError>(
            model,
            scope,
            ModelLifecycle::Deprecated {
                replacement: Some(ModelId::new(DEEPSEEK_FLASH)?),
            },
            aliases.clone(),
        )?);
    }
    let retired = protocol_evidence::<DeepSeekProfileError>(
        LEGACY_MODEL_RETIREMENT_SOURCE,
        verified_at,
        "deepseek-chat-reasoner-retirement-2026-12",
    )?;
    for model in [DEEPSEEK_CHAT, DEEPSEEK_REASONER] {
        models.push(language_model_profile::<DeepSeekProfileError>(
            model,
            scope,
            ModelLifecycle::Retired {
                replacement: Some(ModelId::new(DEEPSEEK_FLASH)?),
            },
            retired.clone(),
        )?);
    }
    Ok(models)
}

fn model_profile(
    model: &str,
    scope: &SupportScope,
    evidence: &VerificationEvidence,
) -> Result<ModelProfile, DeepSeekProfileError> {
    let evidence = if model == DEEPSEEK_FLASH {
        VerificationEvidence::new(
            OfficialSource::new(MODEL_CATALOG_SOURCE)?,
            VerificationDate::new(
                Date::strptime("%Y-%m-%d", MODEL_CATALOG_VERIFIED_ON)
                    .map_err(|_| DeepSeekProfileError::InvalidVerificationDate)?,
            ),
            ProtocolContractId::new("deepseek-flash-model-advisory-2026-10")?,
        )
    } else {
        evidence.clone()
    };
    language_model_profile(model, scope, ModelLifecycle::Active, evidence)
}

#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum DeepSeekProfileError {
    #[error("invalid DeepSeek identity: {0}")]
    Identity(#[from] InvalidId),
    #[error("invalid DeepSeek support profile: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid DeepSeek model catalog: {0}")]
    Catalog(#[from] CatalogError),
    #[error("invalid DeepSeek Chat dialect: {0}")]
    Dialect(#[from] DialectError),
    #[error("invalid DeepSeek compatible profile: {0}")]
    Compatible(#[from] OpenAiCompatibleConfigError),
    #[error("invalid DeepSeek Anthropic-compatible Messages profile: {0}")]
    MessagesCompatible(#[from] AnthropicCompatibleConfigError),
    #[error("invalid DeepSeek Anthropic-compatible Messages encoding rules: {0}")]
    MessagesRules(#[from] MessagesEncodingRuleError),
    #[error("DeepSeek verification date is invalid")]
    InvalidVerificationDate,
}

#[derive(Debug, Clone, Copy)]
struct DeepSeekChatCodecPolicy {
    beta: bool,
}

impl DeepSeekChatCodecPolicy {
    const fn stable() -> Self {
        Self { beta: false }
    }

    const fn beta() -> Self {
        Self { beta: true }
    }
}

impl ChatCodecPolicy for DeepSeekChatCodecPolicy {
    fn name(&self) -> &'static str {
        if self.beta {
            "deepseek-beta-chat-2026-08"
        } else {
            "deepseek-v4-chat-2026-08"
        }
    }

    fn prepare(
        &self,
        model: &ModelId,
        request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        reject_legacy_options(&extra)?;
        validate_media(model, &request, self.beta)?;
        let options: DeepSeekChatOptions = parse_options(
            &extra,
            "DeepSeek Chat options have an invalid wire shape",
            "DeepSeek Chat options are invalid",
        )?;
        if let Some(portable) = request.generation.reasoning
            && (options
                .reasoning_effort
                .is_some_and(|effort| effort != canonical_effort(portable))
                || options.thinking.is_some_and(|thinking| {
                    (thinking.kind == super::options::DeepSeekThinkingType::Disabled)
                        != (portable == ReasoningEffort::None)
                }))
        {
            return Err(invalid(
                "DeepSeek provider reasoning conflicts with portable reasoning",
            ));
        }
        let has_prefix = has_assistant_prefix(&request)?;
        if !self.beta {
            if options.strict_tools == Some(true) {
                return Err(unsupported(
                    "DeepSeek strict tools require the beta Chat handle",
                ));
            }
            if has_prefix {
                return Err(unsupported(
                    "DeepSeek prefix completion requires the beta Chat handle",
                ));
            }
            extra.remove("strict_tools");
        } else if options.strict_tools == Some(true) {
            validate_strict_tools(&request)?;
        }

        let mut warnings = Vec::new();
        if request.structured_output.is_some() {
            warnings.push(Warning::provider(
                "structured_output_fallback",
                "DeepSeek Chat uses json_object plus an injected schema instruction",
            ));
        }
        Ok(PreparedChatCall {
            warnings,
            ..chat_call(request, dialect, extra)
        })
    }

    fn encode_request(
        &self,
        scope: &ProviderScope,
        model: &ModelId,
        prepared: &PreparedChatCall,
        stream: bool,
    ) -> Result<Value, Error> {
        let mut body = prepared.encode(scope, model, stream)?;
        let strict = body
            .as_object_mut()
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Internal,
                    "DeepSeek Chat encoder returned a non-object request",
                )
            })?
            .remove("strict_tools")
            .and_then(|value| value.as_bool())
            .unwrap_or(false);

        if let Some(output) = prepared.request.structured_output.as_ref() {
            body.as_object_mut()
                .expect("DeepSeek Chat body was validated as an object")
                .insert(
                    "response_format".to_string(),
                    serde_json::json!({"type": "json_object"}),
                );
            let schema = serde_json::to_string(&output.schema).map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "DeepSeek structured-output schema could not be serialized",
                )
                .with_source(source)
            })?;
            let messages = body
                .get_mut("messages")
                .and_then(Value::as_array_mut)
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Internal,
                        "DeepSeek Chat encoder omitted the messages array",
                    )
                })?;
            messages.insert(
                0,
                serde_json::json!({
                    "role": "system",
                    "content": format!(
                        "Return JSON that conforms to the following schema: {schema}"
                    )
                }),
            );
        }

        if self.beta {
            if strict {
                mark_strict_tools(&mut body)?;
            }
            if has_assistant_prefix(&prepared.request)? {
                ASSISTANT_PREFIX.mark(&mut body)?;
            }
        }
        Ok(body)
    }

    fn decode_response(
        &self,
        scope: &ProviderScope,
        model: &ModelId,
        _headers: &ResponseHeaders,
        body: &[u8],
        dialect: &ChatCompletionsDialect,
    ) -> Result<LanguageResponse, Error> {
        let response = decode_chat_response(scope, model, body, dialect)?;
        augment_response(&response, &DeepSeekUsageDetails::from_bytes(body))
    }

    fn stream_decoder(
        &self,
        scope: ProviderScope,
        model: ModelId,
        dialect: ChatCompletionsDialect,
    ) -> CompatibleStreamDecoder {
        Box::new(ProjectedStreamDecoder::new(
            ChatCompletionsStreamDecoder::new(scope, model, dialect),
            DeepSeekUsageDetails::default(),
        ))
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&serde_json::Map<String, Value>>,
    ) -> Result<(), siumai_core::ProviderOptionError> {
        apply_raw_chat_body_overlay(body, raw, &[])
    }
}

#[derive(Debug, Default)]
struct DeepSeekResponsesCodecPolicy;

impl ResponsesCodecPolicy for DeepSeekResponsesCodecPolicy {
    fn name(&self) -> &'static str {
        "deepseek-v4-responses-2026-08"
    }

    fn prepare(
        &self,
        model: &ModelId,
        mut request: LanguageRequest,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedResponsesCall, Error> {
        validate_media(model, &request, false)?;
        reject_unsupported_responses_fields(&extra)?;
        let options: DeepSeekResponsesOptions = parse_options(
            &extra,
            "DeepSeek Responses options have an invalid wire shape",
            "DeepSeek Responses options are invalid",
        )?;
        if let (Some(portable), Some(native)) =
            (request.generation.reasoning, options.reasoning_effort)
        {
            if canonical_effort(portable) != native {
                return Err(invalid(
                    "DeepSeek provider reasoning conflicts with portable reasoning",
                ));
            }
            request.generation.reasoning = None;
        }
        extra.remove("reasoning_effort");
        extra.remove("native_tools");
        project_serialized_effort(
            &mut extra,
            options.reasoning_effort,
            "DeepSeek reasoning effort could not be serialized",
        )?;

        let native_tools = options
            .native_tools
            .into_iter()
            .map(|tool| tool.as_wire_value())
            .collect();

        Ok(responses_call(request, extra, native_tools))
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
                "previous_response_id",
                "conversation",
                "store",
                "background",
                "metadata",
                "include",
                "prompt",
                "truncation",
                "service_tier",
                "safety_identifier",
                "prompt_cache_key",
                "prompt_cache_retention",
                "context_management",
                "stream_options",
                "max_tool_calls",
            ],
        )
    }
}

const ASSISTANT_PREFIX: AssistantPrefill = AssistantPrefill {
    wire_flag: "prefix",
    invalid_annotation: "DeepSeek assistant-prefix annotation is invalid",
    duplicate: "DeepSeek prefix completion accepts exactly one annotated assistant message",
    wrong_role: "DeepSeek prefix completion must annotate an assistant message",
    not_final: "DeepSeek prefix completion must annotate the final message",
    missing_wire_message: "DeepSeek prefix encoding omitted the final assistant message",
    wrong_wire_role: "DeepSeek prefix encoding changed the final assistant message role",
};

fn has_assistant_prefix(request: &LanguageRequest) -> Result<bool, Error> {
    ASSISTANT_PREFIX.validate::<DeepSeekAssistantPrefix>(request, |_| Ok(()))
}

fn validate_strict_tools(request: &LanguageRequest) -> Result<(), Error> {
    if request.tools.is_empty() {
        return Err(invalid(
            "DeepSeek strict tool mode requires at least one function tool",
        ));
    }
    for tool in &request.tools {
        validate_strict_schema(tool.input_schema())?;
    }
    Ok(())
}

fn validate_strict_schema(root: &Value) -> Result<(), Error> {
    const MAX_SCHEMA_DEPTH: usize = 64;
    const MAX_SCHEMA_NODES: usize = 4_096;

    if root.get("type").and_then(Value::as_str) != Some("object") {
        return Err(invalid(
            "DeepSeek strict tools require a top-level object schema",
        ));
    }

    let mut stack = vec![(root, 0_usize)];
    let mut visited = 0_usize;
    while let Some((schema, depth)) = stack.pop() {
        visited += 1;
        if depth > MAX_SCHEMA_DEPTH || visited > MAX_SCHEMA_NODES {
            return Err(invalid(
                "DeepSeek strict tool schema exceeds the supported structural budget",
            ));
        }
        let object = schema
            .as_object()
            .ok_or_else(|| invalid("DeepSeek strict tool schemas must use JSON Schema objects"))?;
        let is_object = object.get("type").and_then(Value::as_str) == Some("object")
            || object.contains_key("properties");
        if is_object {
            if object.get("additionalProperties").and_then(Value::as_bool) != Some(false) {
                return Err(invalid(
                    "DeepSeek strict object schemas require additionalProperties=false",
                ));
            }
            let properties = object
                .get("properties")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    invalid("DeepSeek strict object schemas require a properties object")
                })?;
            let required = object
                .get("required")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid("DeepSeek strict object schemas require every property"))?;
            if required.len() != properties.len()
                || properties.keys().any(|name| {
                    required
                        .iter()
                        .filter(|required| required.as_str() == Some(name.as_str()))
                        .count()
                        != 1
                })
            {
                return Err(invalid(
                    "DeepSeek strict object schemas require every declared property exactly once",
                ));
            }
            for property in properties.values() {
                stack.push((property, depth + 1));
            }
        }

        if object.get("type").and_then(Value::as_str) == Some("array") {
            let items = object
                .get("items")
                .ok_or_else(|| invalid("DeepSeek strict array schemas require an items schema"))?;
            stack.push((items, depth + 1));
        }
        for keyword in ["anyOf", "oneOf", "allOf"] {
            if let Some(branches) = object.get(keyword) {
                let branches = branches.as_array().ok_or_else(|| {
                    invalid("DeepSeek strict schema combinators must contain schema arrays")
                })?;
                for branch in branches {
                    stack.push((branch, depth + 1));
                }
            }
        }
        if let Some(definitions) = object.get("$defs") {
            let definitions = definitions
                .as_object()
                .ok_or_else(|| invalid("DeepSeek strict schema definitions must be an object"))?;
            for definition in definitions.values() {
                stack.push((definition, depth + 1));
            }
        }
    }
    Ok(())
}

fn mark_strict_tools(body: &mut Value) -> Result<(), Error> {
    let tools = body
        .get_mut("tools")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Internal,
                "DeepSeek strict Chat encoding omitted the tools array",
            )
        })?;
    for tool in tools {
        let function = tool
            .get_mut("function")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Internal,
                    "DeepSeek strict Chat encoding produced a non-function tool",
                )
            })?;
        function.insert("strict".to_string(), Value::Bool(true));
    }
    Ok(())
}

fn reject_unsupported_responses_fields(extra: &BTreeMap<String, Value>) -> Result<(), Error> {
    for field in [
        "previous_response_id",
        "conversation",
        "store",
        "background",
        "metadata",
        "include",
        "prompt",
        "truncation",
        "service_tier",
        "safety_identifier",
        "prompt_cache_key",
        "prompt_cache_retention",
        "context_management",
        "stream_options",
        "max_tool_calls",
    ] {
        if extra.contains_key(field) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "DeepSeek Responses received an unsupported option",
            )
            .with_source(rejected(
                field,
                "the current DeepSeek Responses API does not accept this field",
            )));
        }
    }
    Ok(())
}

fn reject_legacy_options(extra: &BTreeMap<String, Value>) -> Result<(), Error> {
    for field in [
        "enableReasoning",
        "enable_reasoning",
        "reasoningBudget",
        "reasoning_budget",
    ] {
        if extra.contains_key(field) {
            return Err(invalid(
                "legacy DeepSeek reasoning options were removed; use thinking and reasoning_effort",
            ));
        }
    }
    Ok(())
}

// DeepSeek documents these compatibility aliases for portable effort levels.
fn canonical_effort(effort: ReasoningEffort) -> DeepSeekReasoningEffort {
    match effort {
        ReasoningEffort::None => DeepSeekReasoningEffort::None,
        ReasoningEffort::Minimal | ReasoningEffort::Low => DeepSeekReasoningEffort::Low,
        ReasoningEffort::Max => DeepSeekReasoningEffort::Max,
        _ => DeepSeekReasoningEffort::High,
    }
}

fn validate_media(model: &ModelId, request: &LanguageRequest, beta: bool) -> Result<(), Error> {
    for media in media_parts(request) {
        // Keep the existing text-only legacy and beta dialects. The current Flash
        // identifier and its vision compatibility alias have explicit image evidence.
        if beta
            || !matches!(
                model.as_str(),
                DEEPSEEK_FLASH | DEEPSEEK_V4_FLASH_VISION_EXP
            )
            || !matches!(
                media.media_type.as_str(),
                "image/jpeg" | "image/png" | "image/gif" | "image/webp"
            )
        {
            return Err(unsupported(
                "DeepSeek image input requires a supported Flash image model and format",
            ));
        }
    }
    Ok(())
}

fn unsupported(message: &'static str) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[derive(Debug, Clone, Default)]
struct DeepSeekUsageDetails {
    prompt_cache_hit_tokens: Option<u64>,
    prompt_cache_miss_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
}

impl DeepSeekUsageDetails {
    fn from_bytes(bytes: &[u8]) -> Self {
        serde_json::from_slice::<Value>(bytes)
            .ok()
            .map(|value| Self::from_value(&value))
            .unwrap_or_default()
    }

    fn from_frame(frame: &str) -> Self {
        serde_json::from_str::<Value>(frame)
            .ok()
            .map(|value| Self::from_value(&value))
            .unwrap_or_default()
    }

    fn from_value(value: &Value) -> Self {
        let Some(usage) = value.get("usage") else {
            return Self::default();
        };
        Self {
            prompt_cache_hit_tokens: usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64),
            prompt_cache_miss_tokens: usage
                .get("prompt_cache_miss_tokens")
                .and_then(Value::as_u64),
            reasoning_tokens: usage
                .get("reasoning_tokens")
                .and_then(Value::as_u64)
                .or_else(|| {
                    usage
                        .get("completion_tokens_details")
                        .and_then(|details| details.get("reasoning_tokens"))
                        .and_then(Value::as_u64)
                }),
        }
    }

    fn merge(&mut self, newer: Self) {
        if newer.prompt_cache_hit_tokens.is_some() {
            self.prompt_cache_hit_tokens = newer.prompt_cache_hit_tokens;
        }
        if newer.prompt_cache_miss_tokens.is_some() {
            self.prompt_cache_miss_tokens = newer.prompt_cache_miss_tokens;
        }
        if newer.reasoning_tokens.is_some() {
            self.reasoning_tokens = newer.reasoning_tokens;
        }
    }

    fn metadata(&self) -> Option<Value> {
        let mut values = Map::new();
        if let Some(value) = self.prompt_cache_hit_tokens {
            values.insert("prompt_cache_hit_tokens".to_string(), Value::from(value));
        }
        if let Some(value) = self.prompt_cache_miss_tokens {
            values.insert("prompt_cache_miss_tokens".to_string(), Value::from(value));
        }
        (!values.is_empty()).then_some(Value::Object(values))
    }
}

fn augment_usage(usage: &Usage, details: &DeepSeekUsageDetails) -> Usage {
    let mut usage = usage.clone();
    if let Some(value) = details.prompt_cache_hit_tokens {
        usage.cache_read_tokens = UsageValue::Known(value);
    }
    if let Some(value) = details.reasoning_tokens {
        usage.reasoning_tokens = UsageValue::Known(value);
        usage.text_output_tokens = usage
            .output_tokens_opt()
            .and_then(|output| output.checked_sub(value))
            .into();
    }
    if let Some(metadata) = details.metadata() {
        usage.provider.insert(PROVIDER_ID.to_string(), metadata);
    }
    usage
}

fn augment_response(
    response: &LanguageResponse,
    details: &DeepSeekUsageDetails,
) -> Result<LanguageResponse, Error> {
    let mut metadata = response.provider_metadata().clone();
    if let Some(provider) = details.metadata() {
        metadata.insert(PROVIDER_ID.to_string(), provider);
    }
    let mut rebuilt = LanguageResponse::new(
        response.termination().clone(),
        response.content().to_vec(),
        augment_usage(response.usage(), details),
    )
    .map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "DeepSeek usage metadata produced an inconsistent response",
        )
        .with_source(source)
    })?
    .with_warnings(response.warnings().to_vec())
    .with_provider_metadata(metadata);
    if let Some(id) = response.id() {
        rebuilt = rebuilt.with_id(id);
    }
    if let Some(model) = response.model() {
        rebuilt = rebuilt.with_model(model.clone());
    }
    Ok(rebuilt)
}

fn augment_partial(
    partial: &PartialLanguageOutput,
    details: &DeepSeekUsageDetails,
) -> Result<PartialLanguageOutput, Error> {
    PartialLanguageOutput::new(
        partial.content().to_vec(),
        augment_usage(partial.usage(), details),
    )
    .map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "DeepSeek usage metadata produced an invalid partial output",
        )
        .with_source(source)
    })
}

impl StreamProjection<ChatCompletionsStreamDecoder> for DeepSeekUsageDetails {
    fn decode_frame(
        &mut self,
        decoder: &mut ChatCompletionsStreamDecoder,
        frame: &str,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        self.merge(DeepSeekUsageDetails::from_frame(frame));
        let mut events = decoder.decode(frame)?;
        self.project_events(&mut events)?;
        Ok(events)
    }

    fn project_events(&self, events: &mut [LanguageStreamEvent]) -> Result<(), Error> {
        augment_events(events, self)
    }
}

fn augment_events(
    events: &mut [LanguageStreamEvent],
    details: &DeepSeekUsageDetails,
) -> Result<(), Error> {
    for event in events {
        match event {
            LanguageStreamEvent::Usage(update) => {
                *update = UsageUpdate::new(update.kind(), augment_usage(update.usage(), details));
            }
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                **response = augment_response(response.as_ref(), details)?;
            }
            LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                partial: Some(partial),
                ..
            })
            | LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                partial: Some(partial),
                ..
            }) => {
                *partial = augment_partial(partial, details)?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic_compatible::{
        CacheControl, CacheTtl, MessagesServiceTierPreference, TokenTaskBudget,
    };
    use siumai_core::{
        ApiModeId, ContentPart, Message, MessageRole, ProtocolId, StructuredOutputSpec, ToolCall,
        ToolOutcome, ToolResult, ToolSpec,
    };

    fn model(value: &str) -> ModelId {
        ModelId::new(value).expect("test model id")
    }

    fn chat_scope() -> ProviderScope {
        ProviderScope::new(ProviderId::new(PROVIDER_ID).expect("provider"))
            .with_protocol(ProtocolId::new(CHAT_PROTOCOL_ID).expect("protocol"))
            .with_api_mode(ApiModeId::new(CHAT_API_MODE_ID).expect("api mode"))
            .with_replay_domain(ReplayDomain::custom(
                siumai_core::ReplayDomainId::new("test-endpoint").expect("replay domain"),
            ))
    }

    #[test]
    fn messages_policy_rejects_ignored_explicit_controls() {
        let policy = DeepSeekMessagesPolicy;
        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);
        let cases = [
            ("top_k", MessagesCallOptions::new().with_top_k(8)),
            (
                "cache_control",
                MessagesCallOptions::new()
                    .with_cache_control(CacheControl::new(CacheTtl::FiveMinutes)),
            ),
            (
                "service_tier",
                MessagesCallOptions::new().with_service_tier(MessagesServiceTierPreference::Auto),
            ),
            (
                "task_budget",
                MessagesCallOptions::new()
                    .with_task_budget(TokenTaskBudget::new(20_000).expect("task budget")),
            ),
            (
                "thinking",
                MessagesCallOptions::new().with_thinking(
                    siumai_protocol_anthropic::messages::ThinkingConfig::enabled(1_024),
                ),
            ),
        ];

        for (name, mut options) in cases {
            let error = match policy.prepare(&model(DEEPSEEK_V4_FLASH), &request, &mut options) {
                Ok(requirements) => {
                    panic!("{name} unexpectedly produced {requirements:?}")
                }
                Err(error) => error,
            };
            assert_eq!(error.kind(), ErrorKind::Unsupported);
        }
    }

    #[test]
    fn responses_policy_rejects_unsupported_fields() {
        let policy = DeepSeekResponsesCodecPolicy;
        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);
        let error = policy
            .prepare(
                &model("private-deepseek-responses"),
                request,
                BTreeMap::from([(
                    "previous_response_id".to_string(),
                    Value::String("resp-not-supported".to_string()),
                )]),
            )
            .expect_err("unsupported DeepSeek Responses fields must fail locally");

        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    #[test]
    fn profile_replays_reasoning_for_every_assistant_tool_turn() {
        let policy = DeepSeekChatCodecPolicy::stable();
        let tool = ToolSpec::new(
            "lookup",
            None,
            serde_json::json!({
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
                "additionalProperties": false
            }),
        )
        .expect("tool");
        let request = LanguageRequest {
            messages: vec![
                Message::text(MessageRole::User, "first"),
                Message::new(
                    MessageRole::Assistant,
                    [
                        ContentPart::Reasoning {
                            text: "reason one".to_string(),
                        },
                        ContentPart::ToolCall(
                            ToolCall::local("call-1", "lookup", serde_json::json!({"q": "one"}))
                                .unwrap(),
                        ),
                    ],
                ),
                Message::new(
                    MessageRole::Tool,
                    [ContentPart::ToolResult(ToolResult {
                        call_id: "call-1".to_string(),
                        name: "lookup".to_string(),
                        outcome: ToolOutcome::Success {
                            value: serde_json::json!({"answer": 1}),
                        },
                    })],
                ),
                Message::text(MessageRole::User, "second"),
                Message::new(
                    MessageRole::Assistant,
                    [
                        ContentPart::Reasoning {
                            text: "reason two".to_string(),
                        },
                        ContentPart::ToolCall(
                            ToolCall::local("call-2", "lookup", serde_json::json!({"q": "two"}))
                                .unwrap(),
                        ),
                    ],
                ),
            ],
            generation: Default::default(),
            tools: vec![tool],
            tool_choice: None,
            structured_output: None,
        };
        let dialect = ChatCompletionsDialect::generic()
            .with_reasoning_input_field(WireFieldName::new("reasoning_content").expect("field"))
            .with_reasoning_output_field(WireFieldName::new("reasoning_content").expect("field"));
        let prepared = policy
            .prepare(&model(DEEPSEEK_V4_FLASH), request, dialect, BTreeMap::new())
            .expect("prepare");
        let body = policy
            .encode_request(&chat_scope(), &model(DEEPSEEK_V4_FLASH), &prepared, false)
            .expect("encode");

        assert_eq!(body["messages"][1]["reasoning_content"], "reason one");
        assert_eq!(body["messages"][4]["reasoning_content"], "reason two");
    }

    #[test]
    fn structured_output_uses_json_object_and_schema_instruction() {
        let policy = DeepSeekChatCodecPolicy::stable();
        let request = LanguageRequest {
            messages: vec![Message::text(MessageRole::User, "answer")],
            generation: Default::default(),
            tools: Vec::new(),
            tool_choice: None,
            structured_output: Some(StructuredOutputSpec {
                name: "answer".to_string(),
                description: None,
                schema: serde_json::json!({"type": "object"}),
                strict: true,
            }),
        };
        let prepared = policy
            .prepare(
                &model(DEEPSEEK_V4_FLASH),
                request,
                ChatCompletionsDialect::generic(),
                BTreeMap::new(),
            )
            .expect("prepare");
        let body = policy
            .encode_request(&chat_scope(), &model(DEEPSEEK_V4_FLASH), &prepared, false)
            .expect("encode");

        assert_eq!(
            body["response_format"],
            serde_json::json!({"type": "json_object"})
        );
        assert!(
            body["messages"][0]["content"]
                .as_str()
                .is_some_and(|value| value.contains("{\"type\":\"object\"}"))
        );
        assert_eq!(prepared.warnings.len(), 1);
    }

    #[test]
    fn stable_chat_policy_rejects_beta_strict_tools() {
        let policy = DeepSeekChatCodecPolicy::stable();
        let tool = ToolSpec::new(
            "lookup",
            None,
            serde_json::json!({
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
                "additionalProperties": false
            }),
        )
        .expect("tool");
        let request = LanguageRequest {
            messages: vec![Message::text(MessageRole::User, "lookup")],
            generation: Default::default(),
            tools: vec![tool],
            tool_choice: None,
            structured_output: None,
        };
        let extra = serde_json::from_value::<BTreeMap<String, Value>>(serde_json::json!({
            "strict_tools": true
        }))
        .expect("options");

        assert!(
            policy
                .prepare(
                    &model(DEEPSEEK_V4_FLASH),
                    request,
                    ChatCompletionsDialect::generic(),
                    extra,
                )
                .is_err()
        );
    }

    #[test]
    fn top_level_reasoning_tokens_update_the_non_reasoning_output_count() {
        let details = DeepSeekUsageDetails::from_value(&serde_json::json!({
            "usage": {"completion_tokens": 20, "reasoning_tokens": 7},
        }));
        let usage = augment_usage(&Usage::default().with_output_tokens(20), &details);
        assert_eq!(usage.reasoning_tokens, UsageValue::Known(7));
        assert_eq!(usage.text_output_tokens(), UsageValue::Known(13));

        let unknown = augment_usage(&Usage::default(), &details);
        assert_eq!(unknown.text_output_tokens(), UsageValue::Unknown);
    }

    #[test]
    fn cache_miss_metadata_and_known_zero_are_preserved() {
        let response = decode_chat_response(
            &ProviderScope::new(ProviderId::new(PROVIDER_ID).expect("provider"))
                .with_protocol(ProtocolId::new(CHAT_PROTOCOL_ID).expect("protocol"))
                .with_api_mode(ApiModeId::new(CHAT_API_MODE_ID).expect("api mode"))
                .with_replay_domain(ReplayDomain::custom(
                    siumai_core::ReplayDomainId::new("test-endpoint").expect("replay domain"),
                )),
            &model(DEEPSEEK_V4_FLASH),
            br#"{"id":"chat-1","model":"deepseek-v4-flash","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":0,"reasoning_tokens":0}}"#,
            &ChatCompletionsDialect::generic()
                .with_cache_read_tokens_field(WireFieldName::new("prompt_cache_hit_tokens").expect("field")),
        )
        .expect("decode");
        let augmented = augment_response(
            &response,
            &DeepSeekUsageDetails {
                prompt_cache_hit_tokens: Some(0),
                prompt_cache_miss_tokens: Some(0),
                reasoning_tokens: Some(0),
            },
        )
        .expect("augment");

        assert_eq!(augmented.usage().cache_read_tokens, UsageValue::Known(0));
        assert_eq!(augmented.usage().reasoning_tokens, UsageValue::Known(0));
        assert_eq!(augmented.usage().text_output_tokens(), UsageValue::Known(0));
        assert_eq!(
            augmented.provider_metadata()[PROVIDER_ID]["prompt_cache_miss_tokens"],
            0
        );
    }
}
