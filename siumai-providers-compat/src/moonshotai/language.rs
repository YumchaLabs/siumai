//! Moonshot AI's verified current Kimi Chat Completions profile.

use std::collections::BTreeMap;
use std::sync::Arc;

use jiff::civil::Date;
use serde_json::Value;
use siumai_core::{
    ApiStability, ContentPart, Error, LanguageRequest, MediaData, Message, ModelCatalog,
    ModelFamily, ModelId, ModelLifecycle, PlatformId, ProfileId, ProviderId, ProviderProfile,
    ReasoningEffort, ReplayDomain, VerificationDate, VerifiedFidelity,
};
use siumai_protocol_openai::chat_completions::{
    API_MODE_ID, ChatCompletionsDialect, MaxOutputTokensField, PROTOCOL_ID, WireFieldName,
};
use siumai_transport::EndpointConfig;

use crate::internal::language_codec::{
    AssistantPrefill, chat_call, invalid, media_parts, parse_options,
};
use crate::internal::support::language_model_profile;
use crate::openai_compatible::OpenAiCompatibleProfile;
use crate::openai_compatible::extension::v1::{ChatCodecPolicy, PreparedChatCall};
use siumai_compat_core::support::{
    protocol_evidence, scope as support_scope, verified_profile as build_verified_profile,
};

use super::provider::MoonshotConfigError;

use crate::moonshotai::annotations::KimiAssistantPartial;
use crate::moonshotai::options::{KimiLanguageOptions, KimiThinking, KimiThinkingMode};

pub const PROVIDER_ID: &str = "moonshotai";
pub const PLATFORM_ID: &str = "kimi-public-api";
pub const DEFAULT_BASE_URL: &str = "https://api.moonshot.ai/v1";
pub const KIMI_K3_1_PRO: &str = "kimi-k3.1-pro";
pub const KIMI_K3_1_PRO_HIGHSPEED: &str = "kimi-k3.1-pro-highspeed";
pub const KIMI_K3: &str = "kimi-k3";
/// Scheduled for retirement in late December 2026 / January 7, 2027 (verified 2026-12-21).
pub const KIMI_K2_7_CODE: &str = "kimi-k2.7-code";
/// Scheduled for retirement in late December 2026 / January 7, 2027 (verified 2026-12-21).
pub const KIMI_K2_7_CODE_HIGHSPEED: &str = "kimi-k2.7-code-highspeed";
/// Scheduled for retirement in late December 2026 / January 7, 2027 (verified 2026-12-21).
pub const KIMI_K2_6: &str = "kimi-k2.6";
/// Retired Kimi K2.5 identifier.
pub const KIMI_K2_5: &str = "kimi-k2.5";
pub const CHAT: &str = KIMI_K3;
pub const VERIFIED_ON: &str = "2026-12-07";
pub const API_OVERVIEW_SOURCE: &str = "https://platform.kimi.ai/docs/api/overview";
pub const OFFICIAL_SOURCE: &str = "https://platform.kimi.ai/docs/api/chat";
pub const MODEL_SOURCE: &str = "https://platform.kimi.ai/docs/models";

// The Chinese catalog explicitly distinguishes completed and planned retirements.
const MODEL_LIFECYCLE_SOURCE: &str = "https://platform.kimi.com/docs/models";
const RETIRED_MODELS: &[&str] = &[
    KIMI_K2_5,
    "moonshot-v1-8k",
    "moonshot-v1-32k",
    "moonshot-v1-128k",
    "moonshot-v1-auto",
    "moonshot-v1-8k-vision-preview",
    "moonshot-v1-32k-vision-preview",
    "moonshot-v1-128k-vision-preview",
    "kimi-k2-0905-preview",
    "kimi-k2-0711-preview",
    "kimi-k2-turbo-preview",
    "kimi-k2-thinking",
    "kimi-k2-thinking-turbo",
    "kimi-latest",
    "kimi-thinking-preview",
];

pub(crate) fn profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<OpenAiCompatibleProfile, MoonshotConfigError> {
    let reasoning = WireFieldName::new("reasoning_content")?;
    let cached_tokens = WireFieldName::new("cached_tokens")?;
    let dialect = ChatCompletionsDialect::generic()
        .with_cache_read_tokens_field(cached_tokens)
        .with_stream_choice_usage(true)
        .with_max_output_tokens_field(MaxOutputTokensField::MaxCompletionTokens);
    let profile = if verified_endpoint {
        OpenAiCompatibleProfile::verified_chat(verified_profile()?, endpoint, dialect)?
            .with_replay_domain(replay_domain)?
    } else {
        OpenAiCompatibleProfile::custom_chat(
            ProviderId::new(PROVIDER_ID)?,
            endpoint,
            replay_domain,
            dialect,
        )?
    };

    Ok(profile
        .with_tool_suppression(true)
        .with_chat_codec_policy(Arc::new(KimiChatCodecPolicy { reasoning })))
}

fn verified_profile() -> Result<ProviderProfile, MoonshotConfigError> {
    let scope = support_scope(
        ProviderId::new(PROVIDER_ID)?,
        PlatformId::new(PLATFORM_ID)?,
        ModelFamily::Language,
        PROTOCOL_ID,
        API_MODE_ID,
    )?;
    let verified_at = VerificationDate::new(Date::strptime("%Y-%m-%d", VERIFIED_ON)?);
    let claim_evidence = protocol_evidence::<MoonshotConfigError>(
        OFFICIAL_SOURCE,
        verified_at,
        "moonshotai-kimi-openai-chat-2026-12",
    )?;
    let model_evidence = protocol_evidence::<MoonshotConfigError>(
        MODEL_SOURCE,
        verified_at,
        "moonshotai-kimi-model-lifecycle-2026-12",
    )?;
    let retirement_evidence = protocol_evidence::<MoonshotConfigError>(
        MODEL_LIFECYCLE_SOURCE,
        verified_at,
        "moonshotai-kimi-model-retirement-2026-12",
    )?;
    let replacement = ModelId::new(KIMI_K3)?;
    let model = |id: &str, lifecycle: ModelLifecycle| -> Result<_, MoonshotConfigError> {
        language_model_profile(id, &scope, lifecycle, model_evidence.clone())
    };
    let mut models = vec![
        model(KIMI_K3_1_PRO, ModelLifecycle::Active)?,
        model(KIMI_K3_1_PRO_HIGHSPEED, ModelLifecycle::Active)?,
        model(KIMI_K3, ModelLifecycle::Active)?,
    ];
    for id in [KIMI_K2_6, KIMI_K2_7_CODE, KIMI_K2_7_CODE_HIGHSPEED] {
        models.push(model(id, ModelLifecycle::Deprecated { replacement: None })?);
    }
    for id in RETIRED_MODELS {
        models.push(language_model_profile::<MoonshotConfigError>(
            id,
            &scope,
            ModelLifecycle::Retired {
                replacement: Some(replacement.clone()),
            },
            retirement_evidence.clone(),
        )?);
    }
    Ok(build_verified_profile(
        ProfileId::new("moonshotai-kimi")?,
        VerifiedFidelity::Compatible,
        ApiStability::Stable,
        [(scope, claim_evidence)],
        ModelCatalog::new(models)?,
    )?)
}

#[derive(Debug)]
struct KimiChatCodecPolicy {
    reasoning: WireFieldName,
}

impl ChatCodecPolicy for KimiChatCodecPolicy {
    fn name(&self) -> &'static str {
        "kimi-chat-codec"
    }

    fn prepare(
        &self,
        model: &ModelId,
        mut request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        validate_api_limits(&request)?;
        validate_media_sources(&request)?;
        has_kimi_partial(&request)?;
        validate_schema_annotations(&request)?;
        let options: KimiLanguageOptions = parse_options(
            &extra,
            "Kimi provider options have an invalid wire shape",
            "Kimi provider options are invalid",
        )?;
        validate_model_options(model, &request, &options)?;
        if let Some(strict) = options.strict_json_schema {
            let output = request.structured_output.as_mut().ok_or_else(|| {
                invalid("Kimi strict_json_schema requires a structured-output schema")
            })?;
            output.strict = strict;
        }
        extra.remove("strict_json_schema");
        let dialect = dialect
            .with_video_input(true)
            .with_reasoning_input_field(self.reasoning.clone())
            .with_reasoning_output_field(self.reasoning.clone())
            .with_function_tool_strict(true);

        Ok(chat_call(request, dialect, extra))
    }

    fn encode_request(
        &self,
        scope: &siumai_core::ProviderScope,
        model: &ModelId,
        prepared: &PreparedChatCall,
        stream: bool,
    ) -> Result<Value, Error> {
        let mut body = prepared.encode(scope, model, stream)?;
        if has_kimi_partial(&prepared.request)? {
            PARTIAL_MODE.mark(&mut body)?;
        }
        Ok(body)
    }
}

fn validate_model_options(
    model: &ModelId,
    request: &LanguageRequest,
    options: &KimiLanguageOptions,
) -> Result<(), Error> {
    let portable_effort = request.generation.reasoning;
    if portable_effort.is_some_and(|portable| {
        options.thinking.is_some()
            || options
                .reasoning_effort
                .is_some_and(|native| native.as_str() != portable.as_str())
    }) {
        return Err(invalid(
            "Kimi portable reasoning conflicts with provider reasoning controls",
        ));
    }
    if portable_effort.is_some_and(|effort| {
        !matches!(
            effort,
            ReasoningEffort::Low | ReasoningEffort::High | ReasoningEffort::Max
        )
    }) {
        return Err(invalid("Kimi reasoning effort must be low, high, or max"));
    }
    match model.as_str() {
        KIMI_K3 | KIMI_K3_1_PRO | KIMI_K3_1_PRO_HIGHSPEED if options.thinking.is_some() => Err(
            invalid("Kimi K3 models use reasoning_effort and always enable thinking"),
        ),
        KIMI_K2_5 | KIMI_K2_6 | KIMI_K2_7_CODE | KIMI_K2_7_CODE_HIGHSPEED
            if portable_effort.is_some()
                || options.reasoning_effort.is_some()
                || options.prompt_cache_options.is_some() =>
        {
            Err(invalid(
                "Kimi K2 models do not support reasoning_effort or prompt_cache_options",
            ))
        }
        KIMI_K2_5
            if options
                .thinking
                .as_ref()
                .and_then(KimiThinking::retention)
                .is_some() =>
        {
            Err(invalid("Kimi K2.5 does not support thinking.keep"))
        }
        KIMI_K2_7_CODE | KIMI_K2_7_CODE_HIGHSPEED
            if options
                .thinking
                .as_ref()
                .is_some_and(|thinking| thinking.mode() == KimiThinkingMode::Disabled) =>
        {
            Err(invalid("Kimi K2.7 Code models always enable thinking"))
        }
        _ => Ok(()),
    }
}

const PARTIAL_MODE: AssistantPrefill = AssistantPrefill {
    wire_flag: "partial",
    invalid_annotation: "Kimi Partial Mode annotation is invalid",
    duplicate: "Kimi Partial Mode accepts exactly one annotated assistant message",
    wrong_role: "Kimi Partial Mode must annotate an assistant message",
    not_final: "Kimi Partial Mode must annotate the final message",
    missing_wire_message: "Kimi Chat encoding omitted the final Partial Mode message",
    wrong_wire_role: "Kimi Chat encoding changed the Partial Mode message role",
};

fn has_kimi_partial(request: &LanguageRequest) -> Result<bool, Error> {
    PARTIAL_MODE.validate::<KimiAssistantPartial>(request, validate_partial_content)
}

fn validate_partial_content(message: &Message) -> Result<(), Error> {
    if matches!(message.content(), [part] if matches!(part.content(), ContentPart::Text { text } if !text.is_empty()))
    {
        Ok(())
    } else {
        Err(invalid(
            "Kimi Partial Mode requires one non-empty assistant text prefix",
        ))
    }
}

fn validate_api_limits(request: &LanguageRequest) -> Result<(), Error> {
    if request.generation.seed.is_some() {
        return Err(invalid("Kimi Chat Completions does not support seed"));
    }
    if request.generation.max_output_tokens == Some(0) {
        return Err(invalid("Kimi max output tokens must be greater than zero"));
    }
    if request.generation.stop_sequences.len() > 5 {
        return Err(invalid("Kimi accepts at most five stop sequences"));
    }
    if request
        .generation
        .stop_sequences
        .iter()
        .any(|sequence| sequence.len() > 32)
    {
        return Err(invalid("Kimi stop sequences must not exceed 32 bytes"));
    }
    if request.tools.len() > 128 {
        return Err(invalid("Kimi accepts at most 128 function tools"));
    }
    if request
        .tools
        .iter()
        .any(|tool| !is_valid_kimi_tool_name(tool.name()))
    {
        return Err(invalid(
            "Kimi function-tool names must match ^[a-zA-Z_][a-zA-Z0-9-_]{2,63}$",
        ));
    }
    if request
        .tools
        .iter()
        .any(|tool| !tool.input_schema().is_object())
    {
        return Err(invalid(
            "Kimi function-tool schemas must have an object root",
        ));
    }
    if request
        .structured_output
        .as_ref()
        .is_some_and(|output| !output.schema.is_object())
    {
        return Err(invalid(
            "Kimi structured-output schemas must have an object root",
        ));
    }
    Ok(())
}

fn is_valid_kimi_tool_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    (3..=64).contains(&bytes.len())
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn validate_media_sources(request: &LanguageRequest) -> Result<(), Error> {
    for media in media_parts(request) {
        if let MediaData::Url(url) = &media.data
            && !url.starts_with("data:")
            && !url.starts_with("ms://")
        {
            return Err(invalid(
                "Kimi media input requires inline data or an ms:// file reference",
            ));
        }
    }
    Ok(())
}

fn validate_schema_annotations(request: &LanguageRequest) -> Result<(), Error> {
    let has_schema_annotation = request
        .structured_output
        .as_ref()
        .and_then(|output| output.schema.as_object())
        .is_some_and(|schema| schema.contains_key("$schema"))
        || request.tools.iter().any(|tool| {
            tool.input_schema()
                .as_object()
                .is_some_and(|schema| schema.contains_key("$schema"))
        });
    if has_schema_annotation {
        return Err(invalid(
            "Kimi's schema subset does not accept top-level $schema annotations",
        ));
    }
    Ok(())
}
