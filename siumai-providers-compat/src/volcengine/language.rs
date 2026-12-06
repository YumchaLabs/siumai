//! Verified Volcengine ARK Chat Completions and Responses profile.
//!
//! `volcengine` is the provider identity, ARK is the technical platform, and Doubao is one model
//! brand hosted by that platform. Keeping those concepts separate preserves identity when callers
//! use non-Doubao deployment identifiers or future model IDs.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::internal::compat_delegate::chat_and_responses_profile;
use crate::internal::language_codec::{
    chat_call, encode_native_tools, invalid, option_header, parse_options, responses_call,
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
use serde_json::Value;
use siumai_core::{
    ApiStability, CatalogError, Error, LanguageRequest, ModelCatalog, ModelId, ModelLifecycle,
    ModelProfile, PlatformId, ProfileError, ProfileId, ProviderId, ProviderProfile, ReplayDomain,
    SupportScope, VerificationDate, VerificationEvidence, VerifiedFidelity, Warning,
};
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsDialect, DialectError, WireFieldName,
};
use siumai_protocol_openai::responses::ResponsesWireDialect;
use siumai_transport::EndpointConfig;
use thiserror::Error as ThisError;

use crate::volcengine::models::{
    DOUBAO_SEED_2_0_CODE_PREVIEW_260215, DOUBAO_SEED_2_0_LITE_260428, DOUBAO_SEED_2_0_MINI_260428,
    DOUBAO_SEED_2_0_PRO_260215, DOUBAO_SEED_2_1_PRO_260628, DOUBAO_SEED_2_1_TURBO_260628,
    DOUBAO_SEED_EVOLVING,
};
use crate::volcengine::options::{
    ARK_BETA_IMAGE_PROCESS_HEADER, ARK_BETA_KNOWLEDGE_SEARCH_HEADER, ARK_BETA_MCP_HEADER,
    ArkCachingType, ArkChatOptions, ArkResponsesOptions, ArkResponsesTool,
};

pub const PROVIDER_ID: &str = "volcengine";
pub const PLATFORM_ID: &str = "ark-cn-beijing";
pub const DEFAULT_BASE_URL: &str = "https://ark.cn-beijing.volces.com/api/v3";
pub const CHAT_SOURCE: &str = "https://www.volcengine.com/docs/82379/1330626";
pub const RESPONSES_SOURCE: &str = "https://www.volcengine.com/docs/82379/1585128";
pub const MODEL_SOURCE: &str = "https://www.volcengine.com/docs/82379/1330310";
pub const VERIFIED_ON: &str = "2026-08-08";

pub(crate) fn profile(
    endpoint: EndpointConfig,
    replay_domain: ReplayDomain,
    verified_endpoint: bool,
) -> Result<OpenAiCompatibleProfile, VolcengineProfileError> {
    let reasoning = WireFieldName::new("reasoning_content")?;
    let dialect = ChatCompletionsDialect::generic()
        .with_reasoning_input_field(reasoning.clone())
        .with_reasoning_output_field(reasoning);
    let profile = chat_and_responses_profile(
        ProviderId::new(PROVIDER_ID)?,
        endpoint,
        replay_domain,
        dialect,
        verified_endpoint.then_some(verified_profile),
    )?;

    Ok(profile
        .with_tool_suppression(true)
        .with_chat_codec_policy(Arc::new(ArkChatCodecPolicy))
        .with_responses_codec_policy(Arc::new(ArkResponsesCodecPolicy))
        .with_responses_wire_dialect(ResponsesWireDialect::openai()))
}

fn verified_profile(provider: ProviderId) -> Result<ProviderProfile, VolcengineProfileError> {
    let platform = PlatformId::new(PLATFORM_ID)?;
    let (chat_scope, responses_scope) = chat_and_responses_scopes(provider, platform)?;
    let verified_at = VerificationDate::new(NaiveDate::parse_from_str(VERIFIED_ON, "%Y-%m-%d")?);
    let chat_evidence = protocol_evidence::<VolcengineProfileError>(
        CHAT_SOURCE,
        verified_at,
        "ark-openai-chat-2026-08",
    )?;
    let responses_evidence = protocol_evidence::<VolcengineProfileError>(
        RESPONSES_SOURCE,
        verified_at,
        "ark-openai-responses-2026-08",
    )?;
    let model_evidence = protocol_evidence::<VolcengineProfileError>(
        MODEL_SOURCE,
        verified_at,
        "ark-model-catalog-2026-08",
    )?;
    let catalog = ModelCatalog::new(current_models(
        &chat_scope,
        &responses_scope,
        &model_evidence,
    )?)?;

    Ok(build_verified_profile(
        ProfileId::new("volcengine-ark")?,
        VerifiedFidelity::Compatible,
        ApiStability::Stable,
        [
            (chat_scope, chat_evidence),
            (responses_scope, responses_evidence),
        ],
        catalog,
    )?)
}

fn current_models(
    chat_scope: &SupportScope,
    responses_scope: &SupportScope,
    evidence: &VerificationEvidence,
) -> Result<Vec<ModelProfile>, VolcengineProfileError> {
    let entries = [
        (DOUBAO_SEED_2_1_PRO_260628, ModelLifecycle::Active),
        (DOUBAO_SEED_2_1_TURBO_260628, ModelLifecycle::Active),
        (DOUBAO_SEED_2_0_PRO_260215, ModelLifecycle::Active),
        (DOUBAO_SEED_2_0_LITE_260428, ModelLifecycle::Active),
        (DOUBAO_SEED_2_0_MINI_260428, ModelLifecycle::Active),
        (DOUBAO_SEED_2_0_CODE_PREVIEW_260215, ModelLifecycle::Active),
        (DOUBAO_SEED_EVOLVING, ModelLifecycle::RollingAlias),
    ];
    let mut models = Vec::with_capacity(entries.len() * 2);
    for (model, lifecycle) in entries {
        for scope in [chat_scope, responses_scope] {
            models.push(language_model_profile::<VolcengineProfileError>(
                model,
                scope,
                lifecycle.clone(),
                evidence.clone(),
            )?);
        }
    }
    Ok(models)
}

#[derive(Debug, Default)]
struct ArkChatCodecPolicy;

impl ChatCodecPolicy for ArkChatCodecPolicy {
    fn name(&self) -> &'static str {
        "ark-chat-2026-08"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        parse_options::<ArkChatOptions>(
            &extra,
            "ARK Chat options are invalid",
            "ARK Chat options are invalid",
        )?;
        Ok(chat_call(request, dialect, extra))
    }
}

#[derive(Debug, Default)]
struct ArkResponsesCodecPolicy;

impl ResponsesCodecPolicy for ArkResponsesCodecPolicy {
    fn name(&self) -> &'static str {
        "ark-responses-2026-08"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        mut extra: BTreeMap<String, Value>,
    ) -> Result<PreparedResponsesCall, Error> {
        let options: ArkResponsesOptions = parse_options(
            &extra,
            "ARK Responses options are invalid",
            "ARK Responses options are invalid",
        )?;
        let caching_enabled = options
            .caching
            .as_ref()
            .is_some_and(|caching| caching.r#type == ArkCachingType::Enabled);
        if caching_enabled && extra.contains_key("instructions") {
            return Err(invalid(
                "ARK Responses caching cannot be combined with instructions",
            ));
        }
        if caching_enabled && !options.native_tools.is_empty() {
            return Err(invalid(
                "ARK Responses caching cannot be combined with provider built-in tools",
            ));
        }
        let native_tools = encode_native_tools(
            &options.native_tools,
            ArkResponsesTool::as_value,
            "ARK Responses tool options are invalid",
        )?;
        extra.remove("native_tools");
        let mut prepared = responses_call(request, extra, native_tools);
        for (tool_type, header) in [
            ("image_process", ARK_BETA_IMAGE_PROCESS_HEADER),
            ("knowledge_search", ARK_BETA_KNOWLEDGE_SEARCH_HEADER),
            ("mcp", ARK_BETA_MCP_HEADER),
        ] {
            if prepared
                .native_tools
                .iter()
                .any(|tool| tool.get("type").and_then(Value::as_str) == Some(tool_type))
            {
                prepared.headers = option_header(
                    prepared.headers,
                    HeaderName::from_static(header),
                    HeaderValue::from_static("true"),
                    "ARK beta request header is invalid",
                )?;
            }
        }
        if prepared.headers.iter().next().is_some() {
            prepared.warnings.push(Warning::provider(
                "experimental_provider_tool",
                "ARK beta provider tool behavior may change",
            ));
        }
        Ok(prepared)
    }
}

#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum VolcengineProfileError {
    #[error("invalid Volcengine compatible profile: {0}")]
    Compatible(#[from] OpenAiCompatibleConfigError),
    #[error("invalid Volcengine model catalog: {0}")]
    Catalog(#[from] CatalogError),
    #[error("invalid Volcengine evidence profile: {0}")]
    Evidence(#[from] ProfileError),
    #[error("invalid ARK Chat dialect: {0}")]
    Dialect(#[from] DialectError),
    #[error("invalid Volcengine identifier: {0}")]
    Identifier(#[from] siumai_core::InvalidId),
    #[error("invalid Volcengine verification date: {0}")]
    VerificationDate(#[from] chrono::ParseError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volcengine::options::ArkCaching;
    use siumai_core::{ErrorKind, Message, MessageRole, ProviderOptions};

    #[test]
    fn responses_cache_rejects_instructions_before_transport() {
        let options = ArkResponsesOptions::new().with_caching(ArkCaching::enabled());
        let mut extra: BTreeMap<_, _> = ProviderOptions::typed(&options)
            .expect("options")
            .value()
            .clone()
            .into_iter()
            .collect();
        extra.insert(
            "instructions".to_string(),
            Value::String("system".to_string()),
        );

        let error = ArkResponsesCodecPolicy
            .prepare(
                &ModelId::new(DOUBAO_SEED_2_1_PRO_260628).expect("model"),
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                extra,
            )
            .expect_err("cache and instructions must be rejected");

        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}
