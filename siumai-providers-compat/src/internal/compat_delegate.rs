//! Trait forwarding for branded providers and language model handles.

macro_rules! delegate_model_catalog {
    ($provider:ty, |$this:ident| $delegate:expr) => {
        #[async_trait::async_trait]
        impl siumai_core::RemoteModelCatalog for $provider {
            async fn list_models_page(
                &self,
                request: siumai_core::ModelListRequest,
                options: siumai_core::CallOptions,
            ) -> Result<siumai_core::ModelListPage, siumai_core::Error> {
                let $this = self;
                let engine: &crate::OpenAiCompatibleProvider = $delegate;
                engine.list_models_page(request, options).await
            }
        }
    };
}

pub(crate) use delegate_model_catalog;

// Resolve the relative deadline at the branded call boundary, before invoking the engine.
macro_rules! delegate_language_model {
    ($model:ty, |$this:ident| $delegate:expr) => {
        impl siumai_core::Model for $model {
            fn descriptor(&self) -> &siumai_core::ModelDescriptor {
                let $this = self;
                siumai_core::Model::descriptor($delegate)
            }
        }

        #[async_trait::async_trait]
        impl siumai_core::LanguageModel for $model {
            fn supports_tool_suppression(&self) -> bool {
                let $this = self;
                siumai_core::LanguageModel::supports_tool_suppression($delegate)
            }

            fn structured_output_schema_rules(&self) -> siumai_core::StructuredOutputSchemaRules {
                let $this = self;
                siumai_core::LanguageModel::structured_output_schema_rules($delegate)
            }

            async fn generate(
                &self,
                request: siumai_core::LanguageRequest,
                options: siumai_core::CallOptions,
            ) -> Result<siumai_core::LanguageResponse, siumai_core::Error> {
                let options = options
                    .resolve_deadline()
                    .map_err(siumai_core::Error::from)?;
                let $this = self;
                siumai_core::LanguageModel::generate($delegate, request, options).await
            }

            async fn stream(
                &self,
                request: siumai_core::LanguageRequest,
                options: siumai_core::CallOptions,
            ) -> Result<siumai_core::LanguageStream, siumai_core::Error> {
                let options = options
                    .resolve_deadline()
                    .map_err(siumai_core::Error::from)?;
                let $this = self;
                siumai_core::LanguageModel::stream($delegate, request, options).await
            }
        }
    };
}

pub(crate) use delegate_language_model;

#[cfg(any(
    feature = "alibaba",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
macro_rules! branded_credential {
    ($(#[$attribute:meta])* $name:ident) => {
        $(#[$attribute])*
        #[derive(Clone)]
        pub struct $name(crate::OpenAiCompatibleCredential);

        impl $name {
            pub fn api_key(value: impl Into<String>) -> Self {
                Self(crate::OpenAiCompatibleCredential::api_key(value))
            }

            pub fn dynamic(source: std::sync::Arc<dyn crate::DynamicCredentialSource>) -> Self {
                Self(crate::OpenAiCompatibleCredential::dynamic(source))
            }

            pub fn unauthenticated() -> Self {
                Self(crate::OpenAiCompatibleCredential::unauthenticated())
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.debug_tuple(stringify!($name)).field(&"[REDACTED]").finish()
            }
        }
    };
}

#[cfg(any(
    feature = "alibaba",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) use branded_credential;

#[cfg(any(feature = "alibaba", feature = "deepseek", feature = "minimax"))]
#[derive(Clone)]
pub(crate) enum DualLanguageModel {
    OpenAi(crate::OpenAiCompatibleLanguageModel),
    Messages(crate::AnthropicCompatibleLanguageModel),
}

#[cfg(any(feature = "alibaba", feature = "deepseek", feature = "minimax"))]
impl DualLanguageModel {
    pub(crate) fn as_model(&self) -> &dyn siumai_core::LanguageModel {
        match self {
            Self::OpenAi(model) => model,
            Self::Messages(model) => model,
        }
    }
}

use serde::Serialize;
use serde_json::Value;

use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleProviderBuilder};

pub(crate) fn with_mode_defaults<E: From<serde_json::Error>>(
    builder: OpenAiCompatibleProviderBuilder,
    mode: OpenAiCompatibleApiMode,
    defaults: &impl Serialize,
    invalid_shape: E,
) -> Result<OpenAiCompatibleProviderBuilder, E> {
    let Value::Object(options) = serde_json::to_value(defaults)? else {
        return Err(invalid_shape);
    };
    Ok(options.into_iter().fold(builder, |builder, (name, value)| {
        builder.with_default_option(mode, name, value)
    }))
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn with_chat_and_responses_defaults<E: From<serde_json::Error>>(
    builder: OpenAiCompatibleProviderBuilder,
    chat: &impl Serialize,
    responses: &impl Serialize,
    invalid_shape: impl Fn() -> E,
) -> Result<OpenAiCompatibleProviderBuilder, E> {
    let builder = with_mode_defaults(
        builder,
        OpenAiCompatibleApiMode::ChatCompletions,
        chat,
        invalid_shape(),
    )?;
    with_mode_defaults(
        builder,
        OpenAiCompatibleApiMode::Responses,
        responses,
        invalid_shape(),
    )
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn chat_and_responses_profile<E: From<crate::OpenAiCompatibleConfigError>>(
    provider: siumai_core::ProviderId,
    endpoint: siumai_transport::EndpointConfig,
    replay_domain: siumai_core::ReplayDomain,
    dialect: siumai_protocol_openai::chat_completions::ChatCompletionsDialect,
    verified: Option<
        impl FnOnce(siumai_core::ProviderId) -> Result<siumai_core::ProviderProfile, E>,
    >,
) -> Result<crate::OpenAiCompatibleProfile, E> {
    use crate::OpenAiCompatibleProfile;

    Ok(match verified {
        Some(build) => OpenAiCompatibleProfile::verified_chat_and_responses(
            build(provider)?,
            endpoint,
            dialect,
        )?
        .with_replay_domain(replay_domain)?,
        None => OpenAiCompatibleProfile::custom_chat_and_responses(
            provider,
            endpoint,
            replay_domain,
            dialect,
        )?,
    })
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn resolve_replay_domain<E: From<siumai_core::InvalidId>>(
    configured: Option<siumai_core::ReplayDomain>,
    provider_owned: bool,
    official_audience: &str,
    missing: E,
    mismatch: E,
) -> Result<siumai_core::ReplayDomain, E> {
    use siumai_core::{ReplayDomain, ReplayDomainId};

    let domain = match (configured, provider_owned) {
        (Some(domain), _) => domain,
        (None, true) => ReplayDomain::official(ReplayDomainId::new(official_audience)?),
        (None, false) => return Err(missing),
    };
    if domain.audience().is_official() != provider_owned {
        return Err(mismatch);
    }
    Ok(domain)
}
