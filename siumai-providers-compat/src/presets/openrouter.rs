//! OpenRouter Chat Completions with app attribution and typed routing controls.
//!
//! Request fields verified on 2026-12-07 against the [chat API], [provider routing],
//! [message transforms], and [usage accounting] documentation.
//!
//! [chat API]: https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion
//! [provider routing]: https://openrouter.ai/docs/features/provider-routing
//! [message transforms]: https://openrouter.ai/docs/guides/features/message-transforms
//! [usage accounting]: https://openrouter.ai/blog/announcements/smarter-charts-inline-svgs-and-live-usage-accounting/

use std::sync::Arc;

use http::header::{HeaderName, HeaderValue};
use secrecy::{ExposeSecret, SecretString};
use siumai_protocol_openai::chat_completions::{ChatCompletionsDialect, WireFieldName};
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings, RequestHeaders};

use crate::openai_compatible::instance_profile;
use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProvider};

use super::{PresetConfigError, optional_env};

mod options;
pub use options::{
    OpenRouterDataCollection, OpenRouterMaxPrice, OpenRouterOptions, OpenRouterProviderPreferences,
    OpenRouterProviderSort, OpenRouterQuantization, OpenRouterReasoningConfig, OpenRouterSortBy,
    OpenRouterSortPartition,
};

fn tool_suppression_error(model: &str) -> Option<&'static str> {
    if model.ends_with(":online") {
        Some("OpenRouter :online models cannot disable server-side web search")
    } else if model.contains("@preset/") {
        Some("OpenRouter saved presets can configure server-side tools")
    } else {
        None
    }
}

/// Default OpenRouter API base URL.
pub const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// Environment variable containing the OpenRouter API key.
pub const ENV_API_KEY: &str = "OPENROUTER_API_KEY";

preset_provider!(
    /// OpenRouter language provider.
    OpenRouterProvider,
    OpenRouterProviderBuilder
);

impl OpenRouterProvider {
    pub const DEFAULT_BASE_URL: &str = DEFAULT_BASE_URL;
    pub const ENV_API_KEY: &str = ENV_API_KEY;

    /// Configure the default endpoint with a caller-supplied API key.
    pub fn with_api_key(api_key: impl Into<String>) -> Result<Self, PresetConfigError> {
        Self::builder().with_api_key(api_key).build()
    }
}

/// Builder for OpenRouter credentials and optional app attribution.
#[derive(Debug, Default)]
pub struct OpenRouterProviderBuilder {
    base_url: Option<SecretString>,
    endpoint: Option<EndpointConfig>,
    api_key: Option<SecretString>,
    chat_dialect: Option<ChatCompletionsDialect>,
    http_transport_settings: ProviderHttpTransportSettings,
    site_url: Option<SecretString>,
    app_name: Option<SecretString>,
}

impl OpenRouterProviderBuilder {
    /// Load `OPENROUTER_API_KEY` before configuring optional attribution.
    pub fn from_env() -> Result<Self, PresetConfigError> {
        let key =
            optional_env(ENV_API_KEY)?.ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        Ok(Self::default().with_api_key(key))
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(SecretString::from(api_key.into()));
        self
    }

    /// Replace the preset with a caller-controlled base URL.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(SecretString::from(base_url.into()));
        self.endpoint = None;
        self
    }

    /// Replace the default endpoint with an explicit [`EndpointConfig`]
    /// (for example LAN, Docker, Tailscale, or internal HTTPS gateways).
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.endpoint = Some(endpoint);
        self.base_url = None;
        self
    }

    /// Override the Chat Completions compatibility dialect for OpenRouter.
    pub fn with_chat_dialect(mut self, dialect: ChatCompletionsDialect) -> Self {
        self.chat_dialect = Some(dialect);
        self
    }

    /// Send the application URL in the `HTTP-Referer` header.
    pub fn with_site_url(mut self, site_url: impl Into<String>) -> Self {
        self.site_url = Some(SecretString::from(site_url.into()));
        self
    }

    /// Send the application name in the `X-Title` header.
    pub fn with_app_name(mut self, app_name: impl Into<String>) -> Self {
        self.app_name = Some(SecretString::from(app_name.into()));
        self
    }

    /// Apply settings to the provider's shared stateless HTTP transport.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    /// Validate configuration and build the provider without a network call.
    pub fn build(self) -> Result<OpenRouterProvider, PresetConfigError> {
        let api_key = self
            .api_key
            .filter(|key| !key.expose_secret().trim().is_empty())
            .ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        let endpoint = match self.endpoint {
            Some(endpoint) => endpoint,
            None => {
                let base_url = self
                    .base_url
                    .as_ref()
                    .map_or(DEFAULT_BASE_URL, ExposeSecret::expose_secret);
                EndpointConfig::public_or_loopback(base_url)?
            }
        };
        let mut headers = RequestHeaders::new();
        let attribution = [
            (
                "HTTP-Referer",
                HeaderName::from_static("http-referer"),
                self.site_url,
            ),
            ("X-Title", HeaderName::from_static("x-title"), self.app_name),
        ];
        for (name, header, value) in attribution {
            if let Some(value) = value {
                let mut value = HeaderValue::from_str(value.expose_secret()).map_err(|source| {
                    PresetConfigError::InvalidAttributionHeader { name, source }
                })?;
                value.set_sensitive(true);
                headers = headers.try_insert(header, value)?;
            }
        }
        let default_dialect = ChatCompletionsDialect::openai_compatible()
            .with_replayable_reasoning_details_field(
                WireFieldName::new("reasoning_details").expect("static wire field name"),
            )
            .expect("static reasoning_details dialect");
        let profile = instance_profile(
            "openrouter",
            endpoint,
            OpenAiCompatibleApiMode::ChatCompletions,
        )?
        .with_chat_dialect(self.chat_dialect.unwrap_or(default_dialect))
        .with_chat_codec_policy(Arc::new(options::OpenRouterChatCodec(headers)))
        .with_tool_suppression_check(|model| tool_suppression_error(model.as_str()));
        let credential = OpenAiCompatibleCredential::api_key(api_key.expose_secret());
        Ok(OpenRouterProvider(
            OpenAiCompatibleProvider::builder(profile, credential)
                .with_http_transport_settings(self.http_transport_settings)
                .build()?,
        ))
    }
}
