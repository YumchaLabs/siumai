//! OpenRouter Chat Completions preset with app attribution headers.

use http::header::{HeaderName, HeaderValue};
use secrecy::{ExposeSecret, SecretString};
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings, RequestHeaders};

use crate::openai_compatible::instance_profile;
use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProvider};

use super::{PresetConfigError, optional_env};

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
    api_key: Option<SecretString>,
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
        let base_url = self
            .base_url
            .as_ref()
            .map_or(DEFAULT_BASE_URL, ExposeSecret::expose_secret);
        let endpoint = EndpointConfig::public_or_loopback(base_url)?;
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
        let profile = instance_profile(
            "openrouter",
            endpoint,
            OpenAiCompatibleApiMode::ChatCompletions,
        )?
        .with_chat_headers(headers)
        .with_tool_suppression_check(|model| {
            model
                .as_str()
                .ends_with(":online")
                .then_some("OpenRouter :online models cannot disable server-side web search")
        });
        let credential = OpenAiCompatibleCredential::api_key(api_key.expose_secret());
        Ok(OpenRouterProvider(
            OpenAiCompatibleProvider::builder(profile, credential)
                .with_http_transport_settings(self.http_transport_settings)
                .build()?,
        ))
    }
}
