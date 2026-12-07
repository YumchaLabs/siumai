#[cfg(any(
    feature = "together",
    feature = "fireworks",
    feature = "perplexity",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
))]
macro_rules! bearer_preset {
    ($(#[$doc:meta])* $provider:ident, $builder:ident, $name:literal, $url:literal, $env:literal, $tool_suppression:literal $(, $chat_target:literal)? $(; $codec:expr)?) => {
        preset_provider!($(#[$doc])* $provider, $builder);
        bearer_preset_builder!(
            $provider, $builder, $name, $url, $env, $tool_suppression, $provider
            $(, $chat_target)? $(; $codec)?
        );
    };
}

macro_rules! bearer_preset_builder {
    ($provider:ident, $builder:ident, $name:literal, $url:literal, $env:literal, $tool_suppression:literal, $construct:path $(, $chat_target:literal)? $(; $codec:expr)?) => {
        use siumai_transport::ProviderHttpTransportSettings;

        use crate::openai_compatible::instance_profile;
        use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProvider};
        use super::{PresetConfigError, optional_env};

        /// Default base URL for the compatible API.
        pub const DEFAULT_BASE_URL: &str = $url;
        /// Environment variable containing the provider API key.
        pub const ENV_API_KEY: &str = $env;

        impl $provider {
            pub const DEFAULT_BASE_URL: &str = DEFAULT_BASE_URL;
            pub const ENV_API_KEY: &str = ENV_API_KEY;

            /// Configure the default endpoint with a caller-supplied API key.
            pub fn with_api_key(api_key: impl Into<String>) -> Result<Self, PresetConfigError> {
                Self::builder().with_api_key(api_key).build()
            }
        }

        /// Builder for the provider's compatible API preset.
        #[derive(Debug, Default)]
        pub struct $builder {
            base_url: Option<secrecy::SecretString>,
            api_key: Option<secrecy::SecretString>,
            http_transport_settings: ProviderHttpTransportSettings,
        }

        impl $builder {
            /// Load the preset API key from the environment.
            pub fn from_env() -> Result<Self, PresetConfigError> {
                let api_key = optional_env(ENV_API_KEY)?
                    .ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
                Ok(Self::default().with_api_key(api_key))
            }

            pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
                self.api_key = Some(secrecy::SecretString::from(api_key.into()));
                self
            }

            /// Replace the default endpoint with a caller-controlled base URL.
            pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
                self.base_url = Some(secrecy::SecretString::from(base_url.into()));
                self
            }

            /// Apply settings to the provider's shared HTTP transport.
            pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
                self.http_transport_settings = settings;
                self
            }

            /// Validate the credential and construct the provider without a network call.
            pub fn build(self) -> Result<$provider, PresetConfigError> {
                use secrecy::ExposeSecret;

                let api_key = self.api_key
                    .filter(|key| !key.expose_secret().trim().is_empty())
                    .ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
                let base_url = self.base_url.as_ref().map_or(DEFAULT_BASE_URL, ExposeSecret::expose_secret);
                let profile = instance_profile(
                    $name,
                    siumai_transport::EndpointConfig::public_or_loopback(base_url)?,
                    OpenAiCompatibleApiMode::ChatCompletions,
                )?
                .with_tool_suppression($tool_suppression && base_url == DEFAULT_BASE_URL);
                $(let profile = profile.with_chat_codec_policy(std::sync::Arc::new($codec));)?
                let credential = OpenAiCompatibleCredential::api_key(api_key.expose_secret());
                let builder = OpenAiCompatibleProvider::builder(profile, credential)
                    .with_http_transport_settings(self.http_transport_settings);
                $(let builder = builder.with_chat_target($chat_target);)?
                Ok($construct(builder.build()?))
            }
        }
    };
}
