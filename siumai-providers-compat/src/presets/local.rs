macro_rules! local_preset {
    ($(#[$doc:meta])* $provider:ident, $builder:ident, $name:literal, $url:literal, $base_url_env:literal, $api_key_env:literal) => {
        use secrecy::{ExposeSecret, SecretString};
        use siumai_protocol_openai::chat_completions::ChatCompletionsDialect;
        use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings};

        use crate::openai_compatible::instance_profile;
        use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProvider};

        use super::{PresetConfigError, optional_env};

        /// Default base URL for the local server's compatible API.
        pub const DEFAULT_BASE_URL: &str = $url;
        /// Optional environment variable containing the full compatible API base URL.
        pub const ENV_BASE_URL: &str = $base_url_env;
        /// Optional environment variable containing a bearer credential.
        pub const ENV_API_KEY: &str = $api_key_env;

        preset_provider!($(#[$doc])* $provider, $builder);

        impl $provider {
            pub const DEFAULT_BASE_URL: &str = DEFAULT_BASE_URL;
            pub const ENV_BASE_URL: &str = ENV_BASE_URL;
            pub const ENV_API_KEY: &str = ENV_API_KEY;

            /// Use the default loopback server without authentication.
            pub fn local() -> Result<Self, PresetConfigError> {
                Self::builder().build()
            }
        }

        /// Configure the local or remote Chat Completions runtime.
        #[derive(Debug, Default)]
        pub struct $builder {
            base_url: Option<SecretString>,
            endpoint: Option<EndpointConfig>,
            api_key: Option<SecretString>,
            chat_dialect: Option<ChatCompletionsDialect>,
            http_transport_settings: ProviderHttpTransportSettings,
        }

        impl $builder {
            /// Load the optional base URL and API key from the process environment.
            pub fn from_env() -> Result<Self, PresetConfigError> {
                Ok(Self {
                    base_url: optional_env(ENV_BASE_URL)?.map(SecretString::from),
                    api_key: optional_env(ENV_API_KEY)?.map(SecretString::from),
                    ..Self::default()
                })
            }

            /// Replace the default URL with a full compatible API base URL.
            pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
                self.base_url = Some(SecretString::from(base_url.into()));
                self.endpoint = None;
                self
            }

            /// Replace the default endpoint with an explicit [`EndpointConfig`]
            /// (for example LAN, Docker, Tailscale, or internal HTTPS servers).
            pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
                self.endpoint = Some(endpoint);
                self.base_url = None;
                self
            }

            /// Enable bearer authentication for this server.
            pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
                self.api_key = Some(SecretString::from(api_key.into()));
                self
            }

            /// Override the Chat Completions compatibility dialect for this server.
            pub fn with_chat_dialect(mut self, dialect: ChatCompletionsDialect) -> Self {
                self.chat_dialect = Some(dialect);
                self
            }

            /// Apply settings to the provider's shared HTTP transport.
            pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
                self.http_transport_settings = settings;
                self
            }

            /// Validate the settings and construct the provider without a network call.
            pub fn build(self) -> Result<$provider, PresetConfigError> {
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
                let profile = instance_profile(
                    $name,
                    endpoint,
                    OpenAiCompatibleApiMode::ChatCompletions,
                )?
                .with_tool_suppression(true);
                let profile = match self.chat_dialect {
                    Some(dialect) => profile.with_chat_dialect(dialect),
                    None => profile,
                };
                let credential = self.api_key.as_ref().map_or_else(
                    OpenAiCompatibleCredential::unauthenticated,
                    |key| OpenAiCompatibleCredential::api_key(key.expose_secret()),
                );
                Ok($provider(
                    OpenAiCompatibleProvider::builder(profile, credential)
                        .with_http_transport_settings(self.http_transport_settings)
                        .build()?,
                ))
            }
        }
    };
}
