//! Ollama's OpenAI-compatible Chat Completions preset.

use secrecy::{ExposeSecret, SecretString};
use siumai_protocol_openai::chat_completions::ChatCompletionsDialect;
use siumai_transport::{EndpointConfig, EndpointError, ProviderHttpTransportSettings};
use url::Url;

use crate::openai_compatible::instance_profile;
use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProvider};

use super::{PresetConfigError, optional_env};

/// Default OpenAI-compatible API base URL on the local Ollama server.
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:11434/v1";
/// Optional environment variable containing the full compatible API base URL.
pub const ENV_BASE_URL: &str = "OLLAMA_BASE_URL";
/// Optional environment variable containing the Ollama server address.
pub const ENV_HOST: &str = "OLLAMA_HOST";
/// Optional environment variable containing a bearer credential.
pub const ENV_API_KEY: &str = "OLLAMA_API_KEY";

preset_provider!(
    /// Ollama language provider with optional authentication.
    OllamaProvider,
    OllamaProviderBuilder
);

impl OllamaProvider {
    pub const DEFAULT_BASE_URL: &str = DEFAULT_BASE_URL;
    pub const ENV_API_KEY: &str = ENV_API_KEY;

    /// Use the default loopback server with no authentication.
    pub fn local() -> Result<Self, PresetConfigError> {
        Self::builder().build()
    }
}

/// Builder for an Ollama Chat Completions runtime.
#[derive(Debug, Default)]
pub struct OllamaProviderBuilder {
    base_url: Option<SecretString>,
    endpoint: Option<EndpointConfig>,
    api_key: Option<SecretString>,
    chat_dialect: Option<ChatCompletionsDialect>,
    http_transport_settings: ProviderHttpTransportSettings,
}

impl OllamaProviderBuilder {
    /// Load optional `OLLAMA_BASE_URL` / `OLLAMA_HOST` and `OLLAMA_API_KEY` from the environment.
    pub fn from_env() -> Result<Self, PresetConfigError> {
        let base_url = match optional_env(ENV_BASE_URL)? {
            Some(base_url) => Some(base_url),
            None => optional_env(ENV_HOST)?
                .map(compatible_host_url)
                .transpose()?,
        };
        Ok(Self {
            base_url: base_url.map(SecretString::from),
            api_key: optional_env(ENV_API_KEY)?.map(SecretString::from),
            ..Self::default()
        })
    }

    /// Replace the default URL with a full OpenAI-compatible API base URL.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(SecretString::from(base_url.into()));
        self.endpoint = None;
        self
    }

    /// Replace the default endpoint with an explicit [`EndpointConfig`]
    /// (for example LAN, Docker, Tailscale, or internal HTTPS Ollama gateways).
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.endpoint = Some(endpoint);
        self.base_url = None;
        self
    }

    /// Enable bearer authentication for a server or gateway that requires it.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(SecretString::from(api_key.into()));
        self
    }

    /// Override the Chat Completions compatibility dialect for this server.
    pub fn with_chat_dialect(mut self, dialect: ChatCompletionsDialect) -> Self {
        self.chat_dialect = Some(dialect);
        self
    }

    /// Apply settings to the provider's shared stateless HTTP transport.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    /// Construct the configured provider without contacting Ollama.
    pub fn build(self) -> Result<OllamaProvider, PresetConfigError> {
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
        let profile =
            instance_profile("ollama", endpoint, OpenAiCompatibleApiMode::ChatCompletions)?
                .with_tool_suppression(true);
        let profile = match self.chat_dialect {
            Some(dialect) => profile.with_chat_dialect(dialect),
            None => profile,
        };
        let credential = self
            .api_key
            .as_ref()
            .map_or_else(OpenAiCompatibleCredential::unauthenticated, |key| {
                OpenAiCompatibleCredential::api_key(key.expose_secret())
            });
        Ok(OllamaProvider(
            OpenAiCompatibleProvider::builder(profile, credential)
                .with_http_transport_settings(self.http_transport_settings)
                .build()?,
        ))
    }
}

fn compatible_host_url(host: String) -> Result<String, EndpointError> {
    let host = host.trim();
    let has_scheme = host
        .split_once("://")
        .is_some_and(|(scheme, _)| !scheme.contains(['/', '\\', '?', '#']));
    let authority = host.split(['/', '\\', '?', '#']).next().unwrap_or_default();
    let host_and_port = authority.rsplit('@').next().unwrap_or_default();
    // Url::parse drops explicit default ports. A bracketed IPv6 host on its own ends in ']'.
    let has_port = host_and_port
        .rsplit_once(':')
        .is_some_and(|(_, port)| !port.is_empty() && !port.ends_with(']'));
    let host = if has_scheme {
        host.to_owned()
    } else {
        format!("http://{host}")
    };
    let mut url = Url::parse(&host).map_err(|_| EndpointError::InvalidUrl)?;
    if !has_scheme && !has_port && url.port().is_none() {
        url.set_port(Some(11434))
            .map_err(|_| EndpointError::InvalidUrl)?;
    }
    let path = url.path().trim_end_matches('/');
    if !path.ends_with("/v1") {
        url.set_path(&format!("{path}/v1"));
    }
    Ok(url.into())
}

#[cfg(test)]
mod tests {
    use super::compatible_host_url;

    #[test]
    fn ollama_host_accepts_authority_and_url_without_duplicating_v1() {
        for (host, expected) in [
            ("localhost", "http://localhost:11434/v1"),
            ("[::1]", "http://[::1]:11434/v1"),
            ("localhost:80", "http://localhost/v1"),
            ("127.0.0.1:80", "http://127.0.0.1/v1"),
            ("[::1]:80", "http://[::1]/v1"),
            ("localhost:80/prefix", "http://localhost/prefix/v1"),
            ("[::1]:8000", "http://[::1]:8000/v1"),
            (
                "https://relay.example/ollama/",
                "https://relay.example/ollama/v1",
            ),
            ("http://localhost:11434/v1/", "http://localhost:11434/v1/"),
        ] {
            assert_eq!(compatible_host_url(host.to_owned()).unwrap(), expected);
        }
    }
}
