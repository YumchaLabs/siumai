//! Azure OpenAI v1 and deployment-scoped Chat Completions preset.

use std::sync::Arc;

use async_trait::async_trait;
use http::header::{HeaderName, HeaderValue};
use secrecy::{ExposeSecret, SecretString};
use siumai_transport::{AuthApplier, AuthContext, AuthRefresh, CredentialPatch, EndpointError};
use url::Url;

use crate::openai_compatible::{endpoint_for_url, instance_profile};
use crate::{OpenAiCompatibleApiMode, OpenAiCompatibleProvider};

use super::{PresetConfigError, optional_env};

/// Environment variable containing the Azure OpenAI API key.
pub const ENV_API_KEY: &str = "AZURE_OPENAI_API_KEY";
/// Environment variable declaring the caller's Azure OpenAI resource endpoint.
pub const ENV_ENDPOINT: &str = "AZURE_OPENAI_ENDPOINT";
const LEGACY_API_VERSION: &str = "2024-10-21";
const MAX_API_KEY_BYTES: usize = 16 * 1024;

preset_provider!(
    /// Azure OpenAI language provider. Use the Azure deployment name as the model ID.
    AzureOpenAiProvider,
    AzureOpenAiProviderBuilder
);

impl AzureOpenAiProvider {
    pub const ENV_API_KEY: &str = ENV_API_KEY;
    pub const ENV_ENDPOINT: &str = ENV_ENDPOINT;

    /// Use a caller-supplied key with the endpoint from `AZURE_OPENAI_ENDPOINT`.
    pub fn with_api_key(api_key: impl Into<String>) -> Result<Self, PresetConfigError> {
        let endpoint =
            optional_env(ENV_ENDPOINT)?.ok_or(PresetConfigError::MissingSetting(ENV_ENDPOINT))?;
        Self::builder()
            .with_endpoint(endpoint)
            .with_api_key(api_key)
            .build()
    }
}

/// Builder for one Azure OpenAI resource or an explicit deployment base URL.
#[derive(Debug, Default)]
pub struct AzureOpenAiProviderBuilder {
    endpoint: Option<SecretString>,
    api_key: Option<SecretString>,
}

impl AzureOpenAiProviderBuilder {
    /// Load `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` from the environment.
    pub fn from_env() -> Result<Self, PresetConfigError> {
        let endpoint =
            optional_env(ENV_ENDPOINT)?.ok_or(PresetConfigError::MissingSetting(ENV_ENDPOINT))?;
        let key =
            optional_env(ENV_API_KEY)?.ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        Ok(Self::default().with_endpoint(endpoint).with_api_key(key))
    }

    /// Accept the resource origin, a full `/openai/v1` base, or `/openai/deployments/{deployment}`.
    /// A deployment base defaults to `api-version=2024-10-21` when the query omits it.
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(SecretString::from(endpoint.into()));
        self
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(SecretString::from(api_key.into()));
        self
    }

    /// Validate the Azure endpoint and credentials before any request is sent.
    pub fn build(self) -> Result<AzureOpenAiProvider, PresetConfigError> {
        let endpoint = self
            .endpoint
            .ok_or(PresetConfigError::MissingSetting(ENV_ENDPOINT))?;
        let key = self
            .api_key
            .ok_or(PresetConfigError::MissingSetting(ENV_API_KEY))?;
        let key = key.expose_secret();
        if key.trim().is_empty() || key.len() > MAX_API_KEY_BYTES {
            return Err(PresetConfigError::InvalidAzureApiKey);
        }
        let key = HeaderValue::from_str(key).map_err(|_| PresetConfigError::InvalidAzureApiKey)?;
        let patch = CredentialPatch::new().try_insert(HeaderName::from_static("api-key"), key)?;
        let url = azure_base_url(endpoint.expose_secret())?;
        let profile = instance_profile(
            "azure-openai",
            endpoint_for_url(url.as_str())?,
            OpenAiCompatibleApiMode::ChatCompletions,
        )?;
        let provider =
            OpenAiCompatibleProvider::builder_with_auth(profile, Arc::new(AzureApiKeyAuth(patch)))
                .build()?;
        Ok(AzureOpenAiProvider(provider))
    }
}

fn azure_base_url(endpoint: &str) -> Result<Url, PresetConfigError> {
    let mut url = Url::parse(endpoint).map_err(|_| EndpointError::InvalidUrl)?;
    let path = url.path().trim_end_matches('/');
    match path {
        "" | "/openai" => url.set_path("/openai/v1"),
        "/openai/v1" => {}
        _ if path
            .strip_prefix("/openai/deployments/")
            .is_some_and(|deployment| !deployment.is_empty() && !deployment.contains('/')) =>
        {
            if !url.query_pairs().any(|(name, _)| name == "api-version") {
                url.query_pairs_mut()
                    .append_pair("api-version", LEGACY_API_VERSION);
            }
        }
        _ => return Err(PresetConfigError::InvalidAzureEndpoint),
    }
    Ok(url)
}

struct AzureApiKeyAuth(CredentialPatch);

#[async_trait]
impl AuthApplier for AzureApiKeyAuth {
    async fn apply(
        &self,
        _context: AuthContext<'_>,
        _refresh: AuthRefresh,
    ) -> Result<CredentialPatch, siumai_core::Error> {
        Ok(self.0.clone())
    }
}
