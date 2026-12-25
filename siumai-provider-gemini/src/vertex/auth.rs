use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use http::header::{AUTHORIZATION, HeaderName};
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{Error, ErrorKind};
use siumai_transport::{
    AuthApplier, AuthContext, AuthRefresh, CredentialPatch, CredentialRevision, RequestBuildError,
    sensitive_bearer_header_value, sensitive_header_value,
};
use thiserror::Error as ThisError;

const MAX_CREDENTIAL_HEADER_BYTES: usize = 16 * 1024;
const BEARER_PREFIX: &str = "Bearer ";

/// A validated, redacted Google OAuth 2.0 bearer access token.
#[derive(Clone)]
pub struct VertexGeminiAccessToken(SecretString);

impl VertexGeminiAccessToken {
    pub fn new(token: impl Into<SecretString>) -> Result<Self, VertexGeminiCredentialError> {
        let token = token.into();
        let value = token.expose_secret();
        let unpadded = value.trim_end_matches('=');
        if unpadded.is_empty()
            || value.len() > MAX_CREDENTIAL_HEADER_BYTES - BEARER_PREFIX.len()
            || !unpadded.bytes().all(|byte| {
                byte.is_ascii_alphanumeric()
                    || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'+' | b'/')
            })
        {
            return Err(VertexGeminiCredentialError::InvalidAccessToken);
        }
        Ok(Self(token))
    }

    fn patch(&self) -> Result<CredentialPatch, VertexGeminiCredentialError> {
        let value = sensitive_bearer_header_value(self.0.expose_secret())
            .map_err(|_| VertexGeminiCredentialError::InvalidAccessToken)?;
        Ok(CredentialPatch::new().try_insert(AUTHORIZATION, value)?)
    }
}

impl fmt::Debug for VertexGeminiAccessToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("VertexGeminiAccessToken([REDACTED])")
    }
}

/// Host-supplied async source for short-lived Google OAuth 2.0 access tokens.
///
/// The transport calls the source when authenticating a request. The source owns
/// token caching and refresh, including any Application Default Credentials flow.
#[async_trait]
pub trait VertexGeminiTokenSource: Send + Sync {
    async fn token(&self) -> Result<VertexGeminiAccessToken, Error>;
}

/// Authentication for a Vertex Gemini publisher endpoint.
#[derive(Clone)]
#[non_exhaustive]
pub enum VertexGeminiCredential {
    AccessToken(SecretString),
    Dynamic(Arc<dyn VertexGeminiTokenSource>),
    ExpressApiKey(SecretString),
}

impl VertexGeminiCredential {
    pub fn access_token(token: impl Into<SecretString>) -> Self {
        Self::AccessToken(token.into())
    }

    pub fn dynamic(source: Arc<dyn VertexGeminiTokenSource>) -> Self {
        Self::Dynamic(source)
    }

    pub fn express_api_key(key: impl Into<SecretString>) -> Self {
        Self::ExpressApiKey(key.into())
    }

    /// Validate static credentials and prepare an auth applier. Supplying this
    /// applier to a custom endpoint explicitly trusts that endpoint with the credential.
    pub fn into_auth(self) -> Result<Arc<dyn AuthApplier>, VertexGeminiCredentialError> {
        let auth = match self {
            Self::AccessToken(value) => {
                VertexGeminiAuth::Bearer(VertexGeminiAccessToken::new(value)?)
            }
            Self::Dynamic(source) => VertexGeminiAuth::Dynamic {
                source,
                revision: AtomicU64::new(1),
            },
            Self::ExpressApiKey(key) => {
                validate_api_key(&key)?;
                VertexGeminiAuth::ApiKey(key)
            }
        };
        Ok(Arc::new(auth))
    }
}

impl fmt::Debug for VertexGeminiCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::AccessToken(_) => "VertexGeminiCredential::AccessToken([REDACTED])",
            Self::Dynamic(_) => "VertexGeminiCredential::Dynamic([REDACTED])",
            Self::ExpressApiKey(_) => "VertexGeminiCredential::ExpressApiKey([REDACTED])",
        })
    }
}

enum VertexGeminiAuth {
    Bearer(VertexGeminiAccessToken),
    Dynamic {
        source: Arc<dyn VertexGeminiTokenSource>,
        revision: AtomicU64,
    },
    ApiKey(SecretString),
}

#[async_trait]
impl AuthApplier for VertexGeminiAuth {
    fn supports_refresh(&self) -> bool {
        matches!(self, Self::Dynamic { .. })
    }

    async fn apply(
        &self,
        _context: AuthContext<'_>,
        refresh: AuthRefresh,
    ) -> Result<CredentialPatch, Error> {
        match self {
            Self::Bearer(token) => token.patch(),
            Self::ApiKey(key) => api_key_patch(key),
            Self::Dynamic { source, revision } => {
                let generation = match refresh {
                    AuthRefresh::Current => revision.load(Ordering::Acquire),
                    AuthRefresh::AfterUnauthorized { .. } => {
                        revision.fetch_add(1, Ordering::AcqRel).saturating_add(1)
                    }
                };
                source
                    .token()
                    .await
                    .map_err(|source| {
                        Error::new(
                            ErrorKind::Authentication,
                            "Vertex Gemini token source failed",
                        )
                        .with_source(source)
                    })?
                    .patch()
                    .map(|patch| patch.with_revision(CredentialRevision::new(generation)))
            }
        }
        .map_err(|source| {
            Error::new(
                ErrorKind::Authentication,
                "Vertex Gemini credential could not be applied",
            )
            .with_source(source)
        })
    }
}

fn validate_api_key(key: &SecretString) -> Result<(), VertexGeminiCredentialError> {
    let value = key.expose_secret();
    if value.is_empty()
        || value.len() > MAX_CREDENTIAL_HEADER_BYTES
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(VertexGeminiCredentialError::InvalidApiKey);
    }
    Ok(())
}

fn api_key_patch(key: &SecretString) -> Result<CredentialPatch, VertexGeminiCredentialError> {
    let value = sensitive_header_value(key.expose_secret())
        .map_err(|_| VertexGeminiCredentialError::InvalidApiKey)?;
    Ok(CredentialPatch::new().try_insert(HeaderName::from_static("x-goog-api-key"), value)?)
}

/// Sanitized failure to prepare a Vertex credential.
#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum VertexGeminiCredentialError {
    #[error(
        "Vertex access token must be a valid bearer token fitting a 16 KiB authorization value"
    )]
    InvalidAccessToken,
    #[error("Vertex Express Mode API key must be a non-empty ASCII key of at most 16 KiB")]
    InvalidApiKey,
    #[error("Vertex authentication conflicts with the transport contract: {0}")]
    Header(#[from] RequestBuildError),
}
