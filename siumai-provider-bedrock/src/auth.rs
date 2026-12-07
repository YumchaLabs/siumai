use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::header::{AUTHORIZATION, HeaderValue};
use jiff::Timestamp;
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{Error, ErrorKind};
use siumai_transport::{
    AuthApplier, AuthContext, AuthRefresh, CredentialPatch, CredentialRevision, RequestBuildError,
};
use thiserror::Error as ThisError;

use crate::sigv4;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const BEARER_PREFIX: &str = "Bearer ";

/// Validated signing material supplied by a host credential source.
#[derive(Clone)]
pub struct BedrockSigV4Credentials {
    pub(crate) access_key_id: SecretString,
    pub(crate) secret_access_key: SecretString,
    pub(crate) session_token: Option<SecretString>,
}

impl BedrockSigV4Credentials {
    pub fn new(
        access_key_id: impl Into<SecretString>,
        secret_access_key: impl Into<SecretString>,
    ) -> Result<Self, BedrockCredentialError> {
        let credentials = Self {
            access_key_id: access_key_id.into(),
            secret_access_key: secret_access_key.into(),
            session_token: None,
        };
        credentials.validate()?;
        Ok(credentials)
    }

    pub fn with_session_token(
        mut self,
        token: impl Into<SecretString>,
    ) -> Result<Self, BedrockCredentialError> {
        let token = token.into();
        if !valid_visible(&token, MAX_HEADER_BYTES) {
            return Err(BedrockCredentialError::InvalidSessionToken);
        }
        self.session_token = Some(token);
        Ok(self)
    }

    fn validate(&self) -> Result<(), BedrockCredentialError> {
        let access = self.access_key_id.expose_secret();
        if access.is_empty()
            || access.len() > 128
            || !access.bytes().all(|byte| byte.is_ascii_alphanumeric())
        {
            return Err(BedrockCredentialError::InvalidAccessKeyId);
        }
        if !valid_visible(&self.secret_access_key, 1024) {
            return Err(BedrockCredentialError::InvalidSecretAccessKey);
        }
        Ok(())
    }
}

impl fmt::Debug for BedrockSigV4Credentials {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("BedrockSigV4Credentials([REDACTED])")
    }
}

/// Host-owned async source of session credentials, such as credentials from STS.
///
/// The source manages caching and expiry. Return a different non-secret revision
/// when the signing material changes. `AfterUnauthorized` identifies the
/// rejected revision when the transport can safely replay the operation.
#[async_trait]
pub trait BedrockCredentialSource: Send + Sync {
    async fn credentials(
        &self,
        refresh: AuthRefresh,
    ) -> Result<(BedrockSigV4Credentials, CredentialRevision), Error>;
}

/// Authentication configuration for one Amazon Bedrock endpoint.
#[derive(Clone)]
pub struct BedrockCredential(CredentialKind);

#[derive(Clone)]
enum CredentialKind {
    SigV4(BedrockSigV4Credentials),
    Source(Arc<dyn BedrockCredentialSource>),
    Bearer(SecretString),
    Unauthenticated,
}

impl BedrockCredential {
    /// Configure AWS SigV4. The provider builder validates the key pair.
    pub fn sigv4(
        access_key_id: impl Into<SecretString>,
        secret_access_key: impl Into<SecretString>,
    ) -> Self {
        Self(CredentialKind::SigV4(BedrockSigV4Credentials {
            access_key_id: access_key_id.into(),
            secret_access_key: secret_access_key.into(),
            session_token: None,
        }))
    }

    /// Add a session token to static SigV4 credentials.
    pub fn with_session_token(
        self,
        token: impl Into<SecretString>,
    ) -> Result<Self, BedrockCredentialError> {
        let CredentialKind::SigV4(credentials) = self.0 else {
            return Err(BedrockCredentialError::SessionTokenRequiresStaticSigV4);
        };
        Ok(Self(CredentialKind::SigV4(
            credentials.with_session_token(token)?,
        )))
    }

    pub fn sigv4_provider(source: Arc<dyn BedrockCredentialSource>) -> Self {
        Self(CredentialKind::Source(source))
    }

    /// Send an Amazon Bedrock API key as an HTTP bearer token.
    pub fn api_key(token: impl Into<SecretString>) -> Self {
        Self(CredentialKind::Bearer(token.into()))
    }

    /// Explicitly select unauthenticated HTTP for a custom endpoint.
    pub fn unauthenticated() -> Self {
        Self(CredentialKind::Unauthenticated)
    }

    pub(crate) fn requires_signing_region(&self) -> bool {
        matches!(self.0, CredentialKind::SigV4(_) | CredentialKind::Source(_))
    }

    pub(crate) fn is_unauthenticated(&self) -> bool {
        matches!(self.0, CredentialKind::Unauthenticated)
    }

    pub(crate) fn into_auth(
        self,
        region: Option<String>,
    ) -> Result<Arc<dyn AuthApplier>, BedrockCredentialError> {
        match &self.0 {
            CredentialKind::SigV4(credentials) => credentials.validate()?,
            CredentialKind::Bearer(token) => validate_bearer(token)?,
            _ => {}
        }
        Ok(Arc::new(BedrockAuth {
            credential: self.0,
            region,
        }))
    }
}

impl fmt::Debug for BedrockCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("BedrockCredential([REDACTED])")
    }
}

struct BedrockAuth {
    credential: CredentialKind,
    region: Option<String>,
}

impl BedrockAuth {
    fn sign(
        &self,
        context: &AuthContext<'_>,
        credentials: &BedrockSigV4Credentials,
    ) -> Result<CredentialPatch, BedrockCredentialError> {
        let region = self
            .region
            .as_deref()
            .ok_or(BedrockCredentialError::InvalidSigningRequest)?;
        sigv4::sign(context, region, credentials, Timestamp::now())
    }
}

#[async_trait]
impl AuthApplier for BedrockAuth {
    fn supports_refresh(&self) -> bool {
        matches!(self.credential, CredentialKind::Source(_))
    }

    async fn apply(
        &self,
        context: AuthContext<'_>,
        refresh: AuthRefresh,
    ) -> Result<CredentialPatch, Error> {
        let result = match &self.credential {
            CredentialKind::SigV4(credentials) => self.sign(&context, credentials),
            CredentialKind::Source(source) => {
                let (credentials, revision) =
                    source.credentials(refresh).await.map_err(|source| {
                        Error::new(
                            ErrorKind::Authentication,
                            "Bedrock credential source failed",
                        )
                        .with_source(source)
                    })?;
                self.sign(&context, &credentials)
                    .map(|patch| patch.with_revision(revision))
            }
            CredentialKind::Bearer(token) => bearer_patch(token),
            CredentialKind::Unauthenticated => Ok(CredentialPatch::new()),
        };
        result.map_err(|source| {
            Error::new(
                ErrorKind::Authentication,
                "Bedrock authentication could not be applied",
            )
            .with_source(source)
        })
    }
}

fn bearer_patch(token: &SecretString) -> Result<CredentialPatch, BedrockCredentialError> {
    let value = HeaderValue::from_str(&format!("{BEARER_PREFIX}{}", token.expose_secret()))
        .map_err(|_| BedrockCredentialError::InvalidApiKey)?;
    Ok(CredentialPatch::new().try_insert(AUTHORIZATION, value)?)
}

fn valid_visible(secret: &SecretString, maximum: usize) -> bool {
    let value = secret.expose_secret();
    !value.is_empty() && value.len() <= maximum && value.bytes().all(|byte| byte.is_ascii_graphic())
}

fn validate_bearer(secret: &SecretString) -> Result<(), BedrockCredentialError> {
    let value = secret.expose_secret();
    let unpadded = value.trim_end_matches('=');
    if value.len() > MAX_HEADER_BYTES - BEARER_PREFIX.len()
        || unpadded.is_empty()
        || !unpadded.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'+' | b'/')
        })
    {
        return Err(BedrockCredentialError::InvalidApiKey);
    }
    Ok(())
}

/// Sanitized credential configuration or signing error.
#[derive(Debug, ThisError)]
#[non_exhaustive]
pub enum BedrockCredentialError {
    #[error("the AWS access key ID is invalid")]
    InvalidAccessKeyId,
    #[error("the AWS secret access key is invalid")]
    InvalidSecretAccessKey,
    #[error("the AWS session token is invalid")]
    InvalidSessionToken,
    #[error("a static session token requires a static SigV4 key pair")]
    SessionTokenRequiresStaticSigV4,
    #[error("the Bedrock bearer API key is invalid")]
    InvalidApiKey,
    #[error("the Bedrock request has an invalid signing URL or header")]
    InvalidSigningRequest,
    #[error("Bedrock authentication conflicts with the transport contract: {0}")]
    Header(#[from] RequestBuildError),
}
