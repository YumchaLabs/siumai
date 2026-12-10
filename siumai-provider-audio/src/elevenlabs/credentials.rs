use std::fmt;
use std::sync::Arc;

use http::header::{HeaderName, HeaderValue};
use secrecy::{ExposeSecret, SecretString};
use siumai_core::ErrorKind;
use siumai_transport::AuthApplier;
use thiserror::Error;

use siumai_compat_core::auth::{HeaderAuth, MAX_CREDENTIAL_BYTES};

/// A redacted, statically validated ElevenLabs API key.
#[derive(Clone)]
pub struct ElevenLabsApiKey {
    secret: SecretString,
}

impl ElevenLabsApiKey {
    pub fn new(value: impl Into<String>) -> Self {
        Self {
            secret: SecretString::from(value.into()),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ElevenLabsCredentialError> {
        let value = self.secret.expose_secret();
        if value.trim().is_empty() {
            return Err(ElevenLabsCredentialError::Empty);
        }
        if value.len() > MAX_CREDENTIAL_BYTES {
            return Err(ElevenLabsCredentialError::TooLarge {
                maximum: MAX_CREDENTIAL_BYTES,
            });
        }
        HeaderValue::from_str(value).map_err(|_| ElevenLabsCredentialError::InvalidHeaderValue)?;
        Ok(())
    }
}

impl fmt::Debug for ElevenLabsApiKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ElevenLabsApiKey")
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

/// Explicit authentication material captured by one configured provider.
#[derive(Clone)]
pub enum ElevenLabsCredential {
    ApiKey(ElevenLabsApiKey),
}

impl ElevenLabsCredential {
    pub fn api_key(value: impl Into<String>) -> Self {
        Self::ApiKey(ElevenLabsApiKey::new(value))
    }

    pub(crate) fn validate(&self) -> Result<(), ElevenLabsCredentialError> {
        match self {
            Self::ApiKey(api_key) => api_key.validate(),
        }
    }

    pub(crate) fn into_auth(self) -> Arc<dyn AuthApplier> {
        match self {
            Self::ApiKey(api_key) => HeaderAuth {
                name: HeaderName::from_static("xi-api-key"),
                prefix: "",
                encoding_error: "ElevenLabs API key could not be encoded as a request header",
                conflict_kind: ErrorKind::Authentication,
                conflict_error: "ElevenLabs credential violates the transport contract",
            }
            .into_applier(api_key.secret),
        }
    }
}

impl fmt::Debug for ElevenLabsCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("ElevenLabsCredential")
            .field(&"ApiKey([REDACTED])")
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ElevenLabsCredentialError {
    #[error("ElevenLabs API key must not be empty")]
    Empty,
    #[error("ElevenLabs API key exceeds {maximum} bytes")]
    TooLarge { maximum: usize },
    #[error("ElevenLabs API key cannot be encoded as an HTTP header")]
    InvalidHeaderValue,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credentials_validate_synchronously_and_debug_is_redacted() {
        assert_eq!(
            ElevenLabsCredential::api_key(" ").validate(),
            Err(ElevenLabsCredentialError::Empty)
        );

        let credential = ElevenLabsCredential::api_key("canary-elevenlabs-secret");
        assert!(credential.validate().is_ok());
        assert!(!format!("{credential:?}").contains("canary-elevenlabs-secret"));
    }
}
