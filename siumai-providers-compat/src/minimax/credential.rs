use std::fmt;
use std::sync::Arc;

use http::header::{AUTHORIZATION, HeaderValue};
use secrecy::{ExposeSecret, SecretString};
use siumai_core::ErrorKind;
use siumai_transport::{AuthApplier, NoAuth};
use thiserror::Error as ThisError;

use siumai_compat_core::auth::{HeaderAuth, MAX_CREDENTIAL_BYTES};

const BEARER_HEADER: HeaderAuth = HeaderAuth {
    name: AUTHORIZATION,
    prefix: "Bearer ",
    encoding_error: "MiniMax credential could not be encoded as an authorization header",
    conflict_kind: ErrorKind::Configuration,
    conflict_error: "MiniMax credential conflicts with the transport contract",
};

/// Static MiniMax bearer credential shared by all provider protocol engines.
#[derive(Clone)]
pub struct MinimaxCredential {
    secret: Option<SecretString>,
}

impl MinimaxCredential {
    pub fn api_key(value: impl Into<String>) -> Self {
        Self {
            secret: Some(SecretString::from(value.into())),
        }
    }

    pub const fn unauthenticated() -> Self {
        Self { secret: None }
    }

    pub(crate) const fn is_unauthenticated(&self) -> bool {
        self.secret.is_none()
    }

    pub(crate) fn into_auth(self) -> Result<Arc<dyn AuthApplier>, MinimaxCredentialError> {
        match self.secret {
            Some(secret) => {
                validate_secret(secret.expose_secret())?;
                Ok(BEARER_HEADER.into_applier(secret))
            }
            None => Ok(Arc::new(NoAuth)),
        }
    }
}

impl fmt::Debug for MinimaxCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("MinimaxCredential")
            .field(&if self.secret.is_some() {
                "Bearer([REDACTED])"
            } else {
                "Unauthenticated"
            })
            .finish()
    }
}

fn validate_secret(value: &str) -> Result<(), MinimaxCredentialError> {
    if value.trim().is_empty()
        || value != value.trim()
        || value.len() > MAX_CREDENTIAL_BYTES
        || HeaderValue::from_str(value).is_err()
    {
        return Err(MinimaxCredentialError);
    }
    Ok(())
}

/// Sanitized MiniMax static-credential validation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ThisError)]
#[error("credential must be non-empty, bounded, and contain no invalid header characters")]
pub struct MinimaxCredentialError;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credential_debug_never_exposes_secret() {
        let credential = MinimaxCredential::api_key("secret-canary");
        let debug = format!("{credential:?}");
        assert!(debug.contains("REDACTED"));
        assert!(!debug.contains("secret-canary"));
    }

    #[test]
    fn invalid_static_credentials_are_rejected_before_transport_construction() {
        for value in ["", " token", "token ", "line\nbreak"] {
            assert!(MinimaxCredential::api_key(value).into_auth().is_err());
        }
    }
}
