use std::fmt;
use std::sync::Arc;

use http::header::{AUTHORIZATION, HeaderName};
use secrecy::{ExposeSecret, SecretString};
use siumai_core::ErrorKind;
use siumai_transport::{AuthApplier, NoAuth};
use thiserror::Error as ThisError;

use crate::internal::auth::{HeaderAuth, valid_compatible_secret};

const API_KEY_HEADER: HeaderAuth = HeaderAuth {
    name: HeaderName::from_static("x-api-key"),
    prefix: "",
    encoding_error: "credential could not be encoded as a request header",
    conflict_kind: ErrorKind::Configuration,
    conflict_error: "credential header conflicts with the transport contract",
};

const BEARER_HEADER: HeaderAuth = HeaderAuth {
    name: AUTHORIZATION,
    prefix: "Bearer ",
    encoding_error: "credential could not be encoded as a request header",
    conflict_kind: ErrorKind::Configuration,
    conflict_error: "credential header conflicts with the transport contract",
};

/// Explicit authentication strategy for one compatible endpoint.
#[derive(Clone)]
pub enum AnthropicCompatibleCredential {
    ApiKey(SecretString),
    Bearer(SecretString),
    Unauthenticated,
}

impl AnthropicCompatibleCredential {
    pub fn api_key(value: impl Into<String>) -> Self {
        Self::ApiKey(SecretString::from(value.into()))
    }

    pub fn bearer(value: impl Into<String>) -> Self {
        Self::Bearer(SecretString::from(value.into()))
    }

    pub const fn unauthenticated() -> Self {
        Self::Unauthenticated
    }

    pub(crate) fn validate(&self) -> Result<(), CredentialError> {
        match self {
            Self::ApiKey(value) | Self::Bearer(value) => {
                valid_compatible_secret(value.expose_secret())
                    .then_some(())
                    .ok_or(CredentialError)
            }
            Self::Unauthenticated => Ok(()),
        }
    }

    pub(crate) fn into_auth(self) -> Arc<dyn AuthApplier> {
        match self {
            Self::ApiKey(value) => API_KEY_HEADER.into_applier(value),
            Self::Bearer(value) => BEARER_HEADER.into_applier(value),
            Self::Unauthenticated => Arc::new(NoAuth),
        }
    }
}

impl fmt::Debug for AnthropicCompatibleCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("AnthropicCompatibleCredential")
            .field(&match self {
                Self::ApiKey(_) => "ApiKey([REDACTED])",
                Self::Bearer(_) => "Bearer([REDACTED])",
                Self::Unauthenticated => "Unauthenticated",
            })
            .finish()
    }
}

/// Sanitized static-credential validation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ThisError)]
#[error("credential must be non-empty, bounded, and contain no control characters")]
pub struct CredentialError;
