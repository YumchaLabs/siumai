//! Host-authenticated trust identity for server tool-approval boundaries.

use std::fmt;

use thiserror::Error;

const MAX_CONTEXT_VALUE_BYTES: usize = 4096;

/// Host-authenticated actor identity used by server routes to authorize local tools.
///
/// This type intentionally cannot be deserialized. Remote requests may carry
/// similarly named fields, but trusted host code must authenticate them before
/// constructing this value.
#[derive(Clone, PartialEq, Eq)]
pub struct TrustIdentity {
    issuer: String,
    audience: String,
    subject: String,
    tenant: String,
}

impl TrustIdentity {
    pub fn new(
        issuer: impl Into<String>,
        audience: impl Into<String>,
        subject: impl Into<String>,
        tenant: impl Into<String>,
    ) -> Result<Self, TrustContextBuildError> {
        let identity = Self {
            issuer: issuer.into(),
            audience: audience.into(),
            subject: subject.into(),
            tenant: tenant.into(),
        };
        validate_context_value("issuer", &identity.issuer, MAX_CONTEXT_VALUE_BYTES)?;
        validate_context_value("audience", &identity.audience, MAX_CONTEXT_VALUE_BYTES)?;
        validate_context_value("subject", &identity.subject, MAX_CONTEXT_VALUE_BYTES)?;
        validate_context_value("tenant", &identity.tenant, MAX_CONTEXT_VALUE_BYTES)?;
        Ok(identity)
    }

    pub fn issuer(&self) -> &str {
        &self.issuer
    }

    pub fn audience(&self) -> &str {
        &self.audience
    }

    pub fn subject(&self) -> &str {
        &self.subject
    }

    pub fn tenant(&self) -> &str {
        &self.tenant
    }
}

impl fmt::Debug for TrustIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TrustIdentity")
            .field("contents", &"<redacted>")
            .finish()
    }
}

/// Invalid host trust identity field.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum TrustContextBuildError {
    #[error("trust context field `{field}` must not be empty")]
    EmptyField { field: &'static str },
    #[error("trust context field `{field}` exceeds {maximum} bytes")]
    FieldTooLarge { field: &'static str, maximum: usize },
    #[error("trust context field `{field}` must not contain control characters")]
    ControlCharacter { field: &'static str },
    #[error("trust context field `{field}` must not have leading or trailing whitespace")]
    UntrimmedField { field: &'static str },
}

fn validate_context_value(
    field: &'static str,
    value: &str,
    maximum: usize,
) -> Result<(), TrustContextBuildError> {
    if value.is_empty() {
        return Err(TrustContextBuildError::EmptyField { field });
    }
    if value.len() > maximum {
        return Err(TrustContextBuildError::FieldTooLarge { field, maximum });
    }
    if value.chars().any(char::is_control) {
        return Err(TrustContextBuildError::ControlCharacter { field });
    }
    if value.trim() != value {
        return Err(TrustContextBuildError::UntrimmedField { field });
    }
    Ok(())
}

pub use crate::engine::{ApprovalContinuation, ApprovalSuspension};
