use std::sync::Arc;

use async_trait::async_trait;
use http::header::{HeaderName, HeaderValue};
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{Error, ErrorKind};
use siumai_transport::{AuthApplier, AuthContext, AuthRefresh, CredentialPatch};

pub(crate) const MAX_CREDENTIAL_BYTES: usize = 16 * 1024;

#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
pub(crate) fn valid_compatible_secret(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_CREDENTIAL_BYTES && !value.chars().any(char::is_control)
}

pub(crate) struct HeaderAuth {
    pub(crate) name: HeaderName,
    pub(crate) prefix: &'static str,
    pub(crate) encoding_error: &'static str,
    pub(crate) conflict_kind: ErrorKind,
    pub(crate) conflict_error: &'static str,
}

impl HeaderAuth {
    pub(crate) fn into_applier(self, secret: SecretString) -> Arc<dyn AuthApplier> {
        Arc::new(StaticHeaderAuth {
            header: self,
            secret,
        })
    }

    pub(crate) fn patch(&self, secret: &SecretString) -> Result<CredentialPatch, Error> {
        let secret = secret.expose_secret();
        let value = if self.prefix.is_empty() {
            HeaderValue::from_str(secret)
        } else {
            HeaderValue::from_str(&format!("{}{secret}", self.prefix))
        }
        .map_err(|source| {
            Error::new(ErrorKind::Authentication, self.encoding_error).with_source(source)
        })?;
        CredentialPatch::new()
            .try_insert(self.name.clone(), value)
            .map_err(|source| {
                Error::new(self.conflict_kind, self.conflict_error).with_source(source)
            })
    }
}

struct StaticHeaderAuth {
    header: HeaderAuth,
    secret: SecretString,
}

#[async_trait]
impl AuthApplier for StaticHeaderAuth {
    async fn apply(
        &self,
        _context: AuthContext<'_>,
        _refresh: AuthRefresh,
    ) -> Result<CredentialPatch, Error> {
        self.header.patch(&self.secret)
    }
}
