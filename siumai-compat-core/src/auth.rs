//! Shared authentication for providers using static secret headers.

use std::sync::Arc;

use async_trait::async_trait;
use http::header::HeaderName;
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{Error, ErrorKind};
use siumai_transport::{
    AuthApplier, AuthContext, AuthRefresh, CredentialPatch, sensitive_prefixed_header_value,
};

pub const MAX_CREDENTIAL_BYTES: usize = 16 * 1024;

pub fn valid_compatible_secret(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_CREDENTIAL_BYTES && !value.chars().any(char::is_control)
}

pub struct HeaderAuth {
    pub name: HeaderName,
    pub prefix: &'static str,
    pub encoding_error: &'static str,
    pub conflict_kind: ErrorKind,
    pub conflict_error: &'static str,
}

impl HeaderAuth {
    pub fn into_applier(self, secret: SecretString) -> Arc<dyn AuthApplier> {
        Arc::new(StaticHeaderAuth {
            header: self,
            secret,
        })
    }

    pub fn patch(&self, secret: &SecretString) -> Result<CredentialPatch, Error> {
        let value = sensitive_prefixed_header_value(self.prefix, secret.expose_secret()).map_err(
            |source| Error::new(ErrorKind::Authentication, self.encoding_error).with_source(source),
        )?;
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
