//! Secret-safe reads of provider configuration from the environment.

use std::env::{self, VarError};

/// The platform error can retain the original value, which may be a secret.
pub struct NonUnicode;

pub fn read(name: &str) -> Result<Option<String>, NonUnicode> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(VarError::NotPresent) => Ok(None),
        Err(VarError::NotUnicode(_)) => Err(NonUnicode),
    }
}

pub fn read_nonblank(name: &str) -> Result<Option<String>, NonUnicode> {
    read(name).map(|value| value.filter(|value| !value.trim().is_empty()))
}

pub fn nonblank(name: &str) -> Option<String> {
    read_nonblank(name).ok().flatten()
}
