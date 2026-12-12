use siumai_core::ProviderOptionError;

use super::OpenAiToolCaller;

pub(super) const MAX_TEXT_CHARS: usize = 16 * 1024;
pub(super) const MAX_ID_CHARS: usize = 512;
const MAX_DOMAIN_COUNT: usize = 100;

pub(super) fn validate_domains(path: &str, domains: &[String]) -> Result<(), ProviderOptionError> {
    if domains.len() > MAX_DOMAIN_COUNT {
        return Err(rejected(path, "domain filters must not exceed 100 entries"));
    }
    for domain in domains {
        validate_text(path, domain, 253)?;
        if domain.contains('/') || domain.contains(':') {
            return Err(rejected(path, "domains must omit an URL scheme and path"));
        }
    }
    Ok(())
}

pub(super) fn validate_callers(callers: &[OpenAiToolCaller]) -> Result<(), ProviderOptionError> {
    let mut seen = std::collections::BTreeSet::new();
    for caller in callers {
        if !seen.insert(*caller) {
            return Err(rejected(
                "tools.allowed_callers",
                "allowed callers must be unique",
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_text(
    path: impl Into<String>,
    value: &str,
    max_chars: usize,
) -> Result<(), ProviderOptionError> {
    if value.is_empty() || value != value.trim() || value.chars().any(char::is_control) {
        return Err(rejected(
            path,
            "value must be non-empty, trimmed, and control-free",
        ));
    }
    if value.chars().count() > max_chars {
        return Err(rejected(
            path,
            format!("value must not exceed {max_chars} characters"),
        ));
    }
    Ok(())
}

pub(super) fn validate_control_free(
    path: impl Into<String>,
    value: &str,
    max_chars: usize,
) -> Result<(), ProviderOptionError> {
    if value.chars().any(char::is_control) || value.chars().count() > max_chars {
        return Err(rejected(
            path,
            format!("value must be control-free and not exceed {max_chars} characters"),
        ));
    }
    Ok(())
}

pub(super) fn rejected(path: impl Into<String>, reason: impl Into<String>) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.into(),
        reason: reason.into(),
    }
}
