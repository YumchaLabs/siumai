//! Validation helpers used by the vendor resource APIs in this crate.

#[cfg(any(feature = "volcengine", feature = "xai"))]
use base64::Engine as _;
#[cfg(any(
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_core::{Error, ErrorKind};

#[cfg(any(feature = "volcengine", feature = "xai"))]
pub(crate) fn decode_base64(value: &str, message: &'static str) -> Result<bytes::Bytes, Error> {
    base64::engine::general_purpose::STANDARD
        .decode(value)
        .map(bytes::Bytes::from)
        .map_err(|source| Error::new(ErrorKind::Protocol, message).with_source(source))
}

#[cfg(any(
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
fn is_bounded_text(value: &str, maximum: usize) -> bool {
    !value.trim().is_empty() && value.len() <= maximum && !value.chars().any(char::is_control)
}

#[cfg(any(feature = "groq", feature = "xai"))]
pub(crate) fn validate_text(
    value: &str,
    maximum: usize,
    message: &'static str,
) -> Result<(), Error> {
    if !is_bounded_text(value, maximum) {
        return Err(Error::new(ErrorKind::InvalidInput, message));
    }
    Ok(())
}

#[cfg(any(feature = "groq", feature = "volcengine", feature = "xai"))]
pub(crate) fn is_https_without_credentials(url: &url::Url) -> bool {
    url.scheme() == "https"
        && url.host_str().is_some()
        && url.username().is_empty()
        && url.password().is_none()
}

#[cfg(any(feature = "moonshotai", feature = "volcengine"))]
pub(crate) fn is_trimmed_text(value: &str, maximum: usize) -> bool {
    value == value.trim() && is_bounded_text(value, maximum)
}

#[cfg(any(feature = "moonshotai", feature = "volcengine"))]
pub(crate) fn validate_resource_id(
    value: &str,
    maximum: usize,
    message: &'static str,
) -> Result<(), Error> {
    if !is_trimmed_text(value, maximum) || value.contains('/') {
        return Err(Error::new(ErrorKind::InvalidInput, message));
    }
    Ok(())
}

#[cfg(feature = "xai")]
pub(crate) fn validate_ascii_id(
    value: &str,
    maximum: usize,
    message: &'static str,
) -> Result<(), Error> {
    if value.is_empty()
        || value.len() > maximum
        || value
            .chars()
            .any(|character| !character.is_ascii_alphanumeric() && !matches!(character, '-' | '_'))
    {
        return Err(Error::new(ErrorKind::InvalidInput, message));
    }
    Ok(())
}
