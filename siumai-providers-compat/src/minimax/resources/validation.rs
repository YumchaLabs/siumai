use std::ops::RangeInclusive;

use siumai_core::{Error, ErrorKind, ModelId};

pub(super) fn invalid_input(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

pub(super) fn protocol_error(message: &'static str) -> Error {
    Error::new(ErrorKind::Protocol, message)
}

pub(super) fn protocol_violation(message: &'static str) -> Error {
    Error::new(ErrorKind::ProtocolViolation, message)
}

pub(super) fn validated_model_id(
    model: impl Into<String>,
    message: &'static str,
) -> Result<ModelId, Error> {
    ModelId::new(model.into()).map_err(|source| invalid_input(message).with_source(source))
}

pub(super) fn validate_non_empty(value: &str, message: &'static str) -> Result<(), Error> {
    if value.trim().is_empty() {
        return Err(invalid_input(message));
    }
    Ok(())
}

pub(super) fn validate_character_count(
    value: &str,
    range: RangeInclusive<usize>,
    message: &'static str,
) -> Result<(), Error> {
    if !range.contains(&value.chars().count()) {
        return Err(invalid_input(message));
    }
    Ok(())
}

pub(super) fn is_bounded_control_free(value: &str, maximum_bytes: usize) -> bool {
    value.len() <= maximum_bytes && !value.chars().any(char::is_control)
}

pub(super) fn is_bounded_nonblank(value: &str, maximum_bytes: usize) -> bool {
    !value.trim().is_empty() && is_bounded_control_free(value, maximum_bytes)
}

pub(super) fn is_bounded_trimmed(value: &str, maximum_bytes: usize) -> bool {
    !value.is_empty() && value == value.trim() && is_bounded_control_free(value, maximum_bytes)
}
