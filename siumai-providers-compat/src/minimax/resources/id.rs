use std::fmt;

use serde::de::{self, Visitor};

/// Positive signed-64-bit IDs accept integers and decimal strings on input.
pub(super) struct PositiveIdCodec<E> {
    pub(super) expectation: &'static str,
    pub(super) zero: E,
    pub(super) out_of_range: E,
    pub(super) invalid_decimal: E,
}

impl<E: Copy> PositiveIdCodec<E> {
    pub(super) fn validate_unsigned(&self, value: u64) -> Result<u64, E> {
        match value {
            0 => Err(self.zero),
            value if value > i64::MAX as u64 => Err(self.out_of_range),
            value => Ok(value),
        }
    }

    pub(super) fn validate_signed(&self, value: i64) -> Result<u64, E> {
        self.validate_unsigned(u64::try_from(value).map_err(|_| self.out_of_range)?)
    }

    pub(super) fn parse(&self, value: &str) -> Result<u64, E> {
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(self.invalid_decimal);
        }
        self.validate_unsigned(value.parse::<u64>().map_err(|_| self.out_of_range)?)
    }
}

impl<E: Copy + fmt::Display> Visitor<'_> for &PositiveIdCodec<E> {
    type Value = u64;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.expectation)
    }

    fn visit_u64<D: de::Error>(self, value: u64) -> Result<u64, D> {
        self.validate_unsigned(value).map_err(D::custom)
    }

    fn visit_i64<D: de::Error>(self, value: i64) -> Result<u64, D> {
        self.validate_signed(value).map_err(D::custom)
    }

    fn visit_str<D: de::Error>(self, value: &str) -> Result<u64, D> {
        self.parse(value).map_err(D::custom)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{from_value, json};

    use crate::minimax::resources::{
        MinimaxFileId, MinimaxFileIdError, MinimaxSpeechTaskId, MinimaxSpeechTaskIdError,
    };

    #[test]
    fn numeric_ids_keep_their_type_specific_serde_errors() {
        use MinimaxFileIdError as File;
        use MinimaxSpeechTaskIdError as Task;

        for (wire, file_error, task_error) in [
            (json!(0), File::Zero, Task::Zero),
            (json!(-1), File::OutOfRange, Task::OutOfRange),
            (
                json!(i64::MAX as u64 + 1),
                File::OutOfRange,
                Task::OutOfRange,
            ),
            (
                json!("18446744073709551616"),
                File::OutOfRange,
                Task::OutOfRange,
            ),
            (json!("+42"), File::InvalidDecimal, Task::InvalidDecimal),
        ] {
            assert_eq!(
                from_value::<MinimaxFileId>(wire.clone())
                    .unwrap_err()
                    .to_string(),
                file_error.to_string()
            );
            assert_eq!(
                from_value::<MinimaxSpeechTaskId>(wire)
                    .unwrap_err()
                    .to_string(),
                task_error.to_string()
            );
        }
        assert_eq!(
            from_value::<MinimaxFileId>(json!(i64::MAX)).unwrap().get(),
            i64::MAX as u64
        );
        assert_eq!(
            from_value::<MinimaxSpeechTaskId>(json!(i64::MAX))
                .unwrap()
                .get(),
            i64::MAX as u64
        );
    }
}
