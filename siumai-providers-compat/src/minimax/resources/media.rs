use siumai_core::{Error, ErrorKind};

pub(super) fn decode_hex_audio(
    value: &str,
    kind: ErrorKind,
    message: &'static str,
) -> Result<Vec<u8>, Error> {
    let invalid = || Error::new(kind, message);
    let (pairs, remainder) = value.as_bytes().as_chunks::<2>();
    if pairs.is_empty() || !remainder.is_empty() {
        return Err(invalid());
    }
    let mut decoded = Vec::with_capacity(pairs.len());
    for &[high, low] in pairs {
        let high = hex_digit(high).ok_or_else(invalid)?;
        let low = hex_digit(low).ok_or_else(invalid)?;
        decoded.push((high << 4) | low);
    }
    Ok(decoded)
}

fn hex_digit(value: u8) -> Option<u8> {
    match value {
        b'0'..=b'9' => Some(value - b'0'),
        b'a'..=b'f' => Some(value - b'a' + 10),
        b'A'..=b'F' => Some(value - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_hex_keeps_the_callers_error_kind_and_message() {
        let message = "invalid audio";
        for encoded in ["", "0", "0g", "é"] {
            let error = decode_hex_audio(encoded, ErrorKind::ProtocolViolation, message)
                .expect_err("malformed audio must fail");
            assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
            assert_eq!(error.message(), message);
        }
    }
}
