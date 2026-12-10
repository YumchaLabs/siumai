use std::{fmt, io};

use serde::Serialize;

const MAX_JSON_DEPTH: usize = 128;

/// Failure to encode JSON or a complete SSE data frame within the server limits.
#[derive(thiserror::Error)]
#[non_exhaustive]
pub enum JsonEncodingError {
    #[error("encoded response exceeded the limit of {limit_bytes} bytes")]
    LimitExceeded { limit_bytes: usize },
    #[error("encoded response exceeded the JSON nesting limit")]
    NestingLimit,
    #[error("response JSON could not be serialized")]
    Serialization(#[source] serde_json::Error),
}

impl fmt::Debug for JsonEncodingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, formatter)
    }
}

pub(crate) fn json_size(
    value: &(impl Serialize + ?Sized),
    limit: usize,
) -> Result<usize, JsonEncodingError> {
    let mut writer = BoundedJsonWriter::new(limit, None);
    writer.write_json(value)?;
    Ok(writer.len)
}

/// Size of compact JSON when carried inside a wire JSON string.
#[cfg(any(feature = "openai-sse", feature = "openai-responses-sse"))]
pub(crate) fn quoted_json_size(
    value: &(impl Serialize + ?Sized),
    limit: usize,
) -> Result<usize, JsonEncodingError> {
    let mut writer = BoundedJsonWriter::new(limit, None);
    writer.quote_json = true;
    writer.append(b"\"")?;
    writer.write_json(value)?;
    writer.append(b"\"")?;
    Ok(writer.len)
}

#[cfg(any(feature = "axum", test))]
pub(crate) fn bounded_json_vec(
    value: &(impl Serialize + ?Sized),
    limit: usize,
) -> Result<Vec<u8>, JsonEncodingError> {
    let mut output = Vec::new();
    BoundedJsonWriter::new(limit, Some(&mut output)).write_json(value)?;
    Ok(output)
}

#[cfg(any(feature = "axum", feature = "ui-stream", test))]
pub(crate) fn bounded_sse_frame(
    event: Option<&str>,
    value: &(impl Serialize + ?Sized),
    limit: usize,
) -> Result<Vec<u8>, JsonEncodingError> {
    let mut output = Vec::new();
    BoundedJsonWriter::new(limit, Some(&mut output)).write_sse_frame(event, value)?;
    Ok(output)
}

pub(crate) fn sse_frame_size(
    event: &str,
    value: &(impl Serialize + ?Sized),
    limit: usize,
) -> Result<usize, JsonEncodingError> {
    let mut writer = BoundedJsonWriter::new(limit, None);
    writer.write_sse_frame(Some(event), value)?;
    Ok(writer.len)
}

struct BoundedJsonWriter<'a> {
    output: Option<&'a mut Vec<u8>>,
    len: usize,
    limit: usize,
    depth: usize,
    in_string: bool,
    escaped: bool,
    quote_json: bool,
    failure: Option<JsonEncodingError>,
}

impl<'a> BoundedJsonWriter<'a> {
    fn write_sse_frame(
        &mut self,
        event: Option<&str>,
        value: &(impl Serialize + ?Sized),
    ) -> Result<(), JsonEncodingError> {
        let limit = self.limit;
        // Reserve the delimiter in the same budget as the event and data lines.
        self.check_space(b"\n\n".len())?;
        self.limit -= b"\n\n".len();
        let result = (|| {
            if let Some(event) = event {
                self.append(b"event: ")?;
                self.append(event.as_bytes())?;
                self.append(b"\n")?;
            }
            self.append(b"data: ")?;
            self.write_json(value)
        })();
        self.limit = limit;
        result.map_err(|error| match error {
            JsonEncodingError::LimitExceeded { .. } => {
                JsonEncodingError::LimitExceeded { limit_bytes: limit }
            }
            error => error,
        })?;
        self.append(b"\n\n")
    }

    fn new(limit: usize, output: Option<&'a mut Vec<u8>>) -> Self {
        Self {
            output,
            len: 0,
            limit,
            depth: 0,
            in_string: false,
            escaped: false,
            quote_json: false,
            failure: None,
        }
    }

    fn check_space(&self, bytes: usize) -> Result<(), JsonEncodingError> {
        if bytes > self.limit - self.len {
            return Err(JsonEncodingError::LimitExceeded {
                limit_bytes: self.limit,
            });
        }
        Ok(())
    }

    fn append(&mut self, bytes: &[u8]) -> Result<(), JsonEncodingError> {
        self.check_space(bytes.len())?;
        self.len += bytes.len();
        if let Some(output) = &mut self.output {
            if self.len > output.capacity() {
                let capacity = output.capacity().saturating_mul(2).max(128);
                let capacity = capacity.max(self.len).min(self.limit);
                output.reserve_exact(capacity - output.len());
            }
            output.extend_from_slice(bytes);
        }
        Ok(())
    }

    fn write_json(&mut self, value: &(impl Serialize + ?Sized)) -> Result<(), JsonEncodingError> {
        serde_json::to_writer(&mut *self, value).map_err(|error| {
            self.failure
                .take()
                .unwrap_or(JsonEncodingError::Serialization(error))
        })
    }

    fn check_depth(&mut self, bytes: &[u8]) -> Result<(), JsonEncodingError> {
        // Compact JSON reaches the writer before serde descends into the next container.
        for &byte in bytes {
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
            } else {
                match byte {
                    b'"' => self.in_string = true,
                    b'[' | b'{' => {
                        self.depth += 1;
                        if self.depth >= MAX_JSON_DEPTH {
                            return Err(JsonEncodingError::NestingLimit);
                        }
                    }
                    b']' | b'}' => self.depth = self.depth.saturating_sub(1),
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

impl io::Write for BoundedJsonWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let result = (|| {
            self.check_space(bytes.len())?;
            self.check_depth(bytes)?;
            if self.quote_json {
                // Compact JSON has no literal control bytes. Inside a JSON string,
                // quotes and backslashes each require one additional byte.
                let charged = bytes.len().saturating_add(
                    bytes
                        .iter()
                        .filter(|&&byte| matches!(byte, b'"' | b'\\'))
                        .count(),
                );
                self.check_space(charged)?;
                self.len += charged;
                Ok(())
            } else {
                self.append(bytes)
            }
        })();
        if let Err(error) = result {
            self.failure = Some(error);
            return Err(io::Error::other("bounded JSON write failed"));
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use serde::ser::SerializeSeq;

    use super::*;

    struct ManyStrings<'a>(&'a Cell<usize>);

    impl Serialize for ManyStrings<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            // A large logical payload without constructing it in memory.
            let mut seq = serializer.serialize_seq(None)?;
            for _ in 0..1_000_000 {
                self.0.set(self.0.get() + 1);
                seq.serialize_element("0123456789")?;
            }
            seq.end()
        }
    }

    #[test]
    fn oversized_json_stops_serializing_and_keeps_buffer_capacity_bounded() {
        let visited = Cell::new(0);
        let mut output = Vec::new();
        let limit = 35;
        let error = BoundedJsonWriter::new(limit, Some(&mut output))
            .write_json(&ManyStrings(&visited))
            .unwrap_err();

        assert!(matches!(
            error,
            JsonEncodingError::LimitExceeded { limit_bytes: 35 }
        ));
        assert_eq!(visited.get(), 3);
        assert!(output.capacity() <= limit);
    }

    #[test]
    fn sse_budget_counts_escaping_and_the_complete_frame() {
        let value = "\n\0";
        let expected = b"event: test\ndata: \"\\n\\u0000\"\n\n";
        assert_eq!(
            bounded_sse_frame(Some("test"), &value, expected.len()).unwrap(),
            expected
        );
        assert!(matches!(
            bounded_sse_frame(Some("test"), &value, expected.len() - 1),
            Err(JsonEncodingError::LimitExceeded { .. })
        ));
        let visited = Cell::new(0);
        assert!(bounded_sse_frame(None, &ManyStrings(&visited), 35).is_err());
        assert_eq!(visited.get(), 3);
    }

    #[test]
    fn json_depth_checks_ignore_delimiters_in_strings() {
        let text = "[\"{]\\".repeat(MAX_JSON_DEPTH);
        let json = bounded_json_vec(&text, 4096).unwrap();
        assert_eq!(serde_json::from_slice::<String>(&json).unwrap(), text);
        let nested = (0..MAX_JSON_DEPTH).fold(serde_json::Value::Null, |value, _| {
            serde_json::Value::Array(vec![value])
        });
        assert!(matches!(
            json_size(&nested, 4096),
            Err(JsonEncodingError::NestingLimit)
        ));
    }
}
