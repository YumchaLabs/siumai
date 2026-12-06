//! Private helpers for bounded OpenAI response and SSE projection.

use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use serde::Serialize;
use serde_json::Value;
use siumai_core::{DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind, ModelId, ToolCall};

pub(crate) const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const MAX_SSE_EVENT_BYTES: usize = MAX_OUTPUT_BYTES;
pub(crate) const MAX_TOOL_CALLS: usize = 128;

static NEXT_RESPONSE_ID: AtomicU64 = AtomicU64::new(0);

pub(crate) fn generated_identity(prefix: &str) -> (String, u64) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let sequence = NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed);
    (
        format!("{prefix}{:x}-{sequence:x}", now.as_nanos()),
        now.as_secs(),
    )
}

pub(crate) fn validate_identifier(value: &str) -> Result<(), Error> {
    if value.len() > 512 {
        return Err(response_limit(
            "OpenAI output identifier exceeded its byte limit",
        ));
    }
    if value.trim().is_empty() || value.chars().any(char::is_control) {
        return Err(protocol_violation("OpenAI output identifier was invalid"));
    }
    Ok(())
}

#[cfg(feature = "openai-responses")]
pub(crate) fn validate_tool_identity(
    id: &str,
    name: &str,
    owner: &siumai_core::ExecutionOwner,
) -> Result<(), Error> {
    if !matches!(owner, siumai_core::ExecutionOwner::Local) {
        return Err(unsupported(
            "provider-owned activity cannot become a local OpenAI function call",
        ));
    }
    validate_identifier(id)?;
    if name.len() > 128 {
        return Err(response_limit(
            "OpenAI function name exceeded its byte limit",
        ));
    }
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(protocol_violation("OpenAI function name was invalid"));
    }
    Ok(())
}

pub(crate) fn model(value: &str) -> Result<ModelId, Error> {
    ModelId::new(value).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "OpenAI output model ID was invalid",
        )
        .with_source(source)
    })
}

pub(crate) fn serialize_tool_arguments(call: &ToolCall) -> Result<String, Error> {
    validate_identifier(call.id())?;
    let arguments = serde_json::to_string(call.arguments()).map_err(|source| {
        Error::new(
            ErrorKind::Internal,
            "could not serialize canonical tool arguments",
        )
        .with_source(source)
    })?;
    if arguments.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
        return Err(response_limit(
            "OpenAI function arguments exceeded the per-call byte limit",
        ));
    }
    if !crate::bounds::within_json_depth(arguments.as_bytes()) {
        return Err(protocol_violation(
            "OpenAI function arguments exceeded the wire JSON nesting limit",
        ));
    }
    Ok(arguments)
}

pub(crate) fn charge_bytes(
    current: usize,
    additional: usize,
    limit: usize,
) -> Result<usize, Error> {
    current
        .checked_add(additional)
        .filter(|total| *total <= limit)
        .ok_or_else(|| response_limit("OpenAI output exceeded its byte limit"))
}

pub(crate) fn json_size(value: &impl Serialize, maximum: usize) -> Result<usize, Error> {
    write_json(io::sink(), value, maximum)
}

pub(crate) fn sse_frame(event: Option<&str>, value: &Value) -> Result<Bytes, Error> {
    let mut frame = Vec::new();
    if let Some(event) = event {
        frame.extend_from_slice(b"event: ");
        frame.extend_from_slice(event.as_bytes());
        frame.push(b'\n');
    }
    frame.extend_from_slice(b"data: ");
    let maximum = MAX_SSE_EVENT_BYTES - frame.len() - 2;
    write_json(&mut frame, value, maximum)?;
    frame.extend_from_slice(b"\n\n");
    Ok(Bytes::from(frame))
}

fn write_json(output: impl Write, value: &impl Serialize, maximum: usize) -> Result<usize, Error> {
    let mut writer = BoundedJsonWriter {
        output,
        remaining: maximum,
    };
    serde_json::to_writer(&mut writer, value).map_err(|source| {
        response_limit("OpenAI output exceeded its encoded JSON byte limit").with_source(source)
    })?;
    Ok(maximum - writer.remaining)
}

struct BoundedJsonWriter<W> {
    output: W,
    remaining: usize,
}

impl<W: Write> Write for BoundedJsonWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.remaining {
            return Err(io::Error::other("JSON exceeded the byte limit"));
        }
        let written = self.output.write(bytes)?;
        self.remaining -= written;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}

pub(crate) fn protocol_violation(message: &'static str) -> Error {
    Error::protocol_violation(message)
}

#[cfg(feature = "openai-responses")]
pub(crate) fn unsupported(message: &'static str) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

pub(crate) fn response_limit(message: &'static str) -> Error {
    Error::new(ErrorKind::ResponseLimit, message)
}
