use bytes::Bytes;
use serde_json::Value;
use siumai_core::{Error, ErrorKind};

use crate::json::json_size;
use crate::{
    DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_REQUEST_BODY_LIMIT_BYTES,
    DEFAULT_SSE_EVENT_LIMIT_BYTES,
};

pub(crate) fn check_request_body(body: &[u8]) -> Result<(), Error> {
    if body.len() > DEFAULT_REQUEST_BODY_LIMIT_BYTES {
        return Err(Error::new(
            ErrorKind::LimitExceeded,
            "request body exceeded the server byte limit",
        ));
    }
    Ok(())
}

pub(crate) fn bounded_json(value: Value, limit_message: &'static str) -> Result<Value, Error> {
    json_size(&value, DEFAULT_JSON_RESPONSE_LIMIT_BYTES).map_err(|source| {
        Error::new(ErrorKind::ResponseLimit, limit_message).with_source(source)
    })?;
    Ok(value)
}

pub(crate) fn bounded_frame(frame: Bytes, limit_message: &'static str) -> Result<Bytes, Error> {
    if frame.len() > DEFAULT_SSE_EVENT_LIMIT_BYTES {
        return Err(Error::new(ErrorKind::ResponseLimit, limit_message));
    }
    Ok(frame)
}

/// Allocation-free preflight for codecs that return already-framed bytes.
#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-sse",
    feature = "openai-responses-sse"
))]
#[derive(Clone, Copy)]
pub(crate) struct WireBudget {
    remaining: usize,
    message: &'static str,
}

#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-sse",
    feature = "openai-responses-sse"
))]
impl WireBudget {
    pub(crate) fn new(limit: usize, message: &'static str) -> Self {
        Self {
            remaining: limit,
            message,
        }
    }

    pub(crate) fn charge(&mut self, bytes: usize) -> Result<(), Error> {
        self.remaining = self
            .remaining
            .checked_sub(bytes)
            .ok_or_else(|| Error::new(ErrorKind::ResponseLimit, self.message))?;
        Ok(())
    }

    pub(crate) fn measure(&self, value: &(impl serde::Serialize + ?Sized)) -> Result<usize, Error> {
        json_size(value, self.remaining).map_err(|source| {
            Error::new(ErrorKind::ResponseLimit, self.message).with_source(source)
        })
    }

    pub(crate) fn json(&mut self, value: &(impl serde::Serialize + ?Sized)) -> Result<(), Error> {
        self.charge(self.measure(value)?)
    }

    #[cfg(any(feature = "openai-sse", feature = "openai-responses-sse"))]
    pub(crate) fn tool_arguments(&mut self, call: &siumai_core::ToolCall) -> Result<(), Error> {
        let bytes =
            crate::json::quoted_json_size(call.arguments(), self.remaining).map_err(|source| {
                Error::new(ErrorKind::ResponseLimit, self.message).with_source(source)
            })?;
        self.charge(bytes)
    }

    #[cfg(feature = "openai-responses-sse")]
    pub(crate) fn remaining(self) -> usize {
        self.remaining
    }
}

#[cfg(any(feature = "openai-sse", feature = "openai-responses-sse"))]
#[derive(Clone, Copy, Default)]
pub(crate) struct TextLanes {
    pub(crate) text: usize,
    pub(crate) reasoning: usize,
    pub(crate) refusal: usize,
}

#[cfg(feature = "openai-sse")]
impl TextLanes {
    pub(crate) fn remaining_part<'a>(
        &mut self,
        part: &'a siumai_core::ContentPart,
    ) -> Option<&'a str> {
        use siumai_core::ContentPart;

        match part {
            ContentPart::Text { text } => Some(unstreamed_text(text, &mut self.text)),
            ContentPart::Reasoning { text } => Some(unstreamed_text(text, &mut self.reasoning)),
            ContentPart::Refusal {
                reason: Some(reason),
            } => Some(unstreamed_text(reason, &mut self.refusal)),
            _ => None,
        }
    }
}

/// The codec compares the actual prefix and rejects mismatches before emitting a suffix.
#[cfg(any(feature = "gemini-sse", feature = "openai-sse"))]
pub(crate) fn unstreamed_text<'a>(text: &'a str, prefix_bytes: &mut usize) -> &'a str {
    let skipped = text.floor_char_boundary((*prefix_bytes).min(text.len()));
    *prefix_bytes -= skipped;
    &text[skipped..]
}
