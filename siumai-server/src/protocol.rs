use std::io;

use bytes::Bytes;
use serde_json::Value;
use siumai_core::{Error, ErrorKind};

use crate::json::write_bounded_json;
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

pub(crate) fn bounded_json(
    value: Value,
    output: impl io::Write,
    limit_message: &'static str,
) -> Result<Value, Error> {
    write_bounded_json(&value, output, DEFAULT_JSON_RESPONSE_LIMIT_BYTES).map_err(|source| {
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
