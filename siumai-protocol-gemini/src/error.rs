//! Bounded Google RPC error-envelope decoding (`error.status` and `google.rpc.RetryInfo`).

use std::time::Duration;

use serde_json::Value;
use siumai_core::{ErrorKind, MAX_RETRY_AFTER_HINT, ResponseDiagnostics};

const MAX_ERROR_DETAILS: usize = 32;
const MAX_STATUS_BYTES: usize = 128;
const RETRY_INFO_TYPE: &str = "type.googleapis.com/google.rpc.RetryInfo";

/// Sanitized, matchable metadata extracted from a Google RPC error envelope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoogleRpcErrorMetadata {
    status: Option<String>,
    retry_after: Option<Duration>,
    retry_after_conflict: bool,
}

impl GoogleRpcErrorMetadata {
    /// Return the canonical Google RPC status string (e.g. `RESOURCE_EXHAUSTED`), if present.
    pub fn status(&self) -> Option<&str> {
        self.status.as_deref()
    }

    /// Return the unambiguous bounded `google.rpc.RetryInfo.retryDelay`, if present.
    pub fn retry_after(&self) -> Option<Duration> {
        self.retry_after
    }

    /// Merge the envelope's retry hint into `diagnostics`, clearing it when independent hints disagree.
    pub fn merge_retry_after(&self, mut diagnostics: ResponseDiagnostics) -> ResponseDiagnostics {
        if self.retry_after_conflict {
            return diagnostics.without_retry_after();
        }
        if let Some(retry_after) = self.retry_after {
            match diagnostics.retry_after() {
                Some(existing) if existing != retry_after => {
                    diagnostics = diagnostics.without_retry_after();
                }
                Some(_) => {}
                None => diagnostics = diagnostics.with_retry_after(retry_after),
            }
        }
        diagnostics
    }
}

/// Map a canonical Google RPC status string (uppercase or lowercase) to [`ErrorKind`].
pub fn classify_rpc_status(status: &str) -> Option<ErrorKind> {
    match status.to_ascii_uppercase().as_str() {
        "INVALID_ARGUMENT" | "NOT_FOUND" | "FAILED_PRECONDITION" => Some(ErrorKind::InvalidInput),
        "UNAUTHENTICATED" => Some(ErrorKind::Authentication),
        "PERMISSION_DENIED" => Some(ErrorKind::Authorization),
        "RESOURCE_EXHAUSTED" => Some(ErrorKind::RateLimited),
        "DEADLINE_EXCEEDED" => Some(ErrorKind::Timeout),
        "UNAVAILABLE" => Some(ErrorKind::Unavailable),
        "CANCELLED" => Some(ErrorKind::Cancelled),
        _ => None,
    }
}

/// Parse a non-negative Protobuf JSON `google.protobuf.Duration` string (e.g. `"37s"`, `"1.5s"`).
///
/// Rejects negative, empty, malformed, or over-[`MAX_RETRY_AFTER_HINT`] durations.
pub fn parse_protobuf_duration(value: &str) -> Option<Duration> {
    let body = value.trim().strip_suffix('s')?;
    if body.is_empty() || body.starts_with('-') || body.starts_with('+') {
        return None;
    }
    let (secs_str, nanos) = match body.split_once('.') {
        Some((secs_str, frac_str)) => {
            if secs_str.is_empty()
                || frac_str.is_empty()
                || frac_str.len() > 9
                || !secs_str.bytes().all(|b| b.is_ascii_digit())
                || !frac_str.bytes().all(|b| b.is_ascii_digit())
            {
                return None;
            }
            let mut nanos: u32 = 0;
            for byte in frac_str.bytes() {
                nanos = nanos.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
            }
            for _ in frac_str.len()..9 {
                nanos = nanos.checked_mul(10)?;
            }
            (secs_str, nanos)
        }
        None => {
            if !body.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            (body, 0)
        }
    };
    let secs = secs_str.parse::<u64>().ok()?;
    let duration = Duration::new(secs, nanos);
    (duration <= MAX_RETRY_AFTER_HINT).then_some(duration)
}

/// Decode bounded Google RPC error metadata from an error response JSON body.
pub fn decode_rpc_error_body(body: &[u8]) -> Option<GoogleRpcErrorMetadata> {
    let value = serde_json::from_slice::<Value>(body).ok()?;
    let metadata = decode_rpc_error_value(&value);
    (metadata.status.is_some() || metadata.retry_after.is_some() || metadata.retry_after_conflict)
        .then_some(metadata)
}

/// Decode bounded Google RPC error metadata from a parsed JSON value (`{"error": {...}}`,
/// single-element `[{"error": {...}}]`, or a bare error object).
pub fn decode_rpc_error_value(value: &Value) -> GoogleRpcErrorMetadata {
    let root = match value.as_array().map(Vec::as_slice) {
        Some([single]) => single,
        _ => value,
    };
    let error = root.get("error").unwrap_or(root);
    let status = error
        .get("status")
        .and_then(Value::as_str)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= MAX_STATUS_BYTES
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        })
        .map(str::to_owned);
    let mut retry_after: Option<Duration> = None;
    let mut retry_after_conflict = false;
    if let Some(details) = error.get("details").and_then(Value::as_array)
        && details.len() <= MAX_ERROR_DETAILS
    {
        for detail in details {
            if detail.get("@type").and_then(Value::as_str) != Some(RETRY_INFO_TYPE) {
                continue;
            }
            let Some(raw_delay) = detail.get("retryDelay") else {
                continue;
            };
            let Some(parsed) = raw_delay.as_str().and_then(parse_protobuf_duration) else {
                retry_after = None;
                retry_after_conflict = true;
                break;
            };
            match retry_after {
                Some(existing) if existing != parsed => {
                    retry_after = None;
                    retry_after_conflict = true;
                    break;
                }
                Some(_) => {}
                None => retry_after = Some(parsed),
            }
        }
    }
    GoogleRpcErrorMetadata {
        status,
        retry_after,
        retry_after_conflict,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn parses_valid_protobuf_durations_and_rejects_invalid_ones() {
        assert_eq!(parse_protobuf_duration("0s"), Some(Duration::ZERO));
        assert_eq!(
            parse_protobuf_duration("37s"),
            Some(Duration::from_secs(37))
        );
        assert_eq!(
            parse_protobuf_duration("1.5s"),
            Some(Duration::from_millis(1500))
        );
        assert_eq!(
            parse_protobuf_duration(" 0.000000007s "),
            Some(Duration::from_nanos(7))
        );
        assert_eq!(parse_protobuf_duration("-1s"), None);
        assert_eq!(parse_protobuf_duration("+1s"), None);
        assert_eq!(parse_protobuf_duration("1.2345678901s"), None);
        assert_eq!(parse_protobuf_duration("10"), None);
        assert_eq!(parse_protobuf_duration("s"), None);
        assert_eq!(parse_protobuf_duration(".5s"), None);
        assert_eq!(parse_protobuf_duration("5.s"), None);
        assert_eq!(
            parse_protobuf_duration(&format!("{}s", MAX_RETRY_AFTER_HINT.as_secs() + 1)),
            None
        );
    }

    #[test]
    fn decodes_retry_info_and_clears_conflicting_hints() {
        let ok = decode_rpc_error_value(&json!({
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    { "@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12.5s" }
                ]
            }
        }));
        assert_eq!(ok.status(), Some("RESOURCE_EXHAUSTED"));
        assert_eq!(ok.retry_after(), Some(Duration::from_millis(12_500)));

        let merged = ok.merge_retry_after(ResponseDiagnostics::default().with_status(429));
        assert_eq!(merged.retry_after(), Some(Duration::from_millis(12_500)));

        let disagreed = ok.merge_retry_after(
            ResponseDiagnostics::default().with_retry_after(Duration::from_secs(5)),
        );
        assert_eq!(disagreed.retry_after(), None);

        let conflict = decode_rpc_error_value(&json!({
            "error": {
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    { "@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "5s" },
                    { "@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "10s" }
                ]
            }
        }));
        assert_eq!(conflict.retry_after(), None);
        assert_eq!(
            conflict
                .merge_retry_after(
                    ResponseDiagnostics::default().with_retry_after(Duration::from_secs(5))
                )
                .retry_after(),
            None
        );

        let omitted = decode_rpc_error_value(&json!({
            "error": {
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    { "@type": "type.googleapis.com/google.rpc.RetryInfo" }
                ]
            }
        }));
        assert_eq!(omitted.retry_after(), None);
        assert_eq!(
            omitted
                .merge_retry_after(
                    ResponseDiagnostics::default().with_retry_after(Duration::from_secs(5))
                )
                .retry_after(),
            Some(Duration::from_secs(5))
        );
    }
}
