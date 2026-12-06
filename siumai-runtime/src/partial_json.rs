//! Bounded O(N) incremental partial JSON repair and streaming array element extraction.
//!
//! Used exclusively for live streaming UI previews (`partial_output_stream` and
//! `element_stream`). Final structured outputs are always validated strictly without repair.

use serde_json::Value;

/// Default maximum buffered bytes accepted by partial JSON repair (2 MiB).
pub const DEFAULT_MAX_PARTIAL_JSON_BYTES: usize = 2 * 1024 * 1024;
const MAX_NESTING_DEPTH: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjPhase {
    ExpectKeyOrEnd,
    ExpectKey,
    ExpectColon,
    ExpectValue,
    AfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrPhase {
    ExpectValueOrEnd,
    ExpectValue,
    AfterValue,
}

#[derive(Debug, Clone, Copy)]
enum Frame {
    Object {
        last_complete_end: usize,
        phase: ObjPhase,
    },
    Array {
        last_complete_end: usize,
        phase: ArrPhase,
    },
}

/// Best-effort bounded O(N) parser for an incomplete streaming JSON prefix.
///
/// Returns `None` if no valid JSON root prefix is available yet or if the input exceeds
/// [`DEFAULT_MAX_PARTIAL_JSON_BYTES`] or the maximum nesting depth.
pub fn repair_partial_json(input: &str) -> Option<Value> {
    repair_partial_json_with_limit(input, DEFAULT_MAX_PARTIAL_JSON_BYTES)
}

/// Like [`repair_partial_json`], with an explicit byte bound.
pub fn repair_partial_json_with_limit(input: &str, max_bytes: usize) -> Option<Value> {
    if input.len() > max_bytes {
        return None;
    }

    let trimmed = strip_optional_code_fence(input.trim_start());
    if trimmed.is_empty() {
        return None;
    }

    // Fast path: already complete, valid JSON.
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return Some(value);
    }

    let repaired = repair_prefix_to_json_string(trimmed)?;
    serde_json::from_str::<Value>(&repaired).ok()
}

fn strip_optional_code_fence(s: &str) -> &str {
    let Some(after_open) = s.strip_prefix("```") else {
        return s;
    };
    let rest = match after_open.find('\n') {
        Some(idx) => &after_open[idx + 1..],
        None => return "",
    };
    let rest = rest.trim_start();
    rest.strip_suffix("```").unwrap_or(rest).trim_end()
}

fn repair_prefix_to_json_string(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 16);
    let mut stack: Vec<Frame> = Vec::with_capacity(16);
    let mut i = 0;

    while i < len {
        skip_ws(bytes, &mut i);
        if i >= len {
            break;
        }

        let b = bytes[i];

        if let Some(top) = stack.last_mut() {
            match top {
                Frame::Object {
                    last_complete_end,
                    phase,
                } => match *phase {
                    ObjPhase::ExpectKeyOrEnd => {
                        if b == b'}' {
                            out.push('}');
                            i += 1;
                            stack.pop();
                            mark_value_complete(&mut stack, out.len());
                            continue;
                        }
                        if b != b'"' {
                            break;
                        }
                        if !consume_string(input, &mut i, &mut out, false) {
                            out.truncate(*last_complete_end);
                            break;
                        }
                        *phase = ObjPhase::ExpectColon;
                        continue;
                    }
                    ObjPhase::ExpectKey => {
                        if b != b'"' {
                            out.truncate(*last_complete_end);
                            break;
                        }
                        if !consume_string(input, &mut i, &mut out, false) {
                            out.truncate(*last_complete_end);
                            break;
                        }
                        *phase = ObjPhase::ExpectColon;
                        continue;
                    }
                    ObjPhase::ExpectColon => {
                        if b != b':' {
                            out.truncate(*last_complete_end);
                            break;
                        }
                        out.push(':');
                        i += 1;
                        *phase = ObjPhase::ExpectValue;
                        continue;
                    }
                    ObjPhase::AfterValue => {
                        if b == b',' {
                            out.push(',');
                            i += 1;
                            *phase = ObjPhase::ExpectKey;
                            continue;
                        }
                        if b == b'}' {
                            out.push('}');
                            i += 1;
                            stack.pop();
                            mark_value_complete(&mut stack, out.len());
                            continue;
                        }
                        break;
                    }
                    ObjPhase::ExpectValue => {
                        // Fall through to value parsing below.
                    }
                },
                Frame::Array {
                    last_complete_end,
                    phase,
                } => match *phase {
                    ArrPhase::ExpectValueOrEnd => {
                        if b == b']' {
                            out.push(']');
                            i += 1;
                            stack.pop();
                            mark_value_complete(&mut stack, out.len());
                            continue;
                        }
                        // Fall through to value parsing below.
                    }
                    ArrPhase::AfterValue => {
                        if b == b',' {
                            out.push(',');
                            i += 1;
                            *phase = ArrPhase::ExpectValue;
                            continue;
                        }
                        if b == b']' {
                            out.push(']');
                            i += 1;
                            stack.pop();
                            mark_value_complete(&mut stack, out.len());
                            continue;
                        }
                        let _ = last_complete_end;
                        break;
                    }
                    ArrPhase::ExpectValue => {
                        // Fall through to value parsing below.
                    }
                },
            }
        } else if !out.is_empty() {
            // Root value is already complete.
            break;
        }

        // Parse a JSON value at `bytes[i]`.
        match b {
            b'{' => {
                if stack.len() >= MAX_NESTING_DEPTH {
                    return None;
                }
                out.push('{');
                i += 1;
                stack.push(Frame::Object {
                    last_complete_end: out.len(),
                    phase: ObjPhase::ExpectKeyOrEnd,
                });
            }
            b'[' => {
                if stack.len() >= MAX_NESTING_DEPTH {
                    return None;
                }
                out.push('[');
                i += 1;
                stack.push(Frame::Array {
                    last_complete_end: out.len(),
                    phase: ArrPhase::ExpectValueOrEnd,
                });
            }
            b'"' => {
                let complete = consume_string(input, &mut i, &mut out, true);
                if complete {
                    mark_value_complete(&mut stack, out.len());
                } else {
                    // Partial string value was cleanly terminated with `"`.
                    mark_value_complete(&mut stack, out.len());
                    break;
                }
            }
            b't' | b'f' | b'n' => {
                let target: &[u8] = match b {
                    b't' => b"true",
                    b'f' => b"false",
                    _ => b"null",
                };
                let remaining = &bytes[i..];
                if remaining.len() >= target.len() && &remaining[..target.len()] == target {
                    out.push_str(std::str::from_utf8(target).ok()?);
                    i += target.len();
                    mark_value_complete(&mut stack, out.len());
                } else if target.starts_with(remaining) {
                    // Truncated literal at EOF: drop incomplete entry or bail if root.
                    truncate_incomplete_container_entry(&mut stack, &mut out)?;
                    break;
                } else {
                    truncate_incomplete_container_entry(&mut stack, &mut out)?;
                    break;
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                let valid = scan_number(bytes, &mut i);
                if valid {
                    out.push_str(&input[start..i]);
                    mark_value_complete(&mut stack, out.len());
                } else {
                    truncate_incomplete_container_entry(&mut stack, &mut out)?;
                    break;
                }
            }
            _ => {
                truncate_incomplete_container_entry(&mut stack, &mut out)?;
                break;
            }
        }
    }

    // Handle trailing incomplete container states (e.g., `{"a": 1, "b":` or `[1,`).
    if let Some(top) = stack.last() {
        match *top {
            Frame::Object {
                last_complete_end,
                phase: ObjPhase::ExpectKey | ObjPhase::ExpectColon | ObjPhase::ExpectValue,
            } => {
                out.truncate(last_complete_end);
            }
            Frame::Array {
                last_complete_end,
                phase: ArrPhase::ExpectValue,
            } => {
                out.truncate(last_complete_end);
            }
            _ => {}
        }
    }

    if out.is_empty() {
        return None;
    }

    // Close all remaining open containers in reverse order.
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Object { .. } => out.push('}'),
            Frame::Array { .. } => out.push(']'),
        }
    }

    Some(out)
}

fn truncate_incomplete_container_entry(stack: &mut [Frame], out: &mut String) -> Option<()> {
    match stack.last_mut() {
        Some(Frame::Object {
            last_complete_end,
            phase,
        }) => {
            out.truncate(*last_complete_end);
            *phase = ObjPhase::AfterValue;
            Some(())
        }
        Some(Frame::Array {
            last_complete_end,
            phase,
        }) => {
            out.truncate(*last_complete_end);
            *phase = ArrPhase::AfterValue;
            Some(())
        }
        None => None,
    }
}

fn mark_value_complete(stack: &mut [Frame], pos: usize) {
    match stack.last_mut() {
        Some(Frame::Object {
            last_complete_end,
            phase,
        }) => {
            *last_complete_end = pos;
            *phase = ObjPhase::AfterValue;
        }
        Some(Frame::Array {
            last_complete_end,
            phase,
        }) => {
            *last_complete_end = pos;
            *phase = ArrPhase::AfterValue;
        }
        None => {}
    }
}

fn skip_ws(bytes: &[u8], i: &mut usize) {
    while *i < bytes.len() && matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

/// Consumes a JSON string starting at `"`.
///
/// Returns `true` if a closing unescaped `"` was found. If EOF is hit mid-string and
/// `close_if_incomplete` is `true`, strips any partial trailing escape sequence and appends `"`.
fn consume_string(input: &str, i: &mut usize, out: &mut String, close_if_incomplete: bool) -> bool {
    let bytes = input.as_bytes();
    let len = bytes.len();
    debug_assert_eq!(bytes[*i], b'"');
    let start_out = out.len();
    out.push('"');
    *i += 1;

    while *i < len {
        let ch_start = *i;
        let b = bytes[*i];
        if b == b'"' {
            out.push('"');
            *i += 1;
            return true;
        }
        if b == b'\\' {
            if *i + 1 >= len {
                // Lone trailing backslash at EOF.
                *i = len;
                break;
            }
            let esc = bytes[*i + 1];
            if esc == b'u' {
                if *i + 6 <= len && bytes[*i + 2..*i + 6].iter().all(|c| c.is_ascii_hexdigit()) {
                    out.push_str(&input[*i..*i + 6]);
                    *i += 6;
                    continue;
                }
                // Truncated `\uXXXX` escape at EOF.
                *i = len;
                break;
            }
            if matches!(esc, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                out.push_str(&input[*i..*i + 2]);
                *i += 2;
                continue;
            }
            // Unknown escape: stop here.
            *i = len;
            break;
        }
        if b < 0x20 {
            // Raw control character is invalid inside JSON strings; escape it safely for preview.
            let _ = std::fmt::Write::write_fmt(out, format_args!("\\u{b:04x}"));
            *i += 1;
            continue;
        }
        // Advance one full UTF-8 character safely.
        let ch = input[ch_start..].chars().next().expect("valid utf-8 char");
        out.push(ch);
        *i += ch.len_utf8();
    }

    if close_if_incomplete {
        out.push('"');
    } else {
        out.truncate(start_out);
    }
    false
}

fn scan_number(bytes: &[u8], i: &mut usize) -> bool {
    let len = bytes.len();
    if *i < len && bytes[*i] == b'-' {
        *i += 1;
    }
    if *i >= len {
        return false;
    }
    if bytes[*i] == b'0' {
        *i += 1;
    } else if bytes[*i].is_ascii_digit() {
        while *i < len && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
    } else {
        return false;
    }

    if *i < len && bytes[*i] == b'.' {
        *i += 1;
        let frac_start = *i;
        while *i < len && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == frac_start {
            return false;
        }
    }

    if *i < len && matches!(bytes[*i], b'e' | b'E') {
        *i += 1;
        if *i < len && matches!(bytes[*i], b'+' | b'-') {
            *i += 1;
        }
        let exp_start = *i;
        while *i < len && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == exp_start {
            return false;
        }
    }

    true
}

/// Incremental extractor that yields completed array elements as a JSON array streams in.
///
/// Works for both top-level JSON arrays (`[ {...}, {...} ]`) and wrapped strict-mode
/// objects (`{ "elements": [ {...}, {...} ] }`).
#[derive(Debug, Clone)]
pub struct ArrayElementExtractor {
    buffer: String,
    unwrap_key: Option<&'static str>,
    emitted: usize,
    max_bytes: usize,
    overflowed: bool,
}

impl ArrayElementExtractor {
    pub fn new(unwrap_key: Option<&'static str>) -> Self {
        Self::with_limit(unwrap_key, DEFAULT_MAX_PARTIAL_JSON_BYTES)
    }

    pub fn with_limit(unwrap_key: Option<&'static str>, max_bytes: usize) -> Self {
        Self {
            buffer: String::new(),
            unwrap_key,
            emitted: 0,
            max_bytes,
            overflowed: false,
        }
    }

    /// Feed a newly arrived text delta and return any newly completed elements.
    pub fn push_delta(&mut self, delta: &str) -> Vec<Value> {
        if self.overflowed {
            return Vec::new();
        }
        if self.buffer.len().saturating_add(delta.len()) > self.max_bytes {
            self.overflowed = true;
            return Vec::new();
        }
        self.buffer.push_str(delta);

        let trimmed = strip_optional_code_fence(self.buffer.trim_start());
        let strict_complete = serde_json::from_str::<Value>(trimmed).ok();
        let (is_strict, value) = match strict_complete {
            Some(v) => (true, v),
            None => match repair_partial_json_with_limit(&self.buffer, self.max_bytes) {
                Some(v) => (false, v),
                None => return Vec::new(),
            },
        };

        let Some(items) = self.extract_array(value) else {
            return Vec::new();
        };

        let safe_end = if is_strict {
            items.len()
        } else {
            items.len().saturating_sub(1)
        };

        if safe_end <= self.emitted {
            return Vec::new();
        }

        let start = self.emitted;
        self.emitted = safe_end;
        items
            .into_iter()
            .skip(start)
            .take(safe_end - start)
            .collect()
    }

    /// Flush any final element once the stream completes with strict JSON.
    pub fn finish(&mut self) -> Vec<Value> {
        if self.overflowed {
            return Vec::new();
        }
        let trimmed = strip_optional_code_fence(self.buffer.trim_start());
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            return Vec::new();
        };
        let Some(items) = self.extract_array(value) else {
            return Vec::new();
        };
        if items.len() <= self.emitted {
            return Vec::new();
        }
        let start = self.emitted;
        self.emitted = items.len();
        items.into_iter().skip(start).collect()
    }

    fn extract_array(&self, value: Value) -> Option<Vec<Value>> {
        match (self.unwrap_key, value) {
            (None, Value::Array(items)) => Some(items),
            (Some(key), Value::Object(mut map)) => match map.remove(key) {
                Some(Value::Array(items)) => Some(items),
                _ => None,
            },
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn repairs_incomplete_strings_escapes_keys_and_trailing_commas() {
        assert_eq!(repair_partial_json("{"), Some(json!({})));
        assert_eq!(repair_partial_json("{\"name"), Some(json!({})));
        assert_eq!(repair_partial_json("{\"name\":"), Some(json!({})));
        assert_eq!(
            repair_partial_json("{\"name\":\"Ali"),
            Some(json!({"name": "Ali"}))
        );
        assert_eq!(
            repair_partial_json("{\"name\":\"Ali\\"),
            Some(json!({"name": "Ali"}))
        );
        assert_eq!(
            repair_partial_json("{\"name\":\"Ali\\u00"),
            Some(json!({"name": "Ali"}))
        );
        assert_eq!(
            repair_partial_json("{\"a\":1,\"b\":"),
            Some(json!({"a": 1}))
        );
        assert_eq!(
            repair_partial_json("{\"a\":1,\"b\":tr"),
            Some(json!({"a": 1}))
        );
        assert_eq!(
            repair_partial_json("{\"a\":1,\"b\":-"),
            Some(json!({"a": 1}))
        );
        assert_eq!(
            repair_partial_json("{\"a\":1,\"b\":12."),
            Some(json!({"a": 1}))
        );
        assert_eq!(
            repair_partial_json("{\"a\":[1,2,"),
            Some(json!({"a": [1, 2]}))
        );
    }

    #[test]
    fn byte_by_byte_prefix_stream_never_panics_and_converges() {
        let full = r#"{"title":"中文测试","tags":["rust","ai"],"count":42,"ok":true,"nested":{"x":-3.5e2,"empty":null}}"#;
        let mut prefix = String::new();
        for ch in full.chars() {
            prefix.push(ch);
            let _ = repair_partial_json(&prefix);
        }
        assert_eq!(
            repair_partial_json(full),
            Some(serde_json::from_str(full).unwrap())
        );
    }

    #[test]
    fn array_element_extractor_streams_completed_wrapped_elements_once() {
        let mut extractor = ArrayElementExtractor::new(Some("elements"));
        assert!(
            extractor
                .push_delta(r#"{"elements":[{"id":1,"name":"Al"#)
                .is_empty()
        );
        assert!(extractor.push_delta(r#"ice"}"#).is_empty());
        // Once the second element starts, the first element is guaranteed complete!
        let batch1 = extractor.push_delta(r#",{"id":2,"name":"Bo"#);
        assert_eq!(batch1, vec![json!({"id": 1, "name": "Alice"})]);
        // Closing the array emits the second element immediately.
        let batch2 = extractor.push_delta(r#"b"}]}"#);
        assert_eq!(batch2, vec![json!({"id": 2, "name": "Bob"})]);
        assert!(extractor.finish().is_empty());
    }

    #[test]
    fn enforces_max_byte_limit() {
        assert!(repair_partial_json_with_limit("{\"a\":\"123456\"}", 8).is_none());
    }
}
