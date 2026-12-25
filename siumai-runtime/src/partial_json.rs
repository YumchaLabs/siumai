//! Bounded O(N) incremental partial JSON repair and streaming array element extraction.
//!
//! Used exclusively for live streaming UI previews (`partial_output_stream` and
//! `element_stream`). Final structured outputs are always validated strictly without repair.

use std::fmt;

use serde::de::IgnoredAny;
use serde_json::Value;

/// Default byte limit for partial JSON previews (2 MiB).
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
/// Use `None` for a top-level array or `Some(key)` for an array at the first
/// matching key in a top-level object. Either form accepts an optional Markdown
/// code fence. Elements are decoded when their comma or closing array bracket
/// arrives. The caller is responsible for validating the complete document.
#[derive(Clone)]
pub struct ArrayElementExtractor {
    unwrap_key: Option<&'static str>,
    max_bytes: usize,
    bytes_received: usize,
    limit_exceeded: bool,
    eager_containers: bool,
    state: ArrayScanState,
    fragment: JsonFragment,
}

impl fmt::Debug for ArrayElementExtractor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArrayElementExtractor")
            .field("bytes_received", &self.bytes_received)
            .field("max_bytes", &self.max_bytes)
            .field("limit_exceeded", &self.limit_exceeded)
            .finish_non_exhaustive()
    }
}

impl ArrayElementExtractor {
    /// Create an extractor with the default cumulative byte limit.
    pub fn new(unwrap_key: Option<&'static str>) -> Self {
        Self::with_limit(unwrap_key, DEFAULT_MAX_PARTIAL_JSON_BYTES)
    }

    /// Create an extractor with a cumulative UTF-8 input limit.
    pub fn with_limit(unwrap_key: Option<&'static str>, max_bytes: usize) -> Self {
        Self {
            unwrap_key,
            max_bytes,
            bytes_received: 0,
            limit_exceeded: false,
            eager_containers: false,
            state: ArrayScanState::Start,
            fragment: JsonFragment::default(),
        }
    }

    /// Emit completed JSON object/array elements as soon as their closing `}` or `]`
    /// arrives, without waiting for the trailing `,` or `]` delimiter.
    pub const fn with_eager_containers(mut self, eager: bool) -> Self {
        self.eager_containers = eager;
        self
    }

    /// Feed a newly arrived text delta and return any newly completed elements.
    ///
    /// All deltas count toward the cumulative byte limit, including text outside
    /// the array. A delta that would exceed the limit is rejected in full and
    /// stops extraction.
    pub fn push_delta(&mut self, delta: &str) -> Vec<Value> {
        if self.limit_exceeded {
            return Vec::new();
        }
        if delta.len() > self.max_bytes - self.bytes_received {
            self.limit_exceeded = true;
            self.stop();
            return Vec::new();
        }
        self.bytes_received += delta.len();

        let mut elements = Vec::new();
        for ch in delta.chars() {
            if matches!(self.state, ArrayScanState::Done) {
                break;
            }
            if let Some(element) = self.scan(ch) {
                elements.push(element);
            }
        }
        elements
    }

    /// Report whether a delta was rejected for exceeding the cumulative byte limit.
    pub fn is_limit_exceeded(&self) -> bool {
        self.limit_exceeded
    }

    /// Finish extraction. [`Self::push_delta`] emits each completed element at
    /// its delimiter, so this always returns an empty batch.
    pub fn finish(&mut self) -> Vec<Value> {
        Vec::new()
    }

    fn scan(&mut self, ch: char) -> Option<Value> {
        match self.state {
            ArrayScanState::Start if ch == '`' => self.state = ArrayScanState::FenceOpening(2),
            ArrayScanState::Start | ArrayScanState::Root if ch.is_whitespace() => {}
            ArrayScanState::Start | ArrayScanState::Root => {
                self.state = match (self.unwrap_key, ch) {
                    (None, '[') => ArrayScanState::Element,
                    (Some(_), '{') => ArrayScanState::WrapperKey,
                    _ => ArrayScanState::Done,
                };
            }
            ArrayScanState::FenceOpening(remaining) => {
                self.state = match ch {
                    '`' if remaining > 1 => ArrayScanState::FenceOpening(remaining - 1),
                    '`' => ArrayScanState::FenceHeader,
                    _ => ArrayScanState::Done,
                };
            }
            ArrayScanState::FenceHeader if ch == '\n' => self.state = ArrayScanState::Root,
            ArrayScanState::WrapperKey if ch == ':' && self.fragment.at_boundary() => {
                match serde_json::from_str::<String>(&self.fragment.text) {
                    Ok(key) => {
                        self.fragment.text.clear();
                        self.state = if Some(key.as_str()) == self.unwrap_key {
                            ArrayScanState::WrappedArray
                        } else {
                            ArrayScanState::SkipWrapperValue
                        };
                    }
                    Err(_) => self.stop(),
                }
            }
            ArrayScanState::WrappedArray => match ch {
                '[' => self.state = ArrayScanState::Element,
                ' ' | '\t' | '\r' | '\n' => {}
                _ => self.stop(),
            },
            ArrayScanState::SkipWrapperValue
                if matches!(ch, ',' | '}') && self.fragment.at_boundary() =>
            {
                if ch == ',' && serde_json::from_str::<IgnoredAny>(&self.fragment.text).is_ok() {
                    self.fragment.text.clear();
                    self.state = ArrayScanState::WrapperKey;
                } else {
                    self.stop();
                }
            }
            ArrayScanState::Element if matches!(ch, ',' | ']') && self.fragment.at_boundary() => {
                let element = serde_json::from_str(&self.fragment.text).ok();
                if ch == ']' || element.is_none() {
                    self.stop();
                } else {
                    self.fragment.text.clear();
                }
                return element;
            }
            ArrayScanState::AfterElement => match ch {
                ' ' | '\t' | '\r' | '\n' => {}
                ',' => self.state = ArrayScanState::Element,
                ']' => self.stop(),
                _ => self.stop(),
            },
            ArrayScanState::Element => {
                if !self.fragment.push(ch) {
                    self.stop();
                } else if self.eager_containers
                    && matches!(ch, '}' | ']')
                    && self.fragment.at_boundary()
                    && self
                        .fragment
                        .text
                        .as_bytes()
                        .first()
                        .is_some_and(|first| matches!(first, b'{' | b'['))
                {
                    let element = serde_json::from_str(&self.fragment.text).ok();
                    if element.is_some() {
                        self.fragment.text.clear();
                        self.state = ArrayScanState::AfterElement;
                        return element;
                    }
                    self.stop();
                }
            }
            ArrayScanState::WrapperKey | ArrayScanState::SkipWrapperValue => {
                if !self.fragment.push(ch) {
                    self.stop();
                }
            }
            ArrayScanState::FenceHeader | ArrayScanState::Done => {}
        }
        None
    }

    fn stop(&mut self) {
        self.state = ArrayScanState::Done;
        self.fragment = JsonFragment::default();
    }
}

#[derive(Clone, Copy)]
enum ArrayScanState {
    Start,
    FenceOpening(u8),
    FenceHeader,
    Root,
    WrapperKey,
    WrappedArray,
    SkipWrapperValue,
    Element,
    AfterElement,
    Done,
}

#[derive(Clone, Copy, Default)]
enum StringScan {
    #[default]
    Outside,
    Inside,
    Escaped,
}

// Retain only the current fragment. Track boundaries incrementally and let serde_json
// validate the fragment once a delimiter arrives.
#[derive(Clone, Default)]
struct JsonFragment {
    text: String,
    depth: usize,
    string: StringScan,
}

impl JsonFragment {
    fn at_boundary(&self) -> bool {
        self.depth == 0 && matches!(self.string, StringScan::Outside)
    }

    fn push(&mut self, ch: char) -> bool {
        match self.string {
            StringScan::Outside => match ch {
                '"' => self.string = StringScan::Inside,
                '[' | '{' if self.depth < MAX_NESTING_DEPTH => self.depth += 1,
                ']' | '}' if self.depth > 0 => self.depth -= 1,
                '[' | '{' | ']' | '}' => return false,
                ' ' | '\t' | '\r' | '\n' if self.text.is_empty() => return true,
                _ => {}
            },
            StringScan::Inside => match ch {
                '"' => self.string = StringScan::Outside,
                '\\' => self.string = StringScan::Escaped,
                _ => {}
            },
            StringScan::Escaped => self.string = StringScan::Inside,
        }
        self.text.push(ch);
        true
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
        let batch1 = extractor.push_delta(r#",{"id":2,"name":"Bo"#);
        assert_eq!(batch1, vec![json!({"id": 1, "name": "Alice"})]);
        let batch2 = extractor.push_delta(r#"b"}]"#);
        assert_eq!(batch2, vec![json!({"id": 2, "name": "Bob"})]);
        assert!(extractor.push_delta("}").is_empty());
        assert!(extractor.finish().is_empty());
    }

    #[test]
    fn array_element_extractor_scans_a_bare_array_one_character_at_a_time() {
        let input = r#"[null,true,false,-3.5e+2,"中文, ] and \" and \\ and \uD83D\uDE80",{"items":[{},[2,3]]},[]]"#;
        let expected = serde_json::from_str::<Vec<Value>>(input).unwrap();
        let mut extractor = ArrayElementExtractor::new(None);
        let mut actual = Vec::new();
        for (offset, ch) in input.char_indices() {
            actual.extend(extractor.push_delta(&input[offset..offset + ch.len_utf8()]));
        }
        assert_eq!(actual, expected);
        assert!(extractor.finish().is_empty());
    }

    #[test]
    fn array_element_extractor_waits_for_a_delimiter_even_at_eof() {
        let mut extractor = ArrayElementExtractor::new(None);
        assert!(extractor.push_delta("[12").is_empty());
        assert!(extractor.push_delta(".5e").is_empty());
        assert!(extractor.push_delta("-1 ").is_empty());
        assert_eq!(extractor.push_delta(",tru"), vec![json!(1.25)]);
        assert!(extractor.push_delta("e").is_empty());
        assert!(extractor.finish().is_empty());
    }

    #[test]
    fn array_element_extractor_rejects_malformed_elements() {
        for input in [r#"[1,12e,3]"#, r#"[1,"bad\q",3]"#, r#"[1,{],3]"#] {
            let mut extractor = ArrayElementExtractor::new(None);
            assert_eq!(extractor.push_delta(input), vec![json!(1)]);
            assert!(extractor.finish().is_empty());
        }
    }

    #[test]
    fn array_element_extractor_finds_the_configured_key_in_a_segmented_fence() {
        let mut extractor = ArrayElementExtractor::new(Some("rows"));
        let segments = [
            " \t`",
            "`",
            "`json\r",
            "\n",
            r#"{"meta":{"rows":[0],"label":"[,}]"},"r\u00"#,
            r#"6fws": [["嵌套"],"#,
            r#"{"id":2}],"after":[3]}"#,
            "\n```\n",
        ];
        let elements: Vec<_> = segments
            .into_iter()
            .flat_map(|segment| extractor.push_delta(segment))
            .collect();
        assert_eq!(elements, vec![json!(["嵌套"]), json!({"id": 2})]);
        assert!(extractor.finish().is_empty());
    }

    #[test]
    fn array_element_extractor_respects_the_expected_root_and_key() {
        for (key, input) in [
            (None, r#"{"rows":[1]}"#),
            (Some("rows"), "[1]"),
            (Some("rows"), r#"{"other":{"rows":[1]}}"#),
            (Some("rows"), r#"{"rows":1}"#),
            (Some("rows"), r#"{"meta":,"rows":[1]}"#),
        ] {
            let mut extractor = ArrayElementExtractor::new(key);
            assert!(extractor.push_delta(input).is_empty());
            assert!(extractor.finish().is_empty());
        }
    }

    #[test]
    fn array_element_extractor_accepts_the_exact_cumulative_utf8_limit() {
        let mut extractor = ArrayElementExtractor::with_limit(None, r#"["私",0]"#.len());
        assert_eq!(extractor.push_delta(r#"["私","#), vec![json!("私")]);
        assert!(extractor.fragment.text.is_empty());
        assert_eq!(extractor.push_delta("0]"), vec![json!(0)]);
        assert!(!extractor.is_limit_exceeded());
        assert!(extractor.push_delta(" ").is_empty());
        assert!(extractor.is_limit_exceeded());
    }

    #[test]
    fn array_element_extractor_rejects_the_entire_over_limit_delta() {
        let mut extractor = ArrayElementExtractor::new(None);
        let prefix = "[1,2";
        let padding = " ".repeat(DEFAULT_MAX_PARTIAL_JSON_BYTES - prefix.len() - 2);
        assert!(extractor.push_delta(&padding).is_empty());
        assert_eq!(extractor.push_delta(prefix), vec![json!(1)]);
        assert!(!extractor.is_limit_exceeded());

        assert!(extractor.push_delta(",3,4]").is_empty());
        assert!(extractor.is_limit_exceeded());
        assert!(extractor.fragment.text.is_empty());
        assert!(extractor.push_delta("]").is_empty());
        assert!(extractor.finish().is_empty());
    }

    #[test]
    fn array_element_extractor_debug_redacts_the_key_and_fragment() {
        let mut extractor = ArrayElementExtractor::new(Some("private-wrapper-key"));
        assert!(
            extractor
                .push_delta(r#"{"private-wrapper-key":["private-payload"#)
                .is_empty()
        );
        for debug in [format!("{extractor:?}"), format!("{extractor:#?}")] {
            assert!(debug.contains("ArrayElementExtractor"));
            assert!(!debug.contains("private-wrapper-key"));
            assert!(!debug.contains("private-payload"));
        }
    }

    #[test]
    fn enforces_max_byte_limit() {
        assert!(repair_partial_json_with_limit("{\"a\":\"123456\"}", 8).is_none());
    }
}
