use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};

use serde_json::{Map, Value};
use siumai_core::{Error, ErrorKind};

use super::super::replay::{is_timing_kind, timing_fields, timing_item_fields};
use super::super::response::protocol_error;
use super::super::video::is_video_kind;
use super::super::wire::OutputItem;
use super::items::{is_portable_item, is_portable_kind};
use super::tool_input::function_arguments_equal;
use super::{ResponsesStreamDecoder, ResponsesWireDialect};

#[derive(Debug)]
pub(super) struct TerminalAlignment {
    terminal_to_streamed: Vec<Option<u64>>,
    streamed_to_terminal: BTreeMap<u64, usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UniqueAlignmentCandidate {
    None,
    One(u64),
    Ambiguous,
}

impl TerminalAlignment {
    pub(super) fn terminal_index(&self, output_index: u64) -> Option<usize> {
        self.streamed_to_terminal.get(&output_index).copied()
    }

    pub(super) fn streamed_index(&self, terminal_index: usize) -> Option<u64> {
        self.terminal_to_streamed
            .get(terminal_index)
            .copied()
            .flatten()
    }

    pub(super) fn previous_terminal_index(&self, output_index: u64) -> Option<usize> {
        self.streamed_to_terminal
            .range(..output_index)
            .next_back()
            .map(|(_, terminal_index)| *terminal_index)
    }

    pub(super) fn next_terminal_index(&self, output_index: u64) -> Option<usize> {
        self.streamed_to_terminal
            .range((Excluded(output_index), Unbounded))
            .next()
            .map(|(_, terminal_index)| *terminal_index)
    }
}

fn unique_alignment_candidate(
    indices: &BTreeSet<u64>,
    lower: Option<u64>,
    upper: Option<u64>,
) -> UniqueAlignmentCandidate {
    let lower = lower.map_or(Unbounded, Excluded);
    let upper = upper.map_or(Unbounded, Excluded);
    let mut candidates = indices.range((lower, upper));
    match (candidates.next().copied(), candidates.next()) {
        (None, _) => UniqueAlignmentCandidate::None,
        (Some(output_index), None) => UniqueAlignmentCandidate::One(output_index),
        (Some(_), Some(_)) => UniqueAlignmentCandidate::Ambiguous,
    }
}

impl ResponsesStreamDecoder {
    pub(super) fn reconcile_terminal_value(
        &mut self,
        response: &mut Value,
    ) -> Result<TerminalAlignment, Error> {
        let object = response.as_object_mut().ok_or_else(|| {
            protocol_error("OpenAI Responses terminal response must be a JSON object")
        })?;
        let failed_or_cancelled = matches!(
            object.get("status").and_then(Value::as_str),
            Some("failed" | "cancelled")
        );
        let output_entry = object
            .entry("output")
            .or_insert_with(|| Value::Array(Vec::new()));
        if output_entry.is_null() {
            *output_entry = Value::Array(Vec::new());
        }
        let output = output_entry
            .as_array_mut()
            .ok_or_else(|| protocol_error("OpenAI Responses terminal output must be an array"))?;
        self.turn_budget.ensure_output_items(output.len())?;

        for item in output.iter_mut() {
            normalize_nullable_collections(item);
        }
        let alignment = self.align_terminal_output(output, failed_or_cancelled)?;
        for (position, terminal) in output.iter_mut().enumerate() {
            let Some(output_index) = alignment.streamed_index(position) else {
                continue;
            };
            let terminal_object = terminal.as_object_mut().ok_or_else(|| {
                protocol_error("OpenAI Responses terminal output item must be an object")
            })?;
            let streamed = self.items.get(&output_index).ok_or_else(|| {
                protocol_error("OpenAI terminal alignment referenced an unknown streamed item")
            })?;
            reconcile_terminal_item_value(
                terminal_object,
                streamed,
                self.completed_items.contains(&output_index),
                failed_or_cancelled,
                self.wire_dialect,
            )?;
        }
        Ok(alignment)
    }

    fn align_terminal_output(
        &mut self,
        output: &[Value],
        failed_or_cancelled: bool,
    ) -> Result<TerminalAlignment, Error> {
        let mut call_indices = BTreeMap::<(String, String), Option<u64>>::new();
        for (output_index, item) in &self.items {
            let Some(call_id) = item.call_id() else {
                continue;
            };
            if !has_stable_call_identity(item.kind()) {
                continue;
            }
            call_indices
                .entry((item.kind().to_string(), call_id.to_string()))
                .and_modify(|candidate| *candidate = None)
                .or_insert(Some(*output_index));
        }

        let mut alignment = TerminalAlignment {
            terminal_to_streamed: vec![None; output.len()],
            streamed_to_terminal: BTreeMap::new(),
        };
        let mut item_ids = BTreeMap::new();
        let mut native_call_ids = BTreeSet::new();

        // First bind only explicit item and call identities. Position fallback runs after every
        // explicit anchor is known, so omitted leading items cannot shift a later message onto the
        // wrong streamed output index.
        for (position, terminal) in output.iter().enumerate() {
            let terminal = terminal.as_object().ok_or_else(|| {
                protocol_error("OpenAI Responses terminal output item must be an object")
            })?;
            let kind = terminal
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    protocol_error("OpenAI Responses terminal output item omitted its type")
                })?;
            let id = terminal
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty());
            let call_id = terminal
                .get("call_id")
                .and_then(Value::as_str)
                .filter(|call_id| !call_id.is_empty());

            let is_native = is_video_kind(kind) || is_timing_kind(kind);
            if id.is_some_and(|id| {
                item_ids
                    .insert(id, is_native)
                    .is_some_and(|previous| previous || is_native)
            }) || (is_native
                && call_id.is_some_and(|call_id| !native_call_ids.insert((kind, call_id))))
            {
                return Err(protocol_error(
                    "OpenAI terminal response duplicated a native output identity",
                ));
            }

            let by_id = id.and_then(|id| self.item_indices.get(id).copied());
            if let Some(output_index) = by_id
                && self
                    .items
                    .get(&output_index)
                    .is_none_or(|item| item.kind() != kind)
            {
                return Err(protocol_error(
                    "OpenAI terminal response changed a streamed output item type",
                ));
            }
            let by_call = if has_stable_call_identity(kind) {
                call_id
                    .and_then(|call_id| call_indices.get(&(kind.to_string(), call_id.to_string())))
                    .copied()
                    .flatten()
            } else {
                None
            };
            if by_id.is_some() && by_call.is_some() && by_id != by_call {
                return Err(protocol_error(
                    "OpenAI terminal response combined conflicting output identities",
                ));
            }

            let Some(output_index) = by_id.or(by_call) else {
                continue;
            };
            record_terminal_alignment(&mut alignment, output_index, position)?;
        }

        self.validate_terminal_alignment_order(&alignment)?;

        let mut unaligned_by_kind = BTreeMap::<String, BTreeSet<u64>>::new();
        for (output_index, item) in &self.items {
            if alignment.terminal_index(*output_index).is_none() {
                unaligned_by_kind
                    .entry(item.kind().to_string())
                    .or_default()
                    .insert(*output_index);
            }
        }
        let mut next_anchor = vec![None; output.len()];
        let mut following = None;
        for position in (0..output.len()).rev() {
            next_anchor[position] = following;
            if let Some(output_index) = alignment.streamed_index(position) {
                following = Some(output_index);
            }
        }
        let mut previous_anchor = None;

        for (position, terminal) in output.iter().enumerate() {
            if let Some(output_index) = alignment.streamed_index(position) {
                previous_anchor = Some(output_index);
                continue;
            }
            let terminal = terminal.as_object().ok_or_else(|| {
                protocol_error("OpenAI Responses terminal output item must be an object")
            })?;
            let kind = terminal
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    protocol_error("OpenAI Responses terminal output item omitted its type")
                })?;
            let id = terminal
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty());
            if failed_or_cancelled && id.is_some() && matches!(kind, "message" | "reasoning") {
                continue;
            }
            let candidates = unaligned_by_kind.get(kind);
            let has_unaligned_same_kind = candidates.is_some_and(|indices| !indices.is_empty());
            let candidate = candidates.map_or(UniqueAlignmentCandidate::None, |indices| {
                unique_alignment_candidate(indices, previous_anchor, next_anchor[position])
            });

            let allows_position_identity = (kind == "message"
                && (id.is_some() || self.wire_dialect.allows_message_position_identity()))
                || kind == "reasoning";
            if !allows_position_identity {
                if is_portable_kind(kind) && has_unaligned_same_kind {
                    return Err(protocol_error(
                        "OpenAI terminal response could not uniquely align a portable output item",
                    ));
                }
                continue;
            }

            match candidate {
                UniqueAlignmentCandidate::None => {}
                UniqueAlignmentCandidate::One(output_index) => {
                    record_terminal_alignment(&mut alignment, output_index, position)?;
                    if let Some(indices) = unaligned_by_kind.get_mut(kind) {
                        indices.remove(&output_index);
                    }
                    previous_anchor = Some(output_index);
                }
                UniqueAlignmentCandidate::Ambiguous => {
                    return Err(protocol_error(
                        "OpenAI terminal response had an ambiguous positional output identity",
                    ));
                }
            }
        }

        self.validate_terminal_alignment_order(&alignment)?;
        Ok(alignment)
    }

    fn validate_terminal_alignment_order(
        &mut self,
        alignment: &TerminalAlignment,
    ) -> Result<(), Error> {
        let mut previous = None::<(u64, usize)>;
        for (output_index, terminal_index) in &alignment.streamed_to_terminal {
            if let Some((previous_output, previous_terminal)) = previous
                && *terminal_index <= previous_terminal
            {
                let portable = self
                    .items
                    .get(&previous_output)
                    .is_some_and(is_portable_item)
                    || self.items.get(output_index).is_some_and(is_portable_item);
                if portable {
                    return Err(protocol_error(
                        "OpenAI terminal response reordered portable output items",
                    ));
                }
                if [previous_output, *output_index].into_iter().any(|index| {
                    self.items.get(&index).is_some_and(|item| {
                        is_video_kind(item.kind()) || is_timing_kind(item.kind())
                    })
                }) {
                    return Err(protocol_error(
                        "OpenAI terminal response reordered video or timing items",
                    ));
                }
                self.replay_status.record_provider_item_conflict();
            }
            previous = Some((*output_index, *terminal_index));
        }
        Ok(())
    }
}

// Reconcile raw terminal fields with the same null semantics as the typed wire decoder.
fn normalize_nullable_collections(item: &mut Value) {
    fn normalize(value: &mut Value, key: &str) {
        if let Some(field) = value.get_mut(key)
            && field.is_null()
        {
            *field = Value::Array(Vec::new());
        }
    }
    match item.get("type").and_then(Value::as_str) {
        Some("message") => {
            normalize(item, "content");
            if let Some(parts) = item.get_mut("content").and_then(Value::as_array_mut) {
                for part in parts {
                    if part.get("type").and_then(Value::as_str) == Some("output_text") {
                        normalize(part, "annotations");
                    }
                }
            }
        }
        Some("reasoning") => {
            normalize(item, "summary");
            normalize(item, "content");
        }
        _ => {}
    }
}

fn reconcile_terminal_item_value(
    terminal: &mut Map<String, Value>,
    streamed: &OutputItem,
    streamed_complete: bool,
    is_partial: bool,
    dialect: ResponsesWireDialect,
) -> Result<(), Error> {
    if let OutputItem::Video(video) = streamed {
        let fields = video
            .wire()
            .as_object()
            .ok_or_else(|| protocol_error("OpenAI streamed video item must be an object"))?;
        reconcile_video_fields(terminal, fields, streamed_complete);
        return Ok(());
    }
    if let Some(fields) = timing_item_fields(streamed) {
        reconcile_timing_fields(terminal, fields, streamed.kind());
        return Ok(());
    }
    let streamed_value = streamed.to_value().map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "failed to inspect a completed OpenAI Responses output item",
        )
        .with_source(source)
    })?;
    let streamed = streamed_value.as_object().ok_or_else(|| {
        protocol_error("completed OpenAI Responses output item was not an object")
    })?;
    compare_required_terminal_field(terminal, streamed, "type")?;

    match terminal.get("type").and_then(Value::as_str) {
        Some("message") => {
            normalize_missing_terminal_field(
                terminal,
                streamed,
                "id",
                dialect.allows_message_position_identity(),
            )?;
            compare_required_terminal_field(terminal, streamed, "role")?;
            if streamed_complete && dialect.preserve_completed_replay_fields {
                normalize_optional_terminal_identity(terminal, streamed, "phase");
            }
            let omitted_content = is_partial
                && (terminal.get("content").is_none()
                    || terminal
                        .get("content")
                        .and_then(Value::as_array)
                        .is_some_and(Vec::is_empty));
            if streamed_complete && !omitted_content {
                reconcile_message_content_field(terminal, streamed, dialect)?;
            }
        }
        Some("function_call") => {
            normalize_optional_terminal_identity(terminal, streamed, "id");
            for field in ["call_id", "name"] {
                compare_required_terminal_field(terminal, streamed, field)?;
            }
            if streamed_complete {
                compare_function_arguments_field(terminal, streamed)?;
                compare_optional_terminal_field(terminal, streamed, "namespace")?;
                compare_tool_caller_field(terminal, streamed)?;
            }
        }
        Some("reasoning") if streamed_complete && dialect.preserve_completed_replay_fields => {
            normalize_optional_terminal_identity(terminal, streamed, "encrypted_content");
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn reconcile_video_fields(
    terminal: &mut Map<String, Value>,
    streamed: &Map<String, Value>,
    completed: bool,
) {
    if let (Some(Value::Object(terminal)), Some(Value::Object(streamed))) =
        (terminal.get_mut("frames"), streamed.get("frames"))
    {
        fill_missing_fields(terminal, streamed);
        for field in ["crop", "size"] {
            if let (Some(Value::Object(terminal)), Some(Value::Object(streamed))) =
                (terminal.get_mut(field), streamed.get(field))
            {
                fill_missing_fields(terminal, streamed);
            }
        }
    }
    if completed {
        fill_missing_fields(terminal, streamed);
        if let (Some(Value::Object(terminal)), Some(Value::Object(streamed))) =
            (terminal.get_mut("output"), streamed.get("output"))
        {
            fill_missing_fields(terminal, streamed);
            if let (Some(Value::Object(terminal)), Some(Value::Object(streamed))) =
                (terminal.get_mut("audio"), streamed.get("audio"))
            {
                fill_missing_fields(terminal, streamed);
            }
            if let (Some(Value::Array(terminal)), Some(Value::Array(streamed))) =
                (terminal.get_mut("frames"), streamed.get("frames"))
                && terminal.len() == streamed.len()
            {
                for (terminal, streamed) in terminal.iter_mut().zip(streamed) {
                    if let (Some(terminal), Some(streamed)) =
                        (terminal.as_object_mut(), streamed.as_object())
                        && terminal.get("timestamp_seconds") == streamed.get("timestamp_seconds")
                    {
                        fill_missing_fields(terminal, streamed);
                    }
                }
            }
        }
    } else {
        for field in [
            "id",
            "call_id",
            "execution",
            "file_id",
            "video_id",
            "frames",
        ] {
            if terminal.get(field).is_none_or(Value::is_null)
                && let Some(value) = streamed.get(field).filter(|value| !value.is_null())
            {
                terminal.insert(field.to_string(), value.clone());
            }
        }
    }
}

pub(super) fn reconcile_timing_fields(
    later: &mut Map<String, Value>,
    earlier: &Map<String, Value>,
    kind: &str,
) {
    for field in timing_fields(kind).iter().copied().chain(["id"]) {
        if timing_value(later.get(field)).is_none()
            && let Some(value) = timing_value(earlier.get(field))
        {
            later.insert(field.to_string(), value.clone());
        }
    }
}

pub(super) fn timing_value(value: Option<&Value>) -> Option<&Value> {
    value.filter(|value| match value {
        Value::Null => false,
        Value::String(value) => !value.trim().is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
        _ => true,
    })
}

fn fill_missing_fields(terminal: &mut Map<String, Value>, streamed: &Map<String, Value>) {
    for (field, value) in streamed {
        if terminal.get(field).is_none_or(Value::is_null) {
            terminal.insert(field.clone(), value.clone());
        }
    }
}

fn normalize_optional_terminal_identity(
    terminal: &mut Map<String, Value>,
    streamed: &Map<String, Value>,
    field: &'static str,
) {
    if !terminal.contains_key(field)
        && let Some(streamed) = streamed.get(field)
    {
        terminal.insert(field.to_string(), streamed.clone());
    }
}

fn reconcile_message_content_field(
    terminal: &mut Map<String, Value>,
    streamed: &Map<String, Value>,
    dialect: ResponsesWireDialect,
) -> Result<(), Error> {
    let streamed_parts = streamed
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| protocol_error("completed OpenAI message omitted content"))?;
    let terminal_parts = terminal
        .get_mut("content")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| protocol_error("terminal OpenAI message omitted content"))?;
    if terminal_parts.len() != streamed_parts.len() {
        return Err(protocol_error(
            "OpenAI terminal response changed completed message content length",
        ));
    }
    for (terminal_part, streamed_part) in terminal_parts.iter_mut().zip(streamed_parts) {
        reconcile_message_content_part(terminal_part, streamed_part, dialect)?;
    }
    Ok(())
}

fn reconcile_message_content_part(
    terminal: &mut Value,
    streamed: &Value,
    dialect: ResponsesWireDialect,
) -> Result<(), Error> {
    let terminal = terminal
        .as_object_mut()
        .ok_or_else(|| protocol_error("OpenAI terminal message content part must be an object"))?;
    let streamed = streamed
        .as_object()
        .ok_or_else(|| protocol_error("completed OpenAI message content part must be an object"))?;
    compare_required_terminal_field(terminal, streamed, "type")?;
    match terminal.get("type").and_then(Value::as_str) {
        Some("output_text") => {
            compare_required_terminal_field(terminal, streamed, "text")?;
            normalize_missing_terminal_field(
                terminal,
                streamed,
                "annotations",
                dialect.allows_omitted_message_annotations(),
            )
        }
        Some("refusal") => compare_required_terminal_field(terminal, streamed, "refusal"),
        _ => Ok(()),
    }
}

fn normalize_missing_terminal_field(
    terminal: &mut Map<String, Value>,
    streamed: &Map<String, Value>,
    field: &'static str,
    allow_missing: bool,
) -> Result<(), Error> {
    match (terminal.get(field), streamed.get(field)) {
        (None, Some(streamed)) if allow_missing => {
            terminal.insert(field.to_string(), streamed.clone());
            Ok(())
        }
        (None, Some(_)) => Err(protocol_error(
            "OpenAI terminal response omitted a required completed output item field",
        )),
        _ => Ok(()),
    }
}

fn compare_required_terminal_field(
    terminal: &Map<String, Value>,
    streamed: &Map<String, Value>,
    field: &'static str,
) -> Result<(), Error> {
    match (terminal.get(field), streamed.get(field)) {
        (Some(terminal), Some(streamed)) if terminal == streamed => Ok(()),
        _ => Err(protocol_error(
            "OpenAI terminal response changed or omitted completed output semantics",
        )),
    }
}

fn compare_optional_terminal_field(
    terminal: &Map<String, Value>,
    streamed: &Map<String, Value>,
    field: &'static str,
) -> Result<(), Error> {
    if terminal.get(field) == streamed.get(field) {
        Ok(())
    } else {
        Err(protocol_error(
            "OpenAI terminal response changed completed output semantics",
        ))
    }
}

fn compare_function_arguments_field(
    terminal: &Map<String, Value>,
    streamed: &Map<String, Value>,
) -> Result<(), Error> {
    let terminal = terminal
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or_else(|| protocol_error("OpenAI terminal function call omitted arguments"))?;
    let streamed = streamed
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or_else(|| protocol_error("OpenAI completed function call omitted arguments"))?;
    if function_arguments_equal(streamed, terminal)? {
        Ok(())
    } else {
        Err(protocol_error(
            "OpenAI terminal response changed completed function arguments",
        ))
    }
}

fn compare_tool_caller_field(
    terminal: &Map<String, Value>,
    streamed: &Map<String, Value>,
) -> Result<(), Error> {
    match (terminal.get("caller"), streamed.get("caller")) {
        (None, None) => Ok(()),
        (Some(terminal), Some(streamed)) => {
            let terminal = terminal.as_object().ok_or_else(|| {
                protocol_error("OpenAI terminal function caller must be an object")
            })?;
            let streamed = streamed.as_object().ok_or_else(|| {
                protocol_error("OpenAI completed function caller must be an object")
            })?;
            compare_required_terminal_field(terminal, streamed, "type")?;
            compare_optional_terminal_field(terminal, streamed, "caller_id")
        }
        _ => Err(protocol_error(
            "OpenAI terminal response changed completed function caller semantics",
        )),
    }
}

fn record_terminal_alignment(
    alignment: &mut TerminalAlignment,
    output_index: u64,
    terminal_index: usize,
) -> Result<(), Error> {
    if alignment.streamed_to_terminal.contains_key(&output_index)
        || alignment.terminal_to_streamed[terminal_index].is_some()
    {
        return Err(protocol_error(
            "OpenAI terminal response duplicated a streamed output identity",
        ));
    }
    alignment
        .streamed_to_terminal
        .insert(output_index, terminal_index);
    alignment.terminal_to_streamed[terminal_index] = Some(output_index);
    Ok(())
}

fn has_stable_call_identity(kind: &str) -> bool {
    is_video_kind(kind)
        || matches!(
            kind,
            "function_call"
                | "custom_tool_call"
                | "tool_search_call"
                | "program"
                | "program_output"
                | "clock_call"
                | "clock_call_output"
        )
}
