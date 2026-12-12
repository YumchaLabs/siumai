use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use serde_json::{Map, Value};
use siumai_core::{Error, ErrorKind};

use crate::outbound::json_size;

use super::video::{ResponsesVideoExecution, ResponsesVideoItem};
use super::wire::{OutputItem, ResponseStatus, ResponseWire};

/// Maximum encoded size of an item in native Responses history.
pub const MAX_NATIVE_RESPONSES_ITEM_BYTES: usize = 96 * 1024 * 1024;
/// Maximum aggregate encoded native continuation size, before lower transport limits apply.
pub const MAX_NATIVE_RESPONSES_INPUT_BYTES: usize = 128 * 1024 * 1024;
pub(super) const MAX_NATIVE_RESPONSES_ITEMS: usize = 16_384;

pub(super) fn is_timing_kind(kind: &str) -> bool {
    !timing_fields(kind).is_empty()
}

pub(super) fn timing_fields(kind: &str) -> &'static [&'static str] {
    match kind {
        "reasoning_deadline" => &["deadline", "reason"],
        "current_time_reminder" => &["current_time"],
        "clock_call" => &["call_id"],
        "clock_call_output" => &["call_id", "output"],
        _ => &[],
    }
}

pub(super) fn timing_item_fields(item: &OutputItem) -> Option<&Map<String, Value>> {
    if !is_timing_kind(item.kind()) {
        return None;
    }
    match item {
        OutputItem::ProviderTool(item) => Some(&item.raw),
        OutputItem::Unknown(item) => Some(&item.raw),
        _ => None,
    }
}

pub(super) fn validate_timing_item(item: &OutputItem) -> Result<(), Error> {
    if let Some(fields) = timing_item_fields(item) {
        for field in timing_fields(item.kind()).iter().copied().chain(["id"]) {
            let value = fields.get(field).and_then(Value::as_str);
            if !value.is_some_and(|value| {
                if matches!(field, "id" | "call_id") {
                    valid_id(value)
                } else {
                    !value.trim().is_empty()
                }
            }) {
                return Err(Error::invalid_input(match field {
                    "deadline" => "OpenAI reasoning_deadline history requires a non-empty deadline",
                    "reason" => "OpenAI reasoning_deadline history requires a non-empty reason",
                    "current_time" => {
                        "OpenAI current_time_reminder history requires a non-empty current_time"
                    }
                    "output" => "OpenAI clock_call_output history requires a non-empty output",
                    _ => "OpenAI timing history requires valid item and call IDs",
                }));
            }
        }
    }
    Ok(())
}

/// Check that a terminal resource has complete item identities and call state.
/// Media URLs are required when serializing inline history. A stored continuation uses the ID.
pub fn validate_native_output(response: &ResponseWire) -> Result<(), Error> {
    if !matches!(
        response.status,
        ResponseStatus::Completed | ResponseStatus::Incomplete
    ) {
        return Err(Error::invalid_input(
            "native Responses history requires a completed or incomplete terminal resource",
        ));
    }
    if !valid_id(&response.id) {
        return Err(Error::invalid_input(
            "native Responses history requires a valid response ID",
        ));
    }
    let mut budget = NativeInputBudget::new(MAX_NATIVE_RESPONSES_INPUT_BYTES);
    let mut ids = BTreeSet::new();
    let mut call_ids = BTreeSet::new();
    for item in &response.output {
        let id = item.id().filter(|id| valid_id(id)).ok_or_else(|| {
            Error::invalid_input("native Responses history requires a valid output item ID")
        })?;
        if !ids.insert(id) {
            return Err(Error::invalid_input(
                "native Responses history reused an output item ID",
            ));
        }
        if let Some(call_id) = item.call_id()
            && (!valid_id(call_id) || !call_ids.insert((item.kind(), call_id)))
        {
            return Err(Error::invalid_input(
                "native Responses history reused or supplied an invalid call ID",
            ));
        }
        validate_timing_item(item)?;
        budget.charge(item)?;
    }
    validate_video_history(&response.output)?;
    Ok(())
}

pub(super) fn validate_video_history(items: &[OutputItem]) -> Result<(), Error> {
    let mut calls = BTreeMap::new();
    let mut outputs = BTreeSet::new();
    for item in items {
        let OutputItem::Video(item) = item else {
            continue;
        };
        let item = item.complete().ok_or_else(incomplete_video_item)?;
        let (call_id, is_metadata, is_output) = match item {
            ResponsesVideoItem::MetadataCall(call) => (call.call_id.as_str(), true, false),
            ResponsesVideoItem::ReadCall(call) => (call.call_id.as_str(), false, false),
            ResponsesVideoItem::MetadataOutput(output) => (output.call_id.as_str(), true, true),
            ResponsesVideoItem::ReadOutput(output) => (output.call_id.as_str(), false, true),
        };
        let identity = (is_metadata, item.execution());
        if is_output {
            let previous = calls.get(call_id);
            if !outputs.insert(call_id)
                || previous.is_some_and(|previous| *previous != identity)
                || (previous.is_none() && item.execution() == ResponsesVideoExecution::Server)
            {
                return Err(Error::invalid_input(
                    "OpenAI native video results must match their preceding calls",
                ));
            }
        } else if calls.insert(call_id, identity).is_some() || outputs.contains(call_id) {
            return Err(Error::invalid_input(
                "OpenAI native history reused or reordered a video call ID",
            ));
        }
    }
    if calls.into_iter().any(|(id, (_, execution))| {
        execution == ResponsesVideoExecution::Server && !outputs.contains(id)
    }) {
        return Err(Error::invalid_input(
            "OpenAI native history is missing a hosted video result",
        ));
    }
    Ok(())
}

pub(super) fn valid_id(id: &str) -> bool {
    id.len() <= 512 && !id.trim().is_empty() && !id.chars().any(char::is_control)
}

pub(super) fn validate_replay_item(item: &OutputItem) -> Result<(), Error> {
    validate_timing_item(item)?;
    if let OutputItem::Video(video) = item {
        video
            .complete()
            .ok_or_else(incomplete_video_item)?
            .validate_replay()?;
    }
    Ok(())
}

fn incomplete_video_item() -> Error {
    Error::invalid_input("OpenAI native history contains an incomplete video call or output")
}

pub(super) fn measure_input_item(item: &impl Serialize, maximum: usize) -> Result<usize, Error> {
    json_size(item, maximum).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "OpenAI native Responses input exceeds its byte limit",
        )
        .with_source(source)
    })
}

pub(super) struct NativeInputBudget {
    remaining: usize,
    items: usize,
}

impl NativeInputBudget {
    pub(super) fn new(maximum: usize) -> Self {
        Self {
            remaining: maximum.min(MAX_NATIVE_RESPONSES_INPUT_BYTES),
            items: 0,
        }
    }

    pub(super) fn charge(&mut self, item: &impl Serialize) -> Result<(), Error> {
        let next = self.next_limit()?;
        self.record(measure_input_item(item, next)?);
        Ok(())
    }

    pub(super) fn encode_video(
        &mut self,
        output: &super::video::ResponsesClientVideoOutput,
    ) -> Result<Value, Error> {
        let next = self.next_limit()?;
        let (item, bytes) = output.encode(next)?;
        self.record(bytes);
        Ok(item)
    }

    pub(super) fn next_limit(&self) -> Result<usize, Error> {
        if self.items >= MAX_NATIVE_RESPONSES_ITEMS {
            return Err(Error::invalid_input(
                "OpenAI native Responses history exceeded its item-count limit",
            ));
        }
        Ok(self
            .remaining
            .saturating_sub(usize::from(self.items != 0))
            .min(MAX_NATIVE_RESPONSES_ITEM_BYTES))
    }

    fn record(&mut self, bytes: usize) {
        self.remaining -= bytes + usize::from(self.items != 0);
        self.items += 1;
    }
}
