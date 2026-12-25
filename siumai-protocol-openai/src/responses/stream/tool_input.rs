use serde_json::Value;
use siumai_core::{
    DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind, ExecutionOwner, LanguageStreamEvent,
};

use super::super::response::protocol_error;
use super::super::wire::{CustomToolCallItemWire, FunctionCallItemWire, StreamEventWire};
use super::ResponsesStreamDecoder;
use super::event::{required_delta, required_str};
use super::items::StreamItemKind;

#[derive(Debug, Default)]
pub(super) struct ToolInputAssembly {
    call_id: String,
    name: String,
    input: String,
    custom: bool,
    done: bool,
}

impl ResponsesStreamDecoder {
    pub(super) fn tool_input_delta(
        &mut self,
        event: &StreamEventWire,
        custom: bool,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event, "item_id")?;
        self.ensure_known_item_kind(
            item_id,
            if custom {
                StreamItemKind::CustomToolCall
            } else {
                StreamItemKind::FunctionCall
            },
        )?;
        let assembly = self
            .tool_inputs
            .get_mut(item_id)
            .ok_or_else(|| protocol_error("OpenAI tool-input delta preceded its output item"))?;
        if assembly.custom != custom {
            return Err(protocol_error(
                "OpenAI tool-input event changed its tool kind",
            ));
        }
        if assembly.done {
            return Err(protocol_error(
                "OpenAI tool-input delta arrived after completion",
            ));
        }
        let delta = required_delta(event)?;
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        append_tool_input(&mut assembly.input, delta)?;
        Ok(vec![LanguageStreamEvent::ToolInputDelta {
            id: assembly.call_id.clone(),
            delta: delta.to_owned(),
        }])
    }

    pub(super) fn tool_input_done(
        &mut self,
        event: &StreamEventWire,
        custom: bool,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event, "item_id")?;
        self.ensure_known_item_kind(
            item_id,
            if custom {
                StreamItemKind::CustomToolCall
            } else {
                StreamItemKind::FunctionCall
            },
        )?;
        let field = if custom { "input" } else { "arguments" };
        let completed = required_str(event, field)?.to_string();
        ensure_tool_input_limit(&completed)?;
        let assembly = self.tool_inputs.get_mut(item_id).ok_or_else(|| {
            protocol_error("OpenAI tool-input completion preceded its output item")
        })?;
        if assembly.done {
            return Err(protocol_error(
                "OpenAI tool-input completion was emitted more than once",
            ));
        }
        if assembly.custom != custom {
            return Err(protocol_error(
                "OpenAI tool-input completion changed its tool kind",
            ));
        }
        let mut custom_conflict = false;
        let suffix = if assembly.input == completed {
            None
        } else if let Some(suffix) = completed.strip_prefix(&assembly.input) {
            (!suffix.is_empty()).then(|| suffix.to_string())
        } else if !custom && function_arguments_equal(&assembly.input, &completed)? {
            None
        } else if custom {
            custom_conflict = true;
            None
        } else {
            return Err(protocol_error(
                "OpenAI tool-input completion disagreed with its streamed deltas",
            ));
        };
        let mut events = Vec::new();
        if let Some(delta) = suffix {
            events.push(LanguageStreamEvent::ToolInputDelta {
                id: assembly.call_id.clone(),
                delta,
            });
        }
        assembly.input = completed;
        assembly.done = true;
        if custom_conflict {
            self.replay_status.record_provider_item_conflict();
        }
        Ok(events)
    }

    pub(super) fn start_tool_input(
        &mut self,
        item_id: &str,
        call_id: &str,
        name: &str,
        initial_input: &str,
        custom: bool,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        if call_id.is_empty() || name.is_empty() || self.tool_inputs.contains_key(item_id) {
            return Err(protocol_error(
                "OpenAI tool output item omitted or reused its identity",
            ));
        }
        ensure_tool_input_limit(initial_input)?;
        self.tool_inputs.insert(
            item_id.to_string(),
            ToolInputAssembly {
                call_id: call_id.to_string(),
                name: name.to_string(),
                input: initial_input.to_string(),
                custom,
                done: false,
            },
        );
        events.push(LanguageStreamEvent::ToolInputStart {
            id: call_id.to_string(),
            name: name.to_string(),
            owner: ExecutionOwner::Local,
        });
        if !initial_input.is_empty() {
            events.push(LanguageStreamEvent::ToolInputDelta {
                id: call_id.to_string(),
                delta: initial_input.to_string(),
            });
        }
        Ok(())
    }

    pub(super) fn sync_function_call(
        &mut self,
        item_id: &str,
        call: &FunctionCallItemWire,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        let assembly = self
            .tool_inputs
            .get_mut(item_id)
            .ok_or_else(|| protocol_error("OpenAI function call completed before it was added"))?;
        if assembly.call_id != call.call_id || assembly.name != call.name {
            return Err(protocol_error("OpenAI function call changed its identity"));
        }
        ensure_tool_input_limit(&call.arguments)?;
        let suffix = if assembly.input == call.arguments {
            None
        } else if !assembly.done {
            if let Some(suffix) = call.arguments.strip_prefix(&assembly.input) {
                (!suffix.is_empty()).then(|| suffix.to_string())
            } else if function_arguments_equal(&assembly.input, &call.arguments)? {
                None
            } else {
                return Err(protocol_error(
                    "OpenAI function call arguments disagreed with streamed deltas",
                ));
            }
        } else if function_arguments_equal(&assembly.input, &call.arguments)? {
            None
        } else {
            return Err(protocol_error(
                "OpenAI function call arguments disagreed with streamed deltas",
            ));
        };
        if !assembly.custom
            && let Some(delta) = suffix
        {
            events.push(LanguageStreamEvent::ToolInputDelta {
                id: assembly.call_id.clone(),
                delta,
            });
        }
        assembly.input.clone_from(&call.arguments);
        assembly.done = true;
        Ok(())
    }

    pub(super) fn validate_custom_tool_call(
        &mut self,
        item_id: &str,
        call: &CustomToolCallItemWire,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        ensure_tool_input_limit(&call.input)?;
        let assembly = self.tool_inputs.get_mut(item_id).ok_or_else(|| {
            protocol_error("OpenAI custom tool call completed before it was added")
        })?;
        if !assembly.custom {
            return Err(protocol_error(
                "OpenAI custom tool call changed its established tool kind",
            ));
        }
        let suffix = if !assembly.done {
            call.input
                .strip_prefix(&assembly.input)
                .filter(|suffix| !suffix.is_empty())
                .map(str::to_owned)
        } else {
            None
        };
        let input_conflict = (assembly.done && assembly.input != call.input)
            || (!assembly.done && !call.input.starts_with(&assembly.input));
        if let Some(delta) = suffix {
            events.push(LanguageStreamEvent::ToolInputDelta {
                id: assembly.call_id.clone(),
                delta,
            });
        }
        assembly.input.clone_from(&call.input);
        assembly.done = true;
        if input_conflict {
            self.replay_status.record_provider_item_conflict();
        }
        Ok(())
    }
}

pub(super) fn function_arguments_equal(streamed: &str, terminal: &str) -> Result<bool, Error> {
    ensure_tool_input_limit(streamed)?;
    ensure_tool_input_limit(terminal)?;
    if streamed == terminal {
        return Ok(true);
    }
    let streamed = serde_json::from_str::<Value>(streamed).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "OpenAI streamed function call ended with malformed JSON arguments",
        )
        .with_source(source)
    })?;
    let terminal = serde_json::from_str::<Value>(terminal).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "OpenAI terminal function call contained malformed JSON arguments",
        )
        .with_source(source)
    })?;
    Ok(streamed == terminal)
}

fn ensure_tool_input_limit(input: &str) -> Result<(), Error> {
    if input.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "OpenAI Responses streamed tool input exceeded the byte limit",
        ));
    }
    Ok(())
}

fn append_tool_input(buffer: &mut String, delta: &str) -> Result<(), Error> {
    if buffer
        .len()
        .checked_add(delta.len())
        .is_none_or(|total| total > DEFAULT_TOOL_INPUT_BYTE_LIMIT)
    {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "OpenAI Responses streamed tool input exceeded the byte limit",
        ));
    }
    buffer.push_str(delta);
    Ok(())
}
