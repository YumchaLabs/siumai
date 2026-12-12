use siumai_core::{Error, LanguageStreamEvent};

use super::super::response::protocol_error;
use super::super::wire::{
    AnnotationWire, MessageItemWire, OutputContentPart, OutputItem, ReasoningTextWire,
    ToolCallerWire,
};
use super::event::{ResponsesStreamEvent, required_u64};
use super::tool_input::function_arguments_equal;
use super::{ResponsesReplayStatus, ResponsesStreamDecoder};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StreamItemKind {
    Message,
    Reasoning,
    FunctionCall,
    CustomToolCall,
}

impl StreamItemKind {
    const fn matches(self, item: &OutputItem) -> bool {
        matches!(
            (self, item),
            (Self::Message, OutputItem::Message(_))
                | (Self::Reasoning, OutputItem::Reasoning(_))
                | (Self::FunctionCall, OutputItem::FunctionCall(_))
                | (Self::CustomToolCall, OutputItem::CustomToolCall(_))
        )
    }
}

impl ResponsesStreamDecoder {
    pub(super) fn output_item_added(
        &mut self,
        event: &ResponsesStreamEvent,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let output_index = required_u64(event.wire(), "output_index")?;
        if self.items.contains_key(&output_index) {
            return Err(protocol_error(
                "OpenAI Responses stream reused an output index",
            ));
        }
        self.turn_budget
            .ensure_output_items(self.items.len().saturating_add(1))?;
        let item = event
            .item()
            .cloned()
            .ok_or_else(|| protocol_error("OpenAI Responses output-item event omitted its item"))?;
        let item_id = item
            .id()
            .ok_or_else(|| protocol_error("OpenAI Responses output item omitted its item ID"))?;
        if item_id.is_empty() || self.item_indices.contains_key(item_id) {
            return Err(protocol_error(
                "OpenAI Responses stream reused or omitted an output item ID",
            ));
        }
        self.item_indices.insert(item_id.to_string(), output_index);

        let mut events = Vec::new();
        match &item {
            OutputItem::FunctionCall(call) => {
                self.start_tool_input(
                    item_id,
                    &call.call_id,
                    &call.name,
                    &call.arguments,
                    false,
                    &mut events,
                )?;
            }
            OutputItem::CustomToolCall(call) => {
                self.start_tool_input(
                    item_id,
                    &call.call_id,
                    &call.name,
                    &call.input,
                    true,
                    &mut events,
                )?;
            }
            _ => {}
        }
        self.items.insert(output_index, item);
        Ok(events)
    }

    pub(super) fn output_item_done(
        &mut self,
        event: &ResponsesStreamEvent,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let output_index = required_u64(event.wire(), "output_index")?;
        if self.completed_items.contains(&output_index) {
            return Err(protocol_error(
                "OpenAI Responses stream completed an output item more than once",
            ));
        }
        let item = event
            .item()
            .cloned()
            .ok_or_else(|| protocol_error("OpenAI Responses output-item event omitted its item"))?;
        let item_id = item
            .id()
            .ok_or_else(|| protocol_error("OpenAI Responses output item omitted its item ID"))?;
        let expected_index = self.item_indices.get(item_id).copied().ok_or_else(|| {
            protocol_error("OpenAI Responses completed an item that was never added")
        })?;
        if expected_index != output_index {
            return Err(protocol_error(
                "OpenAI Responses output item changed its output index",
            ));
        }
        if self
            .items
            .get(&output_index)
            .is_some_and(|added| added.kind() != item.kind())
        {
            return Err(protocol_error(
                "OpenAI Responses output item changed its type",
            ));
        }
        let added = self.items.get(&output_index).cloned().ok_or_else(|| {
            protocol_error("OpenAI Responses completed an item that was never added")
        })?;
        compare_item_transition(&added, &item, false, &mut self.replay_status)?;

        let mut events = Vec::new();
        match &item {
            OutputItem::Message(message) => self.finish_message(message, false, &mut events)?,
            OutputItem::Reasoning(reasoning) => {
                self.finish_reasoning_item(item_id, reasoning, false, &mut events)?;
            }
            OutputItem::FunctionCall(call) => {
                self.sync_function_call(item_id, call, &mut events)?;
            }
            OutputItem::CustomToolCall(call) => {
                self.validate_custom_tool_call(item_id, call)?;
            }
            OutputItem::Program(_) | OutputItem::ProgramOutput(_) => {}
            OutputItem::ProviderTool(_) | OutputItem::Unknown(_) => {}
        }
        self.items.insert(output_index, item);
        self.completed_items.insert(output_index);
        Ok(events)
    }

    pub(super) fn ensure_known_item_kind(
        &self,
        item_id: &str,
        expected: StreamItemKind,
    ) -> Result<(), Error> {
        let output_index = self.item_indices.get(item_id).ok_or_else(|| {
            protocol_error("OpenAI Responses delta referenced an unknown output item")
        })?;
        if self.completed_items.contains(output_index) {
            return Err(protocol_error(
                "OpenAI Responses delta referenced a completed output item",
            ));
        }
        let item = self.items.get(output_index).ok_or_else(|| {
            protocol_error("OpenAI Responses delta referenced an untracked output item")
        })?;
        if !expected.matches(item) {
            return Err(protocol_error(
                "OpenAI Responses event targeted an incompatible output item type",
            ));
        }
        Ok(())
    }

    pub(super) fn complete_portable_item(
        &mut self,
        streamed: &OutputItem,
        terminal: &OutputItem,
        is_partial: bool,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        let item_id = streamed
            .id()
            .ok_or_else(|| protocol_error("OpenAI portable output item omitted its identity"))?
            .to_string();
        if streamed.kind() != terminal.kind() {
            return Err(protocol_error(
                "OpenAI terminal response changed an in-progress output item type",
            ));
        }
        compare_item_transition(streamed, terminal, true, &mut self.replay_status)?;
        match terminal {
            OutputItem::Message(message) => self.finish_message(message, is_partial, events)?,
            OutputItem::Reasoning(reasoning) => {
                self.finish_reasoning_item(&item_id, reasoning, is_partial, events)?;
            }
            OutputItem::FunctionCall(call) => self.sync_function_call(&item_id, call, events)?,
            _ => unreachable!("complete_portable_item only accepts portable items"),
        }
        Ok(())
    }
}

pub(super) fn compare_terminal_item(
    streamed: &OutputItem,
    terminal: &OutputItem,
    compare_semantics: bool,
    replay_status: &mut ResponsesReplayStatus,
) -> Result<(), Error> {
    if streamed.kind() != terminal.kind() {
        return Err(protocol_error(
            "OpenAI terminal response changed a streamed output item identity",
        ));
    }
    if streamed.id() != terminal.id() {
        match streamed {
            OutputItem::FunctionCall(_) | OutputItem::Message(_) | OutputItem::Reasoning(_) => {
                replay_status.record_item_identity_conflict()
            }
            _ => replay_status.record_provider_item_conflict(),
        }
    }
    if !compare_semantics {
        return Ok(());
    }

    match (streamed, terminal) {
        (OutputItem::FunctionCall(_), OutputItem::FunctionCall(_)) => {
            if !function_calls_semantically_equal(streamed, terminal)? {
                return Err(protocol_error(
                    "OpenAI terminal response changed completed streamed function semantics",
                ));
            }
        }
        (OutputItem::Message(streamed), OutputItem::Message(terminal)) => {
            let (portable_equal, native_conflict) = messages_semantically_equal(streamed, terminal);
            if !portable_equal {
                return Err(protocol_error(
                    "OpenAI terminal response changed completed streamed message semantics",
                ));
            }
            if native_conflict {
                replay_status.record_provider_item_conflict();
            }
        }
        (OutputItem::Reasoning(streamed), OutputItem::Reasoning(terminal)) => {
            if !reasoning_text_semantically_equal(&streamed.summary, &terminal.summary)
                || !reasoning_text_semantically_equal(&streamed.content, &terminal.content)
            {
                return Err(protocol_error(
                    "OpenAI terminal response changed portable reasoning text",
                ));
            }
            if streamed.encrypted_content != terminal.encrypted_content {
                replay_status.record_reasoning_state_conflict();
            }
        }
        (OutputItem::CustomToolCall(streamed), OutputItem::CustomToolCall(terminal)) => {
            if streamed != terminal {
                replay_status.record_provider_item_conflict();
            }
        }
        (OutputItem::Program(streamed), OutputItem::Program(terminal)) => {
            if streamed != terminal {
                replay_status.record_provider_item_conflict();
            }
        }
        (OutputItem::ProgramOutput(streamed), OutputItem::ProgramOutput(terminal)) => {
            if streamed != terminal {
                replay_status.record_provider_item_conflict();
            }
        }
        (streamed, terminal) if streamed != terminal => {
            replay_status.record_provider_item_conflict();
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn compare_item_transition(
    added: &OutputItem,
    completed: &OutputItem,
    allow_item_id_drift: bool,
    replay_status: &mut ResponsesReplayStatus,
) -> Result<(), Error> {
    if added.kind() != completed.kind() {
        return Err(protocol_error(
            "OpenAI completed output item changed its established identity",
        ));
    }
    if added.id() != completed.id() {
        if allow_item_id_drift {
            replay_status.record_item_identity_conflict();
        } else {
            return Err(protocol_error(
                "OpenAI completed output item changed its established identity",
            ));
        }
    }

    match (added, completed) {
        (OutputItem::Message(added), OutputItem::Message(completed)) => {
            if added.role != completed.role {
                return Err(protocol_error(
                    "OpenAI completed message changed its established role",
                ));
            }
        }
        (OutputItem::Reasoning(added), OutputItem::Reasoning(completed)) => {
            if stable_optional_changed(
                added.encrypted_content.as_deref(),
                completed.encrypted_content.as_deref(),
            ) {
                replay_status.record_reasoning_state_conflict();
            }
        }
        (OutputItem::FunctionCall(added), OutputItem::FunctionCall(completed)) => {
            if added.call_id != completed.call_id || added.name != completed.name {
                return Err(protocol_error(
                    "OpenAI completed function call changed its executable identity",
                ));
            }
            if stable_optional_changed(added.namespace.as_deref(), completed.namespace.as_deref())
                || (added.caller.is_some()
                    && !tool_callers_semantically_equal(
                        added.caller.as_ref(),
                        completed.caller.as_ref(),
                    ))
            {
                return Err(protocol_error(
                    "OpenAI completed function call changed its caller identity",
                ));
            }
        }
        (OutputItem::CustomToolCall(added), OutputItem::CustomToolCall(completed)) => {
            if added.call_id != completed.call_id
                || added.name != completed.name
                || stable_optional_changed(
                    added.namespace.as_deref(),
                    completed.namespace.as_deref(),
                )
                || stable_optional_changed(added.caller.as_ref(), completed.caller.as_ref())
                || (!added.input.is_empty() && !completed.input.starts_with(&added.input))
            {
                replay_status.record_provider_item_conflict();
            }
        }
        (OutputItem::Program(added), OutputItem::Program(completed)) => {
            if added.call_id != completed.call_id
                || added.code != completed.code
                || added.fingerprint != completed.fingerprint
            {
                replay_status.record_provider_item_conflict();
            }
        }
        (OutputItem::ProgramOutput(added), OutputItem::ProgramOutput(completed)) => {
            if added.call_id != completed.call_id {
                replay_status.record_provider_item_conflict();
            }
        }
        (OutputItem::ProviderTool(added), OutputItem::ProviderTool(completed)) => {
            if stable_optional_changed(added.call_id(), completed.call_id())
                || stable_optional_changed(added.caller(), completed.caller())
            {
                replay_status.record_provider_item_conflict();
            }
        }
        (OutputItem::Unknown(added), OutputItem::Unknown(completed)) => {
            if stable_optional_changed(added.call_id(), completed.call_id())
                || stable_optional_changed(added.caller(), completed.caller())
            {
                replay_status.record_provider_item_conflict();
            }
        }
        _ => {
            return Err(protocol_error(
                "OpenAI completed output item changed its established type",
            ));
        }
    }
    Ok(())
}

fn stable_optional_changed<T: PartialEq>(established: Option<T>, completed: Option<T>) -> bool {
    established.is_some() && established != completed
}

fn reasoning_text_semantically_equal(
    streamed: &[ReasoningTextWire],
    terminal: &[ReasoningTextWire],
) -> bool {
    streamed.len() == terminal.len()
        && streamed.iter().zip(terminal).all(|(streamed, terminal)| {
            streamed.kind == terminal.kind && streamed.text == terminal.text
        })
}

fn messages_semantically_equal(
    streamed: &MessageItemWire,
    terminal: &MessageItemWire,
) -> (bool, bool) {
    if streamed.role != terminal.role || streamed.content.len() != terminal.content.len() {
        return (false, false);
    }
    let mut native_conflict = false;
    for (streamed, terminal) in streamed.content.iter().zip(&terminal.content) {
        match (streamed, terminal) {
            (OutputContentPart::Text(streamed), OutputContentPart::Text(terminal)) => {
                if streamed.text != terminal.text {
                    return (false, false);
                }
                let (annotations_equal, annotation_native_conflict) =
                    annotations_semantically_equal(&streamed.annotations, &terminal.annotations);
                if !annotations_equal {
                    return (false, false);
                }
                native_conflict |= annotation_native_conflict;
            }
            (OutputContentPart::Refusal(streamed), OutputContentPart::Refusal(terminal)) => {
                if streamed.refusal != terminal.refusal {
                    return (false, false);
                }
            }
            (OutputContentPart::Unknown(streamed), OutputContentPart::Unknown(terminal)) => {
                if streamed.raw != terminal.raw {
                    native_conflict = true;
                }
            }
            _ => return (false, false),
        }
    }
    (true, native_conflict)
}

fn annotations_semantically_equal(
    streamed: &[AnnotationWire],
    terminal: &[AnnotationWire],
) -> (bool, bool) {
    if streamed.len() != terminal.len() {
        return (false, false);
    }
    let mut native_conflict = false;
    for (streamed, terminal) in streamed.iter().zip(terminal) {
        if streamed.kind != terminal.kind {
            return (false, false);
        }
        for field in [
            "file_id",
            "container_id",
            "url",
            "title",
            "filename",
            "start_index",
            "end_index",
        ] {
            if streamed.fields.get(field) != terminal.fields.get(field) {
                return (false, false);
            }
        }
        native_conflict |= streamed != terminal;
    }
    (true, native_conflict)
}

pub(super) fn is_portable_item(item: &OutputItem) -> bool {
    matches!(
        item,
        OutputItem::Message(_) | OutputItem::Reasoning(_) | OutputItem::FunctionCall(_)
    )
}

pub(super) fn is_portable_kind(kind: &str) -> bool {
    matches!(kind, "message" | "reasoning" | "function_call")
}

fn function_calls_semantically_equal(
    streamed: &OutputItem,
    terminal: &OutputItem,
) -> Result<bool, Error> {
    match (streamed, terminal) {
        (OutputItem::FunctionCall(streamed), OutputItem::FunctionCall(terminal)) => Ok(streamed
            .call_id
            == terminal.call_id
            && streamed.name == terminal.name
            && streamed.namespace == terminal.namespace
            && tool_callers_semantically_equal(streamed.caller.as_ref(), terminal.caller.as_ref())
            && function_arguments_equal(&streamed.arguments, &terminal.arguments)?),
        _ => Ok(false),
    }
}

fn tool_callers_semantically_equal(
    streamed: Option<&ToolCallerWire>,
    terminal: Option<&ToolCallerWire>,
) -> bool {
    match (streamed, terminal) {
        (None, None) => true,
        (Some(streamed), Some(terminal)) => {
            streamed.kind == terminal.kind && streamed.caller_id == terminal.caller_id
        }
        _ => false,
    }
}
