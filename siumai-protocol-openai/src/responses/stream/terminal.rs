use std::collections::BTreeMap;

use siumai_core::{
    ContentPart, Error, ErrorKind, LanguageStreamEvent, PartialLanguageOutput,
    PartialLanguageOutputBudget, PartialLanguageOutputPart, StreamTerminal, UsageUpdate,
};

use crate::openai_error::classify_stream_error;
use crate::outbound::json_size;

use super::super::replay::{is_timing_kind, validate_video_history};
use super::super::response::{
    append_partial_content, decode_usage, failed_response_error, native_projection_limited,
    partial_output, project_response, protocol_error,
};
use super::super::wire::{OutputItem, ResponseStatus, ResponseWire};
use super::ResponsesStreamDecoder;
use super::alignment::TerminalAlignment;
use super::event::{ResponsesStreamEvent, encode_event_value};
use super::items::{compare_item_transition, compare_terminal_item, is_portable_item};

enum RetainedOutputItem {
    Native(Box<OutputItem>),
    Observed(Vec<PartialLanguageOutputPart>),
}

struct TerminalReconciliation {
    events: Vec<LanguageStreamEvent>,
    partial_content: Vec<PartialLanguageOutputPart>,
}

impl RetainedOutputItem {
    fn call_id(&self) -> Option<&str> {
        match self {
            Self::Native(item) => item.call_id(),
            Self::Observed(_) => None,
        }
    }
}

impl ResponsesStreamDecoder {
    pub(super) fn terminal_event(
        &mut self,
        event: &ResponsesStreamEvent,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let mut projected_value = event.raw_response().cloned().ok_or_else(|| {
            protocol_error("OpenAI Responses terminal event omitted its response")
        })?;
        let alignment = self.reconcile_terminal_value(&mut projected_value)?;
        let mut projected =
            serde_json::from_value::<ResponseWire>(projected_value).map_err(|source| {
                Error::new(
                    ErrorKind::Protocol,
                    "OpenAI Responses terminal event contained a malformed response resource",
                )
                .with_source(source)
            })?;
        let expected = match event.kind_str() {
            "response.completed" => "completed",
            "response.incomplete" => "incomplete",
            "response.cancelled" => "cancelled",
            "response.failed" => "failed",
            _ => unreachable!("terminal dispatch only passes terminal events"),
        };
        if projected.status.as_str() != expected {
            return Err(protocol_error(
                "OpenAI Responses terminal event disagreed with response status",
            ));
        }
        let terminal_status = projected.status.clone();
        let TerminalReconciliation {
            events: completion_events,
            partial_content,
        } = self.reconcile_terminal_items(&mut projected, &alignment, &terminal_status)?;
        let mut events = self.observe_identity(&projected)?;
        events.extend(completion_events);
        self.replay_status.settle_with_terminal_resource();
        if let Some(usage) = &projected.usage {
            let usage = decode_usage(usage);
            self.observe_usage(&usage);
            events.push(LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage)));
        }
        let terminal = match &projected.status {
            ResponseStatus::Completed | ResponseStatus::Incomplete => {
                match project_response(
                    &projected,
                    &self.scope,
                    &self.requested_model,
                    self.replay_status.is_available(),
                ) {
                    Ok(response) => {
                        events.extend(response.content().iter().filter_map(|part| match part {
                            ContentPart::ToolCall(call) => {
                                Some(LanguageStreamEvent::ToolCall(call.clone()))
                            }
                            _ => None,
                        }));
                        StreamTerminal::Completed {
                            response: Box::new(response),
                        }
                    }
                    Err(error) if native_projection_limited(&projected, &error) => {
                        let mut content = Vec::new();
                        for item in &projected.output {
                            append_partial_content(item, &mut content);
                        }
                        self.failed_terminal(error, content)
                    }
                    Err(error) => return Err(error),
                }
            }
            ResponseStatus::Cancelled => StreamTerminal::Cancelled {
                reason: "OpenAI cancelled the Responses generation".to_string(),
                partial: self.bounded_partial(partial_content),
            },
            ResponseStatus::Failed => self.failed_terminal(
                failed_response_error(
                    &projected,
                    &self.scope,
                    &self.requested_model,
                    self.response_diagnostics.clone(),
                ),
                partial_content,
            ),
            ResponseStatus::Queued | ResponseStatus::InProgress | ResponseStatus::Other(_) => {
                return Err(protocol_error(
                    "OpenAI Responses terminal event carried a non-terminal status",
                ));
            }
        };
        self.terminal_response = Some(projected);
        events.push(LanguageStreamEvent::Terminal(terminal));
        Ok(events)
    }

    pub(super) fn error_event(
        &mut self,
        event: &ResponsesStreamEvent,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let envelope = encode_event_value(event.wire())?;
        event
            .error()
            .ok_or_else(|| protocol_error("OpenAI Responses error event omitted its error"))?;
        let error = classify_stream_error(
            &envelope,
            self.response_diagnostics.clone(),
            "OpenAI emitted an error after establishing the Responses stream",
        );
        self.replay_status.settle_without_terminal_resource();
        let content = self
            .items
            .values()
            .flat_map(|item| self.observed_partial_content(item))
            .collect();
        Ok(vec![LanguageStreamEvent::Terminal(
            self.failed_terminal(error, content),
        )])
    }

    fn failed_terminal(
        &self,
        error: Error,
        content: Vec<PartialLanguageOutputPart>,
    ) -> StreamTerminal {
        StreamTerminal::Failed {
            error,
            partial: self.bounded_partial(content),
        }
    }

    fn bounded_partial(
        &self,
        content: Vec<PartialLanguageOutputPart>,
    ) -> Option<PartialLanguageOutput> {
        let usage = self.observed_usage.clone();
        if content.is_empty() {
            return partial_output(content, usage).ok().flatten();
        }
        let overhead = PartialLanguageOutput::new(Vec::new(), usage.clone())
            .ok()?
            .encoded_json_bytes();
        let budget = PartialLanguageOutputBudget::default();
        let mut remaining = budget.max_total_bytes().saturating_sub(overhead);
        let mut retained = Vec::new();
        for part in content {
            let separator = usize::from(!retained.is_empty());
            if retained.len() == budget.max_items() || remaining <= separator {
                break;
            }
            let limit = budget.max_item_bytes().min(remaining - separator);
            if let Ok(bytes) = json_size(&part, limit) {
                remaining -= bytes + separator;
                retained.push(part);
            }
        }
        partial_output(retained, usage).ok().flatten()
    }

    fn reconcile_terminal_items(
        &mut self,
        response: &mut ResponseWire,
        alignment: &TerminalAlignment,
        status: &ResponseStatus,
    ) -> Result<TerminalReconciliation, Error> {
        let is_partial = matches!(status, ResponseStatus::Failed | ResponseStatus::Cancelled);
        let mut missing_portable_items = Vec::new();
        let mut completion_events = Vec::new();
        let mut reconciled_observations = BTreeMap::new();
        let tracked = std::mem::take(&mut self.items);

        for (output_index, streamed) in tracked {
            let streamed_complete = self.completed_items.contains(&output_index);
            if let Some(index) = alignment.terminal_index(output_index) {
                let terminal = response.output.get(index).ok_or_else(|| {
                    protocol_error("OpenAI terminal alignment exceeded the output array")
                })?;
                let omitted_content = is_partial
                    && match terminal {
                        OutputItem::Message(message) => message.content.is_empty(),
                        OutputItem::Reasoning(reasoning) => {
                            reasoning.summary.is_empty() && reasoning.content.is_empty()
                        }
                        _ => false,
                    };
                if streamed_complete && !omitted_content {
                    compare_terminal_item(
                        &streamed,
                        terminal,
                        self.wire_dialect,
                        &mut self.replay_status,
                    )?;
                } else if is_portable_item(&streamed) {
                    if is_partial && matches!(&streamed, OutputItem::FunctionCall(_)) {
                        compare_item_transition(
                            &streamed,
                            terminal,
                            true,
                            &mut self.replay_status,
                        )?;
                    } else {
                        self.complete_portable_item(
                            &streamed,
                            terminal,
                            is_partial,
                            &mut completion_events,
                        )?;
                        if is_partial {
                            let observed = self.observed_partial_content(&streamed);
                            let mut snapshot = Vec::new();
                            append_partial_content(terminal, &mut snapshot);
                            if observed != snapshot {
                                self.replay_status.record_provider_item_conflict();
                            }
                            reconciled_observations.insert(index, observed);
                        }
                    }
                } else {
                    compare_item_transition(&streamed, terminal, true, &mut self.replay_status)?;
                }
            } else if streamed_complete {
                match streamed {
                    item @ (OutputItem::FunctionCall(_)
                    | OutputItem::Message(_)
                    | OutputItem::Reasoning(_)) => {
                        missing_portable_items
                            .push((output_index, RetainedOutputItem::Native(Box::new(item))));
                    }
                    item if is_timing_kind(item.kind()) || item.video_item().is_some() => {
                        missing_portable_items
                            .push((output_index, RetainedOutputItem::Native(Box::new(item))));
                    }
                    _ => {
                        self.replay_status.record_provider_item_conflict();
                    }
                }
            } else if is_portable_item(&streamed) {
                if is_partial {
                    self.replay_status.record_provider_item_conflict();
                    let observed = self.observed_partial_content(&streamed);
                    if !observed.is_empty() {
                        missing_portable_items
                            .push((output_index, RetainedOutputItem::Observed(observed)));
                    }
                } else {
                    return Err(protocol_error(
                        "OpenAI terminal response omitted an in-progress portable output item",
                    ));
                }
            } else {
                self.replay_status.record_provider_item_conflict();
            }
        }

        let mut insertions = BTreeMap::<usize, Vec<RetainedOutputItem>>::new();
        if !missing_portable_items.is_empty() {
            let mut terminal_only_prefix = Vec::with_capacity(response.output.len() + 1);
            terminal_only_prefix.push(0usize);
            let mut related_positions = BTreeMap::<String, Option<usize>>::new();
            for (position, item) in response.output.iter().enumerate() {
                let terminal_only = alignment.streamed_index(position).is_none();
                terminal_only_prefix.push(
                    terminal_only_prefix[position].saturating_add(usize::from(terminal_only)),
                );
                if terminal_only && let Some(call_id) = item.call_id() {
                    related_positions
                        .entry(call_id.to_string())
                        .and_modify(|candidate| *candidate = None)
                        .or_insert(Some(position));
                }
            }

            let mut gaps = BTreeMap::<(usize, usize), Vec<(u64, RetainedOutputItem)>>::new();
            for (output_index, item) in missing_portable_items {
                let start = alignment
                    .previous_terminal_index(output_index)
                    .map_or(0, |position| position.saturating_add(1));
                let end = alignment
                    .next_terminal_index(output_index)
                    .unwrap_or(response.output.len());
                let gap = if start <= end {
                    (start, end)
                } else {
                    self.replay_status.record_provider_item_conflict();
                    (0, response.output.len())
                };
                gaps.entry(gap).or_default().push((output_index, item));
            }

            let mut inserted_before = 0usize;
            for ((start, end), mut items) in gaps {
                items.sort_unstable_by_key(|(output_index, _)| *output_index);
                let terminal_only_count =
                    terminal_only_prefix[end].saturating_sub(terminal_only_prefix[start]);
                let related_position = match items.as_slice() {
                    [(_, item)] => item
                        .call_id()
                        .and_then(|call_id| related_positions.get(call_id))
                        .copied()
                        .flatten()
                        .filter(|position| (start..end).contains(position)),
                    _ => None,
                };
                let indexed_positions = items
                    .iter()
                    .enumerate()
                    .map(|(offset, (output_index, item))| {
                        let RetainedOutputItem::Native(item) = item else {
                            return None;
                        };
                        if item.video_item().is_none() && !is_timing_kind(item.kind()) {
                            return None;
                        }
                        let position = usize::try_from(*output_index)
                            .ok()?
                            .checked_sub(inserted_before + offset)?;
                        (start..=end).contains(&position).then_some(position)
                    })
                    .collect::<Option<Vec<_>>>();
                if terminal_only_count != 0
                    && let Some(positions) = indexed_positions
                {
                    inserted_before += items.len();
                    for (position, (_, item)) in positions.into_iter().zip(items) {
                        insertions.entry(position).or_default().push(item);
                    }
                    continue;
                }
                let insert_at = related_position.unwrap_or(end);
                if terminal_only_count > usize::from(related_position.is_some()) {
                    self.replay_status.record_provider_item_conflict();
                }
                inserted_before += items.len();
                insertions
                    .entry(insert_at)
                    .or_default()
                    .extend(items.into_iter().map(|(_, item)| item));
            }
        }
        let mut partial_content = Vec::new();
        let mut append_observations = |position, item: &OutputItem, content: &mut Vec<_>| {
            if let Some(parts) = reconciled_observations.remove(&position) {
                content.extend(parts);
            } else {
                append_partial_content(item, content);
            }
        };
        if insertions.is_empty() {
            if is_partial {
                for (index, item) in response.output.iter().enumerate() {
                    append_observations(index, item, &mut partial_content);
                }
            }
        } else {
            let terminal_output = std::mem::take(&mut response.output);
            let inserted = insertions.values().map(Vec::len).sum::<usize>();
            let mut merged = Vec::with_capacity(terminal_output.len().saturating_add(inserted));
            for (position, terminal) in terminal_output
                .into_iter()
                .map(Some)
                .chain([None])
                .enumerate()
            {
                if let Some(items) = insertions.remove(&position) {
                    for item in items {
                        match item {
                            RetainedOutputItem::Native(item) => {
                                if is_partial {
                                    append_partial_content(&item, &mut partial_content);
                                }
                                merged.push(*item);
                            }
                            RetainedOutputItem::Observed(parts) => partial_content.extend(parts),
                        }
                    }
                }
                if let Some(terminal) = terminal {
                    if is_partial {
                        append_observations(position, &terminal, &mut partial_content);
                    }
                    merged.push(terminal);
                }
            }
            debug_assert!(insertions.is_empty());
            response.output = merged;
        }
        self.turn_budget
            .ensure_output_items(response.output.len())?;
        if validate_video_history(&response.output).is_err() {
            self.replay_status.record_provider_item_conflict();
        }
        Ok(TerminalReconciliation {
            events: completion_events,
            partial_content,
        })
    }
}
