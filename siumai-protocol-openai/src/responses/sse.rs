//! Stateful downstream OpenAI Responses SSE encoding.

use std::collections::{BTreeMap, HashMap, HashSet, hash_map::Entry};
use std::fmt;

use bytes::Bytes;
use serde_json::{Value, json};
use siumai_core::{
    Citation, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind, ExecutionOwner,
    LanguageCompletionReason, LanguageStreamEvent, LanguageTermination, ModelId,
    PartialLanguageOutput, PartialLanguageOutputPart, StreamTerminal, ToolCall, Usage,
    UsageUpdateKind, UsageValue,
};

use crate::outbound::{
    MAX_OUTPUT_BYTES, charge_bytes, generated_identity, json_size, protocol_violation,
    serialize_tool_arguments, sse_frame, unsupported, validate_identifier, validate_tool_identity,
};
use crate::usage::merge_observed_count;

use super::outbound::{
    Output, ResponseIdentity, ResponseStatus, annotation, check_item_count, project_output,
    response_id, response_value,
};

const MAX_TURN_EVENT_BYTES: usize = 64 * 1024 * 1024;

/// Stateful encoder for one downstream OpenAI Responses stream.
///
/// Each returned byte buffer contains one complete SSE frame. Text and reasoning deltas are
/// emitted as they arrive. Item completion waits for the terminal resource where necessary to
/// reconcile late annotations or canonical content. Replay-only provider payloads are ignored.
/// Terminal-only items are appended so announced output indices remain valid. Use
/// [`Self::with_model`] to supply the downstream model name when a gateway exposes an alias.
pub struct ResponsesSseEncoder {
    identity: Option<ResponseIdentity>,
    upstream_model: Option<ModelId>,
    upstream_id: Option<String>,
    model: Option<ModelId>,
    items: Vec<StreamItem>,
    text_parts: BTreeMap<String, usize>,
    reasoning_parts: BTreeMap<String, usize>,
    tool_calls: BTreeMap<String, usize>,
    pending_annotations: HashMap<Value, PendingAnnotation>,
    usage: Usage,
    output_bytes: usize,
    sequence: u64,
    emitted_bytes: usize,
    terminal_seen: bool,
}

impl Default for ResponsesSseEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ResponsesSseEncoder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponsesSseEncoder")
            .field("started", &self.identity.is_some())
            .field("output_items", &self.items.len())
            .field("sequence", &self.sequence)
            .field("terminal_seen", &self.terminal_seen)
            .finish_non_exhaustive()
    }
}

impl ResponsesSseEncoder {
    /// Create an encoder for one logical response.
    pub fn new() -> Self {
        Self {
            identity: None,
            upstream_model: None,
            upstream_id: None,
            model: None,
            items: Vec::new(),
            text_parts: BTreeMap::new(),
            reasoning_parts: BTreeMap::new(),
            tool_calls: BTreeMap::new(),
            pending_annotations: HashMap::new(),
            usage: Usage::default(),
            output_bytes: 0,
            sequence: 0,
            emitted_bytes: 0,
            terminal_seen: false,
        }
    }

    /// Select the model name written to every response resource in the stream.
    ///
    /// Configure this before encoding the first event. The resource's model stays fixed after
    /// creation. With no configured or initial model, its value is `unknown`.
    pub fn with_model(mut self, model: ModelId) -> Self {
        self.model = Some(model);
        self
    }

    /// Encode one canonical event into complete `event:` and `data:` SSE frames.
    pub fn encode(&mut self, event: &LanguageStreamEvent) -> Result<Vec<Bytes>, Error> {
        if self.terminal_seen {
            return Err(protocol_violation(
                "OpenAI Responses encoder received an event after terminal",
            ));
        }
        let mut frames = Frames::new(self.sequence, self.emitted_bytes);
        match event {
            LanguageStreamEvent::ProviderOpaque(_) => {}
            LanguageStreamEvent::Started { id, model } => {
                if self.identity.is_some() {
                    return Err(protocol_violation(
                        "OpenAI Responses encoder received duplicate Started events",
                    ));
                }
                let identity = self.start(id.as_deref(), model.as_ref(), &mut frames)?;
                self.upstream_id = id.clone();
                self.upstream_model = model.clone();
                self.identity = Some(identity);
            }
            LanguageStreamEvent::Terminal(terminal) => {
                self.encode_terminal(terminal, &mut frames)?
            }
            _ if self.identity.is_none() => {
                return Err(protocol_violation(
                    "OpenAI Responses output requires a Started event",
                ));
            }
            LanguageStreamEvent::TextStart { id } => {
                self.start_part(id, Lane::Text, &mut frames)?
            }
            LanguageStreamEvent::ReasoningStart { id } => {
                self.start_part(id, Lane::Reasoning, &mut frames)?
            }
            LanguageStreamEvent::TextDelta { id, delta } => {
                self.part_delta(self.part_index(id, Lane::Text)?, delta, &mut frames)?;
            }
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                self.part_delta(self.part_index(id, Lane::Reasoning)?, delta, &mut frames)?;
            }
            LanguageStreamEvent::TextEnd { id } => self.end_part(id, Lane::Text)?,
            LanguageStreamEvent::ReasoningEnd { id } => self.end_part(id, Lane::Reasoning)?,
            LanguageStreamEvent::ToolInputStart { id, name, owner } => {
                self.start_tool(id, name, owner, &mut frames)?;
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => {
                let index = self.tool_calls.get(id).copied().ok_or_else(|| {
                    protocol_violation(
                        "OpenAI Responses tool input arrived before its function call",
                    )
                })?;
                self.part_delta(index, delta, &mut frames)?;
            }
            LanguageStreamEvent::ToolCall(call) => self.complete_tool(call, &mut frames)?,
            LanguageStreamEvent::Refusal { reason } => {
                self.refusal(reason.as_deref().unwrap_or(""), &mut frames)?
            }
            LanguageStreamEvent::Citation(citation) => self.citation(citation)?,
            LanguageStreamEvent::Usage(update) => {
                merge_usage(&mut self.usage, update.usage(), update.kind())
            }
            _ => {
                return Err(unsupported(
                    "canonical stream event has no OpenAI Responses projection",
                ));
            }
        }
        self.sequence = frames.sequence;
        self.emitted_bytes = frames.emitted_bytes;
        Ok(frames.frames)
    }

    /// Whether the encoder has emitted its unique terminal response event.
    pub fn terminal_seen(&self) -> bool {
        self.terminal_seen
    }

    /// Validate the upstream EOF after its explicit terminal event.
    pub fn finish(&mut self) -> Result<Vec<Bytes>, Error> {
        if !self.terminal_seen {
            return Err(Error::unexpected_eof());
        }
        Ok(Vec::new())
    }

    fn start(
        &self,
        id: Option<&str>,
        model: Option<&ModelId>,
        frames: &mut Frames,
    ) -> Result<ResponseIdentity, Error> {
        let (fallback, created_at) = generated_identity("resp_");
        let identity = ResponseIdentity {
            id: id.map(response_id).transpose()?.unwrap_or(fallback),
            model: match self.model.as_ref().or(model) {
                Some(model) => model.clone(),
                None => crate::outbound::model("unknown")?,
            },
            created_at,
        };
        let response = response_value(
            &identity,
            &ResponseStatus::plain("in_progress"),
            Vec::new(),
            &Usage::default(),
        );
        frames.push("response.created", json!({"response": response}))?;
        frames.push("response.in_progress", json!({"response": response}))?;
        Ok(identity)
    }

    fn identity(&self) -> Result<&ResponseIdentity, Error> {
        self.identity
            .as_ref()
            .ok_or_else(|| protocol_violation("OpenAI Responses resources require a Started event"))
    }

    fn start_part(&mut self, id: &str, lane: Lane, frames: &mut Frames) -> Result<(), Error> {
        validate_identifier(id)?;
        if self.part_map(lane).contains_key(id) {
            return Err(protocol_violation(
                "OpenAI Responses encoder received a duplicate content part ID",
            ));
        }
        let item = match lane {
            Lane::Text => Output::text(String::new()),
            Lane::Reasoning => Output::Reasoning(String::new()),
        };
        let index = self.add_item(item, frames)?;
        match lane {
            Lane::Text => {
                self.text_parts.insert(id.to_owned(), index);
            }
            Lane::Reasoning => {
                self.reasoning_parts.insert(id.to_owned(), index);
            }
        }
        Ok(())
    }

    fn part_map(&self, lane: Lane) -> &BTreeMap<String, usize> {
        match lane {
            Lane::Text => &self.text_parts,
            Lane::Reasoning => &self.reasoning_parts,
        }
    }

    fn part_index(&self, id: &str, lane: Lane) -> Result<usize, Error> {
        self.part_map(lane).get(id).copied().ok_or_else(|| {
            protocol_violation("OpenAI Responses content event did not match a started part")
        })
    }

    fn end_part(&mut self, id: &str, lane: Lane) -> Result<(), Error> {
        let index = self.part_index(id, lane)?;
        let item = &mut self.items[index];
        if item.state != ItemState::Open {
            return Err(protocol_violation(
                "OpenAI Responses content part ended more than once",
            ));
        }
        item.state = ItemState::Ended;
        Ok(())
    }

    fn add_item(&mut self, output: Output, frames: &mut Frames) -> Result<usize, Error> {
        let index = self.items.len();
        check_item_count(index + 1)?;
        let id = output.id(&self.identity()?.id, index);
        frames.add_item(&output, &id, index)?;
        self.items.push(StreamItem {
            output,
            state: ItemState::Open,
        });
        Ok(index)
    }

    fn part_delta(&mut self, index: usize, delta: &str, frames: &mut Frames) -> Result<(), Error> {
        let item = &self.items[index];
        if item.state != ItemState::Open {
            return Err(protocol_violation(
                "OpenAI Responses delta arrived after its part closed",
            ));
        }
        if delta.is_empty() {
            return Ok(());
        }
        let total = charge_bytes(self.output_bytes, delta.len(), MAX_OUTPUT_BYTES)?;
        charge_bytes(
            item.output.value().len(),
            delta.len(),
            DEFAULT_TOOL_INPUT_BYTE_LIMIT,
        )?;
        let id = item.output.id(&self.identity()?.id, index);
        frames.delta(&item.output, &id, index, delta)?;
        let output = &mut self.items[index].output;
        match output {
            Output::Text { text, .. } | Output::Reasoning(text) | Output::Refusal(text) => {
                text.push_str(delta)
            }
            Output::Function { arguments, .. } => arguments.push_str(delta),
        }
        self.output_bytes = total;
        Ok(())
    }

    fn start_tool(
        &mut self,
        id: &str,
        name: &str,
        owner: &ExecutionOwner,
        frames: &mut Frames,
    ) -> Result<(), Error> {
        validate_tool_identity(id, name, owner)?;
        if self.tool_calls.contains_key(id) {
            return Err(protocol_violation(
                "OpenAI Responses encoder received a duplicate function call ID",
            ));
        }
        let index = self.add_item(
            Output::Function {
                call_id: id.to_owned(),
                name: name.to_owned(),
                arguments: String::new(),
            },
            frames,
        )?;
        self.tool_calls.insert(id.to_owned(), index);
        Ok(())
    }

    fn complete_tool(&mut self, call: &ToolCall, frames: &mut Frames) -> Result<(), Error> {
        let mut output = Output::Function {
            call_id: call.id().to_owned(),
            name: call.name().to_owned(),
            arguments: serialize_tool_arguments(call)?,
        };
        let existing = self.tool_calls.get(call.id()).copied();
        let index = existing.unwrap_or(self.items.len());
        check_item_count(index + 1)?;
        let id = output.id(&self.identity()?.id, index);
        let previous_len = if let Some(index) = existing {
            let item = &self.items[index];
            if item.state == ItemState::Done {
                return Err(protocol_violation(
                    "OpenAI Responses encoder received a duplicate completed function call",
                ));
            }
            reconcile_function(&item.output, &mut output, false)?;
            item.output.value().len()
        } else {
            frames.add_item(&output, &id, index)?;
            0
        };
        let total = charge_bytes(
            self.output_bytes,
            output.value().len() - previous_len,
            MAX_OUTPUT_BYTES,
        )?;
        output.byte_size()?;
        frames.delta(&output, &id, index, &output.value()[previous_len..])?;
        frames.complete_item(&output, &id, index, "completed")?;
        let item = StreamItem {
            output,
            state: ItemState::Done,
        };
        if existing.is_some() {
            self.items[index] = item;
        } else {
            self.items.push(item);
            self.tool_calls.insert(call.id().to_owned(), index);
        }
        self.output_bytes = total;
        Ok(())
    }

    fn refusal(&mut self, reason: &str, frames: &mut Frames) -> Result<(), Error> {
        if let Some(index) = self.items.len().checked_sub(1)
            && matches!(self.items[index].output, Output::Refusal(_))
        {
            return self.part_delta(index, reason, frames);
        }
        let total = charge_bytes(self.output_bytes, reason.len(), MAX_OUTPUT_BYTES)?;
        charge_bytes(0, reason.len(), DEFAULT_TOOL_INPUT_BYTE_LIMIT)?;
        let index = self.items.len();
        check_item_count(index + 1)?;
        let output = Output::Refusal(reason.to_owned());
        let id = output.id(&self.identity()?.id, index);
        frames.add_item(&output, &id, index)?;
        frames.delta(&output, &id, index, reason)?;
        self.items.push(StreamItem {
            output,
            state: ItemState::Open,
        });
        self.output_bytes = total;
        Ok(())
    }

    fn citation(&mut self, citation: &Citation) -> Result<(), Error> {
        let Some(annotation) = annotation(citation)? else {
            return Ok(());
        };
        let order = self.pending_annotations.len();
        if let Entry::Vacant(entry) = self.pending_annotations.entry(annotation) {
            let size = json_size(entry.key(), MAX_OUTPUT_BYTES)?;
            self.output_bytes = charge_bytes(self.output_bytes, size, MAX_OUTPUT_BYTES)?;
            let text_index = if self.text_parts.len() == 1 {
                self.text_parts.values().next().copied()
            } else {
                None
            };
            entry.insert(PendingAnnotation { order, text_index });
        }
        Ok(())
    }

    fn encode_terminal(
        &mut self,
        terminal: &StreamTerminal,
        frames: &mut Frames,
    ) -> Result<(), Error> {
        let mut usage = self.usage.clone();
        let (id, model, termination, status, mut output) = match terminal {
            StreamTerminal::Completed { response } => {
                merge_usage(&mut usage, response.usage(), UsageUpdateKind::Snapshot);
                (
                    response.id(),
                    response.model(),
                    Some(response.termination()),
                    ResponseStatus::plain("completed"),
                    project_output(response.content())?,
                )
            }
            StreamTerminal::Failed { error, partial } => {
                let status = ResponseStatus {
                    error: Some(json!({
                        "code": failure_code(error.kind()), "message": "Upstream generation failed",
                    })),
                    ..ResponseStatus::plain("failed")
                };
                (
                    None,
                    None,
                    None,
                    status,
                    partial_output(partial.as_ref().or(error.partial()), &mut usage)?,
                )
            }
            StreamTerminal::Cancelled { partial, .. } => (
                None,
                None,
                None,
                ResponseStatus::plain("cancelled"),
                partial_output(partial.as_ref(), &mut usage)?,
            ),
            _ => {
                return Err(unsupported(
                    "canonical terminal outcome has no OpenAI Responses projection",
                ));
            }
        };
        if let Some(id) = id {
            validate_identifier(id)?;
        }
        if self
            .upstream_id
            .as_deref()
            .zip(id)
            .is_some_and(|(started, ended)| started != ended)
            || self
                .upstream_model
                .as_ref()
                .zip(model)
                .is_some_and(|(started, ended)| started != ended)
        {
            return Err(protocol_violation(
                "OpenAI Responses response identity changed at terminal",
            ));
        }
        let fresh;
        let identity = match &self.identity {
            Some(identity) => identity,
            None => {
                fresh = self.start(id, model, frames)?;
                &fresh
            }
        };
        combine_refusals(&mut output);
        let mut settled = reconcile(&self.items, output, termination)?;
        reconcile_annotations(&mut settled, &self.pending_annotations)?;
        if matches!(
            termination,
            Some(LanguageTermination::Completed(
                LanguageCompletionReason::Refusal
            ))
        ) && !settled
            .iter()
            .any(|item| matches!(item.output, Output::Refusal(_)))
        {
            settled.push(FinalItem {
                streamed: false,
                output: Output::Refusal(String::new()),
                status: "completed",
            });
        }
        check_item_count(settled.len())?;
        let status = match termination {
            Some(termination) => ResponseStatus::success(
                termination,
                settled
                    .iter()
                    .any(|item| matches!(item.output, Output::Function { .. })),
            )?,
            None => status,
        };
        let native = self.emit_settled(identity, settled, frames)?;
        let response = response_value(identity, &status, native, &usage);
        let kind = match status.status {
            "incomplete" => "response.incomplete",
            "failed" => "response.failed",
            "cancelled" => "response.cancelled",
            _ => "response.completed",
        };
        frames.push(kind, json!({"response": response}))?;
        self.terminal_seen = true;
        self.items.clear();
        self.pending_annotations.clear();
        Ok(())
    }

    fn emit_settled(
        &self,
        identity: &ResponseIdentity,
        settled: Vec<FinalItem>,
        frames: &mut Frames,
    ) -> Result<Vec<Value>, Error> {
        let mut native = Vec::with_capacity(settled.len());
        let mut bytes = 0;
        for (index, item) in settled.into_iter().enumerate() {
            bytes = charge_bytes(bytes, item.output.byte_size()?, MAX_OUTPUT_BYTES)?;
            let id = item.output.id(&identity.id, index);
            if item.streamed {
                let prior = &self.items[index];
                if prior.state != ItemState::Done {
                    frames.delta(
                        &item.output,
                        &id,
                        index,
                        &item.output.value()[prior.output.value().len()..],
                    )?;
                    frames.complete_item(&item.output, &id, index, item.status)?;
                }
            } else {
                frames.add_item(&item.output, &id, index)?;
                frames.delta(&item.output, &id, index, item.output.value())?;
                frames.complete_item(&item.output, &id, index, item.status)?;
            }
            native.push(item.output.item(&id, item.status, false));
        }
        Ok(native)
    }
}

#[derive(Clone, Copy)]
enum Lane {
    Text,
    Reasoning,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ItemState {
    Open,
    Ended,
    Done,
}

struct StreamItem {
    output: Output,
    state: ItemState,
}

struct FinalItem {
    streamed: bool,
    output: Output,
    status: &'static str,
}

struct PendingAnnotation {
    order: usize,
    text_index: Option<usize>,
}

fn reconcile(
    items: &[StreamItem],
    authoritative: Vec<Output>,
    termination: Option<&LanguageTermination>,
) -> Result<Vec<FinalItem>, Error> {
    let mut authoritative = authoritative.into_iter().map(Some).collect::<Vec<_>>();
    let mut resolved = Vec::with_capacity(items.len());
    let direct_matches = items
        .iter()
        .map(|stream| {
            take_matching(&mut authoritative, |item| match (&stream.output, item) {
                (
                    Output::Function { call_id: first, .. },
                    Output::Function { call_id: last, .. },
                ) => first == last,
                (first, last) => same_lane(first, last) && first.value() == last.value(),
            })
        })
        .collect::<Vec<_>>();
    let mut unmatched = Vec::new();
    let mut extensions = Vec::new();
    for (stream, direct_match) in items.iter().zip(direct_matches) {
        let matched = direct_match.or_else(|| {
            take_matching(&mut authoritative, |item| {
                aligns(&stream.output, item, termination.is_none())
            })
        });
        let mut status = if stream.state == ItemState::Open
            && (termination.is_none()
                || matches!(termination, Some(LanguageTermination::Incomplete(_))))
        {
            "incomplete"
        } else {
            "completed"
        };
        let output = if let Some(mut output) = matched {
            if !matches!(stream.output, Output::Function { .. })
                && output.value().len() > stream.output.value().len()
            {
                extensions.push(&stream.output);
            }
            match (&stream.output, &mut output) {
                (Output::Function { .. }, item) => {
                    reconcile_function(&stream.output, item, stream.state == ItemState::Done)?;
                    status = "completed";
                }
                (
                    Output::Text { text: observed, .. }
                    | Output::Reasoning(observed)
                    | Output::Refusal(observed),
                    Output::Text { text, .. } | Output::Reasoning(text) | Output::Refusal(text),
                ) if observed.starts_with(text.as_str()) => {
                    text.clone_from(observed);
                }
                _ => {}
            }
            output
        } else {
            if matches!(stream.output, Output::Function { .. })
                && stream.state != ItemState::Done
                && status != "incomplete"
            {
                return Err(protocol_violation(
                    "OpenAI Responses terminal omitted an unconfirmed function call",
                ));
            }
            unmatched.push(&stream.output);
            stream.output.clone()
        };
        resolved.push(FinalItem {
            streamed: true,
            output,
            status,
        });
    }
    if unmatched.iter().any(|prior| {
        !prior.value().is_empty() && extensions.iter().any(|item| same_lane(prior, item))
    }) {
        return Err(protocol_violation(
            "OpenAI Responses terminal content could not be matched to its streamed parts",
        ));
    }
    for output in authoritative.into_iter().flatten() {
        if unmatched.iter().any(|prior| same_lane(prior, &output)) {
            return Err(protocol_violation(
                "OpenAI Responses terminal content disagreed with streamed deltas",
            ));
        }
        resolved.push(FinalItem {
            streamed: false,
            output,
            status: if termination.is_none() {
                "incomplete"
            } else {
                "completed"
            },
        });
    }
    Ok(resolved)
}

fn reconcile_annotations(
    items: &mut [FinalItem],
    pending: &HashMap<Value, PendingAnnotation>,
) -> Result<(), Error> {
    if pending.is_empty() {
        return Ok(());
    }
    let mut texts = items
        .iter()
        .enumerate()
        .filter_map(|(index, item)| match &item.output {
            Output::Text { annotations, .. } => Some((index, annotations)),
            _ => None,
        });
    let only_text_index = texts
        .next()
        .filter(|_| texts.next().is_none())
        .map(|(index, _)| index);
    // Terminal content already binds citations to their reconciled output indices.
    let authoritative: HashSet<_> = items
        .iter()
        .filter_map(|item| match &item.output {
            Output::Text { annotations, .. } => Some(annotations),
            _ => None,
        })
        .flatten()
        .collect();
    let mut unmatched: Vec<_> = pending
        .iter()
        .filter(|(annotation, _)| !authoritative.contains(annotation))
        .collect();
    unmatched.sort_unstable_by_key(|(_, pending)| pending.order);
    for (annotation, pending) in unmatched {
        let index = pending.text_index.or(only_text_index).ok_or_else(|| {
            unsupported("OpenAI Responses citation could not be assigned to one output text item")
        })?;
        if let Output::Text { annotations, .. } = &mut items[index].output {
            annotations.push(annotation.clone());
        }
    }
    Ok(())
}

fn take_matching(
    output: &mut [Option<Output>],
    matches: impl Fn(&Output) -> bool,
) -> Option<Output> {
    output
        .iter_mut()
        .find(|item| item.as_ref().is_some_and(&matches))
        .and_then(Option::take)
}

fn same_lane(left: &Output, right: &Output) -> bool {
    std::mem::discriminant(left) == std::mem::discriminant(right)
}

fn aligns(streamed: &Output, terminal: &Output, is_partial: bool) -> bool {
    match (streamed, terminal) {
        (Output::Function { call_id: first, .. }, Output::Function { call_id: last, .. }) => {
            first == last
        }
        _ => {
            same_lane(streamed, terminal)
                && (terminal.value().starts_with(streamed.value())
                    || (is_partial && streamed.value().starts_with(terminal.value())))
        }
    }
}

fn reconcile_function(streamed: &Output, terminal: &mut Output, done: bool) -> Result<(), Error> {
    if let (
        Output::Function {
            name: first_name,
            arguments: first,
            ..
        },
        Output::Function {
            name: last_name,
            arguments: last,
            ..
        },
    ) = (streamed, terminal)
        && first_name == last_name
    {
        if last == first || (!done && last.starts_with(first.as_str())) {
            return Ok(());
        }
        if let (Ok(first_value), Ok(last_value)) = (
            serde_json::from_str::<Value>(first),
            serde_json::from_str::<Value>(last),
        ) && first_value == last_value
        {
            last.clone_from(first);
            return Ok(());
        }
    }
    Err(protocol_violation(
        "OpenAI Responses function call changed its name or arguments",
    ))
}

fn combine_refusals(output: &mut Vec<Output>) {
    output.dedup_by(|next, previous| {
        if let (Output::Refusal(next), Output::Refusal(previous)) = (next, previous) {
            previous.push_str(next);
            true
        } else {
            false
        }
    });
}

fn partial_output(
    partial: Option<&PartialLanguageOutput>,
    usage: &mut Usage,
) -> Result<Vec<Output>, Error> {
    let Some(partial) = partial else {
        return Ok(Vec::new());
    };
    merge_usage(usage, partial.usage(), UsageUpdateKind::Snapshot);
    let mut bytes = 0;
    let mut output = Vec::new();
    for item in partial.content() {
        let (size, part) = match item {
            PartialLanguageOutputPart::Text { text } => (text.len(), Output::text(text.clone())),
            PartialLanguageOutputPart::Reasoning { text } => {
                (text.len(), Output::Reasoning(text.clone()))
            }
            PartialLanguageOutputPart::Refusal { reason } => {
                let reason = reason.as_deref().unwrap_or("");
                (reason.len(), Output::Refusal(reason.to_owned()))
            }
            _ => continue,
        };
        bytes = charge_bytes(bytes, size, MAX_OUTPUT_BYTES)?;
        check_item_count(output.len() + 1)?;
        output.push(part);
    }
    Ok(output)
}

fn failure_code(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::RateLimited => "rate_limit_exceeded",
        ErrorKind::QuotaExceeded => "insufficient_quota",
        ErrorKind::ContextWindowExceeded => "context_length_exceeded",
        ErrorKind::Timeout => "timeout",
        ErrorKind::InvalidInput => "invalid_input",
        ErrorKind::Unavailable => "server_error",
        _ => "upstream_error",
    }
}

fn merge_usage(current: &mut Usage, incoming: &Usage, kind: UsageUpdateKind) {
    let merge = |current: &mut UsageValue, incoming: UsageValue| {
        *current = merge_observed_count(current.value(), incoming.value(), kind).into();
    };
    merge(&mut current.input_tokens, incoming.input_tokens);
    merge(&mut current.output_tokens, incoming.output_tokens);
    merge(&mut current.total_tokens, incoming.total_tokens);
    merge(&mut current.cache_read_tokens, incoming.cache_read_tokens);
    merge(&mut current.reasoning_tokens, incoming.reasoning_tokens);
}

struct Frames {
    sequence: u64,
    emitted_bytes: usize,
    frames: Vec<Bytes>,
}

impl Frames {
    fn new(sequence: u64, emitted_bytes: usize) -> Self {
        Self {
            sequence,
            emitted_bytes,
            frames: Vec::new(),
        }
    }

    fn push(&mut self, event: &'static str, mut data: Value) -> Result<(), Error> {
        data["type"] = event.into();
        data["sequence_number"] = self.sequence.into();
        let frame = sse_frame(Some(event), &data)?;
        self.emitted_bytes = charge_bytes(self.emitted_bytes, frame.len(), MAX_TURN_EVENT_BYTES)?;
        self.sequence += 1;
        self.frames.push(frame);
        Ok(())
    }

    fn add_item(&mut self, output: &Output, id: &str, index: usize) -> Result<(), Error> {
        self.push(
            "response.output_item.added",
            json!({"output_index": index, "item": output.item(id, "in_progress", true)}),
        )?;
        let (event, part) = match output {
            Output::Text { .. } => (
                "response.content_part.added",
                json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []}),
            ),
            Output::Reasoning(_) => (
                "response.reasoning_summary_part.added",
                json!({"type": "summary_text", "text": ""}),
            ),
            Output::Refusal(_) => (
                "response.content_part.added",
                json!({"type": "refusal", "refusal": ""}),
            ),
            Output::Function { .. } => return Ok(()),
        };
        let mut data = lane_fields(output, id, index);
        data["part"] = part;
        self.push(event, data)
    }

    fn delta(&mut self, output: &Output, id: &str, index: usize, delta: &str) -> Result<(), Error> {
        if delta.is_empty() {
            return Ok(());
        }
        let mut data = lane_fields(output, id, index);
        data["delta"] = delta.into();
        let event = match output {
            Output::Text { .. } => {
                data["logprobs"] = json!([]);
                "response.output_text.delta"
            }
            Output::Reasoning(_) => "response.reasoning_summary_text.delta",
            Output::Refusal(_) => "response.refusal.delta",
            Output::Function { .. } => "response.function_call_arguments.delta",
        };
        self.push(event, data)
    }

    fn complete_item(
        &mut self,
        output: &Output,
        id: &str,
        index: usize,
        status: &'static str,
    ) -> Result<(), Error> {
        let mut data = lane_fields(output, id, index);
        match output {
            Output::Text { text, annotations } => {
                for (annotation_index, annotation) in annotations.iter().enumerate() {
                    let mut payload = data.clone();
                    payload["annotation_index"] = annotation_index.into();
                    payload["annotation"] = annotation.clone();
                    self.push("response.output_text.annotation.added", payload)?;
                }
                data["text"] = text.as_str().into();
                data["logprobs"] = json!([]);
                self.push("response.output_text.done", data)?;
            }
            Output::Reasoning(text) => {
                data["text"] = text.as_str().into();
                self.push("response.reasoning_summary_text.done", data)?;
            }
            Output::Refusal(reason) => {
                data["refusal"] = reason.as_str().into();
                self.push("response.refusal.done", data)?;
            }
            Output::Function { arguments, .. } if status == "completed" => {
                data["arguments"] = arguments.as_str().into();
                self.push("response.function_call_arguments.done", data)?;
            }
            Output::Function { .. } => {}
        }
        if let Some(part) = output.part() {
            let mut payload = lane_fields(output, id, index);
            payload["part"] = part;
            let event = if matches!(output, Output::Reasoning(_)) {
                if status == "incomplete" {
                    payload["status"] = status.into();
                }
                "response.reasoning_summary_part.done"
            } else {
                "response.content_part.done"
            };
            self.push(event, payload)?;
        }
        self.push(
            "response.output_item.done",
            json!({"output_index": index, "item": output.item(id, status, false)}),
        )
    }
}

fn lane_fields(output: &Output, id: &str, index: usize) -> Value {
    let mut fields = json!({"item_id": id, "output_index": index});
    match output {
        Output::Text { .. } | Output::Refusal(_) => fields["content_index"] = 0.into(),
        Output::Reasoning(_) => fields["summary_index"] = 0.into(),
        Output::Function { .. } => {}
    }
    fields
}
