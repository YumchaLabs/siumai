use std::collections::BTreeSet;

use serde_json::Value;
use siumai_core::{Error, LanguageStreamEvent, PartialLanguageOutputPart};

use super::super::response::{project_citation, protocol_error};
use super::super::wire::{
    MessageItemWire, OutputContentPart, OutputItem, ReasoningItemWire, StreamEventWire,
};
use super::ResponsesStreamDecoder;
use super::event::{
    ResponsesStreamEvent, optional_u64, required_delta, required_str, required_u64,
};
use super::items::StreamItemKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ContentLaneKind {
    Text,
    Refusal,
    ReasoningSummary,
    ReasoningContent,
}

impl ContentLaneKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Refusal => "refusal",
            Self::ReasoningSummary => "summary",
            Self::ReasoningContent => "content",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ContentLaneId {
    item_id: String,
    kind: ContentLaneKind,
    index: u64,
}

impl ContentLaneId {
    fn new(item_id: &str, kind: ContentLaneKind, index: u64) -> Self {
        Self {
            item_id: item_id.to_string(),
            kind,
            index,
        }
    }

    fn event_id(&self) -> String {
        format!("{}:{}:{}", self.item_id, self.kind.label(), self.index)
    }

    fn bounds(item_id: &str) -> (Self, Self) {
        (
            Self::new(item_id, ContentLaneKind::Text, 0),
            Self::new(item_id, ContentLaneKind::ReasoningContent, u64::MAX),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CitationId {
    item_id: String,
    content_index: u64,
    annotation_index: u64,
}

impl CitationId {
    fn bounds(item_id: &str) -> (Self, Self) {
        (
            Self {
                item_id: item_id.to_string(),
                content_index: 0,
                annotation_index: 0,
            },
            Self {
                item_id: item_id.to_string(),
                content_index: u64::MAX,
                annotation_index: u64::MAX,
            },
        )
    }
}

fn completion_text(event: &StreamEventWire) -> Result<Option<&str>, Error> {
    event
        .field("text")
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| protocol_error("OpenAI completion text must be a string"))
        })
        .transpose()
}

impl ResponsesStreamDecoder {
    pub(super) fn text_delta(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event, "item_id")?;
        self.ensure_known_item_kind(item_id, StreamItemKind::Message)?;
        let content_index = optional_u64(event, "content_index").unwrap_or(0);
        let lane = ContentLaneId::new(item_id, ContentLaneKind::Text, content_index);
        if self.text_ended.contains(&lane) {
            return Err(protocol_error(
                "OpenAI text delta arrived after the content lane completed",
            ));
        }
        let delta = required_delta(event)?;
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        self.text_values
            .entry(lane.clone())
            .or_default()
            .push_str(delta);
        let mut events = Vec::new();
        let event_id = lane.event_id();
        if self.text_started.insert(lane) {
            events.push(LanguageStreamEvent::TextStart {
                id: event_id.clone(),
            });
        }
        events.push(LanguageStreamEvent::TextDelta {
            id: event_id,
            delta: delta.to_owned(),
        });
        Ok(events)
    }

    pub(super) fn text_done(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event, "item_id")?;
        self.ensure_known_item_kind(item_id, StreamItemKind::Message)?;
        let content_index = optional_u64(event, "content_index").unwrap_or(0);
        let lane = ContentLaneId::new(item_id, ContentLaneKind::Text, content_index);
        if self.text_ended.contains(&lane) {
            return Err(protocol_error(
                "OpenAI text completion repeated a completed content lane",
            ));
        }
        let mut events = Vec::new();
        let completed = completion_text(event)?;
        if let (Some(streamed), Some(completed)) = (self.text_values.get(&lane), completed)
            && streamed != completed
        {
            return Err(protocol_error(
                "OpenAI text completion disagreed with its streamed deltas",
            ));
        }
        let event_id = lane.event_id();
        if !self.text_started.contains(&lane) {
            let Some(text) = completed.filter(|text| !text.is_empty()) else {
                self.text_ended.insert(lane);
                return Ok(events);
            };
            self.text_started.insert(lane.clone());
            self.text_values.insert(lane.clone(), text.to_string());
            events.push(LanguageStreamEvent::TextStart {
                id: event_id.clone(),
            });
            events.push(LanguageStreamEvent::TextDelta {
                id: event_id.clone(),
                delta: text.to_string(),
            });
        }
        self.text_ended.insert(lane);
        events.push(LanguageStreamEvent::TextEnd { id: event_id });
        Ok(events)
    }

    pub(super) fn reasoning_delta(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event, "item_id")?;
        self.ensure_known_item_kind(item_id, StreamItemKind::Reasoning)?;
        let index = optional_u64(event, "summary_index")
            .or_else(|| optional_u64(event, "content_index"))
            .unwrap_or(0);
        let kind = if event.kind.contains("summary") {
            ContentLaneKind::ReasoningSummary
        } else {
            ContentLaneKind::ReasoningContent
        };
        let lane = ContentLaneId::new(item_id, kind, index);
        if self.reasoning_ended.contains(&lane) {
            return Err(protocol_error(
                "OpenAI reasoning delta arrived after the content lane completed",
            ));
        }
        let delta = required_delta(event)?;
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        self.reasoning_values
            .entry(lane.clone())
            .or_default()
            .push_str(delta);
        let mut events = Vec::new();
        self.start_reasoning(&lane, &mut events);
        events.push(LanguageStreamEvent::ReasoningDelta {
            id: lane.event_id(),
            delta: delta.to_owned(),
        });
        Ok(events)
    }

    pub(super) fn reasoning_done(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event, "item_id")?;
        self.ensure_known_item_kind(item_id, StreamItemKind::Reasoning)?;
        let index = optional_u64(event, "summary_index")
            .or_else(|| optional_u64(event, "content_index"))
            .unwrap_or(0);
        let kind = if event.kind.contains("summary") {
            ContentLaneKind::ReasoningSummary
        } else {
            ContentLaneKind::ReasoningContent
        };
        let lane = ContentLaneId::new(item_id, kind, index);
        if self.reasoning_ended.contains(&lane) {
            return Err(protocol_error(
                "OpenAI reasoning completion repeated a completed content lane",
            ));
        }
        let mut events = Vec::new();
        let completed = completion_text(event)?;
        if let (Some(streamed), Some(completed)) = (self.reasoning_values.get(&lane), completed)
            && streamed != completed
        {
            return Err(protocol_error(
                "OpenAI reasoning completion disagreed with its streamed deltas",
            ));
        }
        if !self.reasoning_started.contains(&lane)
            && let Some(text) = completed.filter(|text| !text.is_empty())
        {
            self.reasoning_values.insert(lane.clone(), text.to_string());
            self.start_reasoning(&lane, &mut events);
            events.push(LanguageStreamEvent::ReasoningDelta {
                id: lane.event_id(),
                delta: text.to_string(),
            });
        }
        self.end_reasoning(&lane, &mut events);
        Ok(events)
    }

    fn start_reasoning(&mut self, lane: &ContentLaneId, events: &mut Vec<LanguageStreamEvent>) {
        if self.reasoning_started.insert(lane.clone()) {
            events.push(LanguageStreamEvent::ReasoningStart {
                id: lane.event_id(),
            });
        }
    }

    fn end_reasoning(&mut self, lane: &ContentLaneId, events: &mut Vec<LanguageStreamEvent>) {
        if self.reasoning_ended.insert(lane.clone()) && self.reasoning_started.contains(lane) {
            events.push(LanguageStreamEvent::ReasoningEnd {
                id: lane.event_id(),
            });
        }
    }

    pub(super) fn finish_reasoning_item(
        &mut self,
        item_id: &str,
        reasoning: &ReasoningItemWire,
        is_partial: bool,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        if !is_partial {
            self.validate_reasoning_lanes(item_id, reasoning)?;
        }
        for (kind, parts) in [
            (ContentLaneKind::ReasoningSummary, &reasoning.summary),
            (ContentLaneKind::ReasoningContent, &reasoning.content),
        ] {
            for (index, part) in parts.iter().enumerate() {
                let lane = ContentLaneId::new(item_id, kind, index as u64);
                self.finish_reasoning_part(lane, &part.text, is_partial, events)?;
            }
        }
        Ok(())
    }

    fn finish_reasoning_part(
        &mut self,
        lane: ContentLaneId,
        text: &str,
        is_partial: bool,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        let streamed = self.reasoning_values.get(&lane).map(String::as_str);
        if is_partial && streamed.is_some_and(|value| value != text && value.starts_with(text)) {
            self.replay_status.record_provider_item_conflict();
            self.end_reasoning(&lane, events);
            return Ok(());
        }
        if self.reasoning_ended.contains(&lane) && streamed.unwrap_or_default() != text {
            return Err(protocol_error(
                "OpenAI reasoning output item disagreed with a completed content lane",
            ));
        }
        if let Some(streamed) = streamed
            && !text.starts_with(streamed)
        {
            return Err(protocol_error(
                "OpenAI reasoning output item disagreed with its streamed deltas",
            ));
        }
        if text.is_empty() {
            self.end_reasoning(&lane, events);
            return Ok(());
        }
        if !self.reasoning_started.contains(&lane) {
            self.start_reasoning(&lane, events);
            events.push(LanguageStreamEvent::ReasoningDelta {
                id: lane.event_id(),
                delta: text.to_string(),
            });
        } else if let Some(streamed) = streamed
            && streamed.len() < text.len()
        {
            events.push(LanguageStreamEvent::ReasoningDelta {
                id: lane.event_id(),
                delta: text[streamed.len()..].to_string(),
            });
        }
        self.reasoning_values.insert(lane.clone(), text.to_string());
        self.end_reasoning(&lane, events);
        Ok(())
    }

    pub(super) fn refusal_delta(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event, "item_id")?;
        self.ensure_known_item_kind(item_id, StreamItemKind::Message)?;
        let content_index = optional_u64(event, "content_index").unwrap_or(0);
        let lane = ContentLaneId::new(item_id, ContentLaneKind::Refusal, content_index);
        if self.refusal_ended.contains(&lane) {
            return Err(protocol_error(
                "OpenAI refusal delta arrived after the content lane completed",
            ));
        }
        let delta = required_delta(event)?;
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        self.refusals.entry(lane).or_default().push_str(delta);
        Ok(Vec::new())
    }

    pub(super) fn refusal_done(
        &mut self,
        event: &StreamEventWire,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event, "item_id")?;
        self.ensure_known_item_kind(item_id, StreamItemKind::Message)?;
        let content_index = optional_u64(event, "content_index").unwrap_or(0);
        let lane = ContentLaneId::new(item_id, ContentLaneKind::Refusal, content_index);
        if !self.refusal_ended.insert(lane.clone()) {
            return Err(protocol_error(
                "OpenAI refusal completion repeated a completed content lane",
            ));
        }
        let completed = event.field("refusal").and_then(Value::as_str);
        if let (Some(streamed), Some(completed)) = (self.refusals.get(&lane), completed)
            && streamed != completed
        {
            return Err(protocol_error(
                "OpenAI refusal completion disagreed with its streamed deltas",
            ));
        }
        let reason = completed
            .map(str::to_string)
            .or_else(|| self.refusals.get(&lane).cloned());
        if let Some(completed) = completed {
            self.refusals.insert(lane.clone(), completed.to_owned());
        }
        self.emitted_refusals.insert(lane);
        Ok(vec![LanguageStreamEvent::Refusal { reason }])
    }

    pub(super) fn annotation_added(
        &mut self,
        event: &ResponsesStreamEvent,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let item_id = required_str(event.wire(), "item_id")?;
        self.ensure_known_item_kind(item_id, StreamItemKind::Message)?;
        let content_index = optional_u64(event.wire(), "content_index").unwrap_or(0);
        let annotation_index = required_u64(event.wire(), "annotation_index")?;
        let annotation_position = usize::try_from(annotation_index).map_err(|_| {
            protocol_error("OpenAI Responses annotation index exceeded the platform limit")
        })?;
        let annotation = event
            .annotation()
            .ok_or_else(|| protocol_error("OpenAI citation event omitted its annotation"))?;
        let id = CitationId {
            item_id: item_id.to_string(),
            content_index,
            annotation_index,
        };
        if self.citations.contains_key(&id) {
            return Err(protocol_error(
                "OpenAI citation event repeated an annotation identity",
            ));
        }
        self.citations.insert(id, annotation.clone());
        Ok(vec![LanguageStreamEvent::Citation(project_citation(
            item_id,
            annotation_position,
            annotation,
        ))])
    }

    fn validate_message_lanes(
        &self,
        message: &MessageItemWire,
        is_partial: bool,
    ) -> Result<(), Error> {
        let mut expected = BTreeSet::new();
        for (content_index, part) in message.content.iter().enumerate() {
            let content_index = u64::try_from(content_index).map_err(|_| {
                protocol_error("OpenAI message content index exceeded the platform limit")
            })?;
            match part {
                OutputContentPart::Text(_) => {
                    expected.insert(ContentLaneId::new(
                        &message.id,
                        ContentLaneKind::Text,
                        content_index,
                    ));
                }
                OutputContentPart::Refusal(_) => {
                    expected.insert(ContentLaneId::new(
                        &message.id,
                        ContentLaneKind::Refusal,
                        content_index,
                    ));
                }
                OutputContentPart::Unknown(_) => {}
            }
        }

        let (lower, upper) = ContentLaneId::bounds(&message.id);
        let has_terminal_part =
            |lane: &&ContentLaneId| !is_partial || lane.index < message.content.len() as u64;
        ensure_observed_lanes_are_covered(
            self.text_started
                .range(lower.clone()..=upper.clone())
                .filter(has_terminal_part),
            &expected,
        )?;
        ensure_observed_lanes_are_covered(
            self.text_values
                .range(lower.clone()..=upper.clone())
                .map(|(lane, _)| lane)
                .filter(has_terminal_part),
            &expected,
        )?;
        ensure_observed_lanes_are_covered(
            self.refusals
                .range(lower.clone()..=upper.clone())
                .map(|(lane, _)| lane)
                .filter(has_terminal_part),
            &expected,
        )?;
        ensure_observed_lanes_are_covered(
            self.refusal_ended
                .range(lower..=upper)
                .filter(has_terminal_part),
            &expected,
        )?;

        let (lower, upper) = CitationId::bounds(&message.id);
        for (identity, streamed) in self.citations.range(lower..=upper) {
            let content_index = usize::try_from(identity.content_index).map_err(|_| {
                protocol_error("OpenAI citation content index exceeded the platform limit")
            })?;
            let annotation_index = usize::try_from(identity.annotation_index).map_err(|_| {
                protocol_error("OpenAI citation annotation index exceeded the platform limit")
            })?;
            if is_partial && content_index >= message.content.len() {
                continue;
            }
            let Some(OutputContentPart::Text(text)) = message.content.get(content_index) else {
                return Err(protocol_error(
                    "OpenAI message item omitted a content lane with streamed citations",
                ));
            };
            if is_partial && annotation_index >= text.annotations.len() {
                continue;
            }
            if text.annotations.get(annotation_index) != Some(streamed) {
                return Err(protocol_error(
                    "OpenAI message item omitted or changed a streamed citation",
                ));
            }
        }
        Ok(())
    }

    fn validate_reasoning_lanes(
        &self,
        item_id: &str,
        reasoning: &ReasoningItemWire,
    ) -> Result<(), Error> {
        let mut expected = BTreeSet::new();
        for (index, _) in reasoning.summary.iter().enumerate() {
            expected.insert(ContentLaneId::new(
                item_id,
                ContentLaneKind::ReasoningSummary,
                u64::try_from(index).map_err(|_| {
                    protocol_error("OpenAI reasoning index exceeded the platform limit")
                })?,
            ));
        }
        for (index, _) in reasoning.content.iter().enumerate() {
            expected.insert(ContentLaneId::new(
                item_id,
                ContentLaneKind::ReasoningContent,
                u64::try_from(index).map_err(|_| {
                    protocol_error("OpenAI reasoning index exceeded the platform limit")
                })?,
            ));
        }
        let (lower, upper) = ContentLaneId::bounds(item_id);
        ensure_observed_lanes_are_covered(
            self.reasoning_started.range(lower.clone()..=upper.clone()),
            &expected,
        )?;
        ensure_observed_lanes_are_covered(
            self.reasoning_values
                .range(lower..=upper)
                .map(|(lane, _)| lane),
            &expected,
        )
    }

    pub(super) fn finish_message(
        &mut self,
        message: &MessageItemWire,
        is_partial: bool,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        self.validate_message_lanes(message, is_partial)?;
        for (content_index, part) in message.content.iter().enumerate() {
            let content_index = u64::try_from(content_index).map_err(|_| {
                protocol_error("OpenAI message content index exceeded the platform limit")
            })?;
            match part {
                OutputContentPart::Text(text) => {
                    let lane =
                        ContentLaneId::new(&message.id, ContentLaneKind::Text, content_index);
                    let streamed = self.text_values.get(&lane).map(String::as_str);
                    if is_partial
                        && streamed.is_some_and(|value| {
                            value != text.text && value.starts_with(&text.text)
                        })
                    {
                        self.replay_status.record_provider_item_conflict();
                        if self.text_ended.insert(lane.clone()) {
                            events.push(LanguageStreamEvent::TextEnd {
                                id: lane.event_id(),
                            });
                        }
                        continue;
                    }
                    if self.text_ended.contains(&lane) && streamed.unwrap_or_default() != text.text
                    {
                        return Err(protocol_error(
                            "OpenAI message item disagreed with a completed text lane",
                        ));
                    }
                    let suffix = match streamed {
                        Some(streamed) => {
                            Some(text.text.strip_prefix(streamed).ok_or_else(|| {
                                protocol_error(
                                    "OpenAI message item disagreed with its streamed text deltas",
                                )
                            })?)
                        }
                        None => None,
                    };
                    let event_id = lane.event_id();
                    if !text.text.is_empty() && self.text_started.insert(lane.clone()) {
                        events.push(LanguageStreamEvent::TextStart {
                            id: event_id.clone(),
                        });
                        events.push(LanguageStreamEvent::TextDelta {
                            id: event_id.clone(),
                            delta: text.text.clone(),
                        });
                    } else if let Some(suffix) = suffix
                        && !suffix.is_empty()
                    {
                        events.push(LanguageStreamEvent::TextDelta {
                            id: event_id.clone(),
                            delta: suffix.to_string(),
                        });
                    }
                    if !text.text.is_empty() {
                        self.text_values.insert(lane.clone(), text.text.clone());
                    }
                    if self.text_ended.insert(lane) && !text.text.is_empty() {
                        events.push(LanguageStreamEvent::TextEnd { id: event_id });
                    }
                    for (annotation_index, annotation) in text.annotations.iter().enumerate() {
                        let annotation_index = u64::try_from(annotation_index).map_err(|_| {
                            protocol_error(
                                "OpenAI message annotation index exceeded the platform limit",
                            )
                        })?;
                        let identity = CitationId {
                            item_id: message.id.clone(),
                            content_index,
                            annotation_index,
                        };
                        if let Some(streamed) = self.citations.get(&identity) {
                            if streamed != annotation {
                                return Err(protocol_error(
                                    "OpenAI message item changed a streamed citation",
                                ));
                            }
                        } else {
                            self.citations.insert(identity, annotation.clone());
                            events.push(LanguageStreamEvent::Citation(project_citation(
                                &message.id,
                                usize::try_from(annotation_index).map_err(|_| {
                                    protocol_error(
                                        "OpenAI message annotation index exceeded the platform limit",
                                    )
                                })?,
                                annotation,
                            )));
                        }
                    }
                }
                OutputContentPart::Refusal(refusal) => {
                    let lane =
                        ContentLaneId::new(&message.id, ContentLaneKind::Refusal, content_index);
                    let streamed = self.refusals.get(&lane).map(String::as_str);
                    if is_partial
                        && self.emitted_refusals.contains(&lane)
                        && streamed.is_some_and(|value| {
                            value != refusal.refusal && value.starts_with(&refusal.refusal)
                        })
                    {
                        self.replay_status.record_provider_item_conflict();
                        continue;
                    }
                    if self.refusal_ended.contains(&lane)
                        && streamed != Some(refusal.refusal.as_str())
                    {
                        return Err(protocol_error(
                            "OpenAI message item disagreed with a completed refusal lane",
                        ));
                    }
                    if let Some(streamed) = streamed
                        && refusal.refusal.strip_prefix(streamed).is_none()
                    {
                        return Err(protocol_error(
                            "OpenAI message item disagreed with its streamed refusal deltas",
                        ));
                    }
                    self.refusals.insert(lane.clone(), refusal.refusal.clone());
                    self.refusal_ended.insert(lane.clone());
                    if self.emitted_refusals.insert(lane) {
                        events.push(LanguageStreamEvent::Refusal {
                            reason: Some(refusal.refusal.clone()),
                        });
                    }
                }
                OutputContentPart::Unknown(_) => {}
            }
        }
        Ok(())
    }

    pub(super) fn observed_partial_content(
        &self,
        item: &OutputItem,
    ) -> Vec<PartialLanguageOutputPart> {
        let Some(item_id) = item.id() else {
            return Vec::new();
        };
        let (lower, upper) = ContentLaneId::bounds(item_id);
        match item {
            OutputItem::Message(_) => {
                let text =
                    self.text_values
                        .range(lower.clone()..=upper.clone())
                        .map(|(lane, text)| {
                            (
                                lane.index,
                                PartialLanguageOutputPart::Text { text: text.clone() },
                            )
                        });
                let refusals = self
                    .refusals
                    .range(lower..=upper)
                    .filter(|(lane, _)| self.emitted_refusals.contains(*lane))
                    .map(|(lane, reason)| {
                        (
                            lane.index,
                            PartialLanguageOutputPart::Refusal {
                                reason: Some(reason.clone()),
                            },
                        )
                    });
                let mut parts = text.chain(refusals).collect::<Vec<_>>();
                parts.sort_by_key(|(index, _)| *index);
                parts.into_iter().map(|(_, part)| part).collect()
            }
            OutputItem::Reasoning(_) => self
                .reasoning_values
                .range(lower..=upper)
                .map(|(_, text)| PartialLanguageOutputPart::Reasoning { text: text.clone() })
                .collect(),
            _ => Vec::new(),
        }
    }
}

fn ensure_observed_lanes_are_covered<'a>(
    observed: impl IntoIterator<Item = &'a ContentLaneId>,
    expected: &BTreeSet<ContentLaneId>,
) -> Result<(), Error> {
    if observed.into_iter().any(|lane| !expected.contains(lane)) {
        Err(protocol_error(
            "OpenAI terminal output item omitted or changed an observed content lane",
        ))
    } else {
        Ok(())
    }
}
