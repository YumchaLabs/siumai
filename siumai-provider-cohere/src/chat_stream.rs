//! Incremental Cohere v2 Chat SSE decoding.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::de::DeserializeOwned;
use serde_json::Value;
use siumai_core::{
    Citation, ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, DecoderLifecycle, Error, ErrorKind,
    ExecutionOwner, LanguageIncompleteReason, LanguageStreamDecoder, LanguageStreamEvent,
    LanguageTermination, ModelId, ResponseDiagnostics, StreamTerminal, ToolCall, UsageUpdate,
};
use siumai_transport::framing::SseEvent;

use super::chat_limits::{CitationBudget, validate_tool_plan};
use super::chat_wire::{
    ChatLogprobs, WireCitation, WireToolCall, build_response, decode_usage, protocol, termination,
};
use siumai_compat_core::http::decode_json;

type Event = LanguageStreamEvent;

struct Block<T> {
    value: T,
    ended: bool,
}

impl<T> Block<T> {
    fn new(value: T) -> Self {
        Self {
            value,
            ended: false,
        }
    }
}

#[derive(Clone, Copy)]
enum ContentKind {
    Text,
    Thinking,
}

struct ContentBlock {
    kind: ContentKind,
    text: String,
}

impl ContentKind {
    fn field(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Thinking => "thinking",
        }
    }

    fn start(self, id: String) -> Event {
        match self {
            Self::Text => Event::TextStart { id },
            Self::Thinking => Event::ReasoningStart { id },
        }
    }

    fn delta(self, id: String, delta: String) -> Event {
        match self {
            Self::Text => Event::TextDelta { id, delta },
            Self::Thinking => Event::ReasoningDelta { id, delta },
        }
    }

    fn end(self, id: String) -> Event {
        match self {
            Self::Text => Event::TextEnd { id },
            Self::Thinking => Event::ReasoningEnd { id },
        }
    }

    fn part(self, text: String) -> ContentPart {
        match self {
            Self::Text => ContentPart::Text { text },
            Self::Thinking => ContentPart::Reasoning { text },
        }
    }
}

/// The transport bounds aggregate SSE bytes, frames, and event count. Retained
/// content is accumulated once per block; tool arguments additionally obey the
/// canonical semantic tool-input limit. Sparse indices never drive allocations.
pub(super) struct ChatStreamDecoder {
    model: ModelId,
    lifecycle: DecoderLifecycle,
    diagnostics: ResponseDiagnostics,
    started: bool,
    id: Option<String>,
    content: BTreeMap<usize, Block<ContentBlock>>,
    tools: BTreeMap<usize, Block<WireToolCall>>,
    calls: BTreeMap<usize, ToolCall>,
    tool_ids: BTreeSet<String>,
    citations: BTreeMap<usize, Block<Vec<Citation>>>,
    active_content: ActiveBlocks,
    active_tools: ActiveBlocks,
    active_citations: ActiveBlocks,
    citation_budget: CitationBudget,
    tool_plan: Option<String>,
    logprobs: ChatLogprobs,
}

impl ChatStreamDecoder {
    pub(super) fn new(model: ModelId, diagnostics: ResponseDiagnostics) -> Self {
        Self {
            model,
            lifecycle: DecoderLifecycle::default(),
            diagnostics,
            started: false,
            id: None,
            content: BTreeMap::new(),
            tools: BTreeMap::new(),
            calls: BTreeMap::new(),
            tool_ids: BTreeSet::new(),
            citations: BTreeMap::new(),
            active_content: ActiveBlocks::default(),
            active_tools: ActiveBlocks::default(),
            active_citations: ActiveBlocks::default(),
            citation_budget: CitationBudget::default(),
            tool_plan: None,
            logprobs: ChatLogprobs::default(),
        }
    }

    fn decode_event(&mut self, frame: &SseEvent) -> Result<Vec<Event>, Error> {
        let data = frame.data().trim();
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let wire: Value = decode_json(data.as_bytes(), "invalid Cohere Chat SSE data")?;
        let kind = required_string(&wire, "/type")?;
        let event_type = frame.event_type().trim();
        if !event_type.is_empty() && event_type != "message" && event_type != kind {
            return Err(protocol(
                "Cohere Chat SSE event name disagrees with its data type",
            ));
        }
        if kind == "debug" {
            return Ok(Vec::new());
        }
        if kind == "message-start" {
            if self.started {
                return Err(protocol("Cohere Chat SSE repeated message-start"));
            }
            if wire
                .pointer("/delta/message/role")
                .and_then(Value::as_str)
                .is_some_and(|role| role != "assistant")
            {
                return Err(protocol("Cohere Chat SSE started a non-assistant message"));
            }
            self.started = true;
            self.id = wire
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(str::to_owned);
            return Ok(vec![Event::Started {
                id: self.id.clone(),
                model: Some(self.model.clone()),
            }]);
        }
        if !self.started {
            return Err(protocol(
                "Cohere Chat SSE received content before message-start",
            ));
        }
        let index = wire
            .get("index")
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| protocol("Cohere Chat SSE has an invalid block index"))
            })
            .transpose()?;
        match kind {
            "content-start" => self.start_content(index, &wire),
            "content-delta" => self.delta_content(index, &wire),
            "content-end" => self.end_content(index),
            "tool-plan-delta" => self.delta_plan(&wire),
            "tool-call-start" => self.start_tool(index, &wire),
            "tool-call-delta" => self.delta_tool(index, &wire),
            "tool-call-end" => self.end_tool(index),
            "citation-start" => self.start_citation(index, &wire),
            "citation-end" => self.end_citation(index),
            "message-end" => self.end_message(&wire),
            _ => Err(protocol("Cohere Chat SSE returned an unknown event type")),
        }
    }

    fn start_content(&mut self, index: Option<usize>, wire: &Value) -> Result<Vec<Event>, Error> {
        let content = required_value(wire, "/delta/message/content")?;
        let kind = match required_string(content, "/type")? {
            "text" => ContentKind::Text,
            "thinking" => ContentKind::Thinking,
            _ => return Err(protocol("Cohere Chat SSE returned an unknown content type")),
        };
        let text = content
            .get(kind.field())
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let index = start_index(&self.content, index)?;
        self.active_content.insert(index);
        let id = format!("content-{index}");
        let mut events = vec![kind.start(id.clone())];
        if !text.is_empty() {
            events.push(kind.delta(id, text.clone()));
        }
        self.content
            .insert(index, Block::new(ContentBlock { kind, text }));
        Ok(events)
    }

    fn delta_content(&mut self, index: Option<usize>, wire: &Value) -> Result<Vec<Event>, Error> {
        let index = self.active_content.resolve(index)?;
        let block = &mut active_block(&mut self.content, index)?.value;
        let content = required_value(wire, "/delta/message/content")?;
        let delta = content
            .get(block.kind.field())
            .and_then(Value::as_str)
            .ok_or_else(|| {
                protocol("Cohere Chat SSE content delta does not match its content block")
            })?;
        if let Some(entry) = wire.get("logprobs").filter(|value| !value.is_null()) {
            self.logprobs.push_wire(entry)?;
        }
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        block.text.push_str(delta);
        Ok(vec![
            block
                .kind
                .delta(format!("content-{index}"), delta.to_owned()),
        ])
    }

    fn end_content(&mut self, index: Option<usize>) -> Result<Vec<Event>, Error> {
        let index = self.active_content.resolve(index)?;
        let block = active_block(&mut self.content, index)?;
        block.ended = true;
        self.active_content.remove(index);
        Ok(vec![block.value.kind.end(format!("content-{index}"))])
    }

    fn delta_plan(&mut self, wire: &Value) -> Result<Vec<Event>, Error> {
        let delta = required_string(wire, "/delta/message/tool_plan")?;
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        let total_bytes = self
            .tool_plan
            .as_ref()
            .map_or(0, String::len)
            .saturating_add(delta.len());
        validate_tool_plan(total_bytes)
            .map_err(|reason| Error::new(ErrorKind::ResponseLimit, reason))?;
        let mut events = Vec::new();
        if self.tool_plan.is_none() {
            events.push(Event::ReasoningStart {
                id: "tool-plan".to_owned(),
            });
        }
        self.tool_plan
            .get_or_insert_with(String::new)
            .push_str(delta);
        events.push(Event::ReasoningDelta {
            id: "tool-plan".to_owned(),
            delta: delta.to_owned(),
        });
        Ok(events)
    }

    fn start_tool(&mut self, index: Option<usize>, wire: &Value) -> Result<Vec<Event>, Error> {
        let call: WireToolCall = decode_value(required_value(wire, "/delta/message/tool_calls")?)?;
        call.validate_identity()?;
        if !self.tool_ids.insert(call.id.clone()) {
            return Err(protocol(
                "Cohere Chat SSE returned a duplicate tool call ID",
            ));
        }
        let arguments = call.function.arguments.as_deref().unwrap_or_default();
        check_arguments_len(arguments.len())?;
        let index = start_index(&self.tools, index)?;
        self.active_tools.insert(index);
        let mut events = vec![Event::ToolInputStart {
            id: call.id.clone(),
            name: call.function.name.clone(),
            owner: ExecutionOwner::Local,
        }];
        if !arguments.is_empty() {
            events.push(Event::ToolInputDelta {
                id: call.id.clone(),
                delta: arguments.to_owned(),
            });
        }
        self.tools.insert(index, Block::new(call));
        Ok(events)
    }

    fn delta_tool(&mut self, index: Option<usize>, wire: &Value) -> Result<Vec<Event>, Error> {
        let index = self.active_tools.resolve(index)?;
        let call = &mut active_block(&mut self.tools, index)?.value;
        if let Some(id) = optional_identity_str(wire, "/delta/message/tool_calls/id")?
            && id != call.id
        {
            return Err(protocol(
                "Cohere Chat SSE tool-call-delta conflicted with its established tool call ID",
            ));
        }
        if let Some(kind) = optional_identity_str(wire, "/delta/message/tool_calls/type")?
            && kind != "function"
        {
            return Err(protocol(
                "Cohere Chat SSE tool-call-delta carried an unsupported tool call type",
            ));
        }
        if let Some(name) = optional_identity_str(wire, "/delta/message/tool_calls/function/name")?
            && name != call.function.name
        {
            return Err(protocol(
                "Cohere Chat SSE tool-call-delta conflicted with its established tool name",
            ));
        }
        let delta = required_string(wire, "/delta/message/tool_calls/function/arguments")?;
        let arguments = call.function.arguments.get_or_insert_with(String::new);
        check_arguments_len(arguments.len().saturating_add(delta.len()))?;
        arguments.push_str(delta);
        Ok(vec![Event::ToolInputDelta {
            id: call.id.clone(),
            delta: delta.to_owned(),
        }])
    }

    fn end_tool(&mut self, index: Option<usize>) -> Result<Vec<Event>, Error> {
        let index = self.active_tools.resolve(index)?;
        let block = active_block(&mut self.tools, index)?;
        let pending = WireToolCall {
            id: block.value.id.clone(),
            kind: block.value.kind.clone(),
            function: super::chat_wire::WireFunction {
                name: block.value.function.name.clone(),
                arguments: std::mem::take(&mut block.value.function.arguments),
            },
        };
        let call = pending.into_call()?;
        block.ended = true;
        self.active_tools.remove(index);
        self.calls.insert(index, call.clone());
        Ok(vec![Event::ToolCall(call)])
    }

    fn start_citation(&mut self, index: Option<usize>, wire: &Value) -> Result<Vec<Event>, Error> {
        let index = start_index(&self.citations, index)?;
        let mut citations = Vec::new();
        match wire.pointer("/delta/message/citations") {
            None | Some(Value::Null) => {}
            Some(Value::Array(values)) => {
                for value in values {
                    citations.extend(
                        decode_value::<WireCitation>(value)?
                            .into_citations(&mut self.citation_budget)?,
                    );
                }
            }
            Some(value) => citations.extend(
                decode_value::<WireCitation>(value)?.into_citations(&mut self.citation_budget)?,
            ),
        }
        self.active_citations.insert(index);
        self.citations.insert(index, Block::new(citations));
        Ok(Vec::new())
    }

    fn end_citation(&mut self, index: Option<usize>) -> Result<Vec<Event>, Error> {
        let index = self.active_citations.resolve(index)?;
        let block = active_block(&mut self.citations, index)?;
        block.ended = true;
        self.active_citations.remove(index);
        Ok(block.value.iter().cloned().map(Event::Citation).collect())
    }

    fn end_message(&mut self, wire: &Value) -> Result<Vec<Event>, Error> {
        if self.id.is_none()
            && let Some(id) = wire
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
        {
            self.id = Some(id.to_owned());
        }
        let usage = decode_usage(wire.pointer("/delta/usage"));
        let mut events = Vec::new();
        if self.tool_plan.is_some() {
            events.push(Event::ReasoningEnd {
                id: "tool-plan".to_owned(),
            });
        }
        if wire
            .pointer("/delta/usage")
            .is_some_and(|value| !value.is_null())
        {
            events.push(Event::Usage(UsageUpdate::snapshot(usage.clone())));
        }
        let termination = match termination(required_string(wire, "/delta/finish_reason")?) {
            Ok(value) => value,
            Err(error) => {
                events.push(Event::Terminal(StreamTerminal::Failed {
                    error: error.with_diagnostics(self.diagnostics.clone()),
                    partial: None,
                }));
                return Ok(events);
            }
        };
        let truncated = matches!(
            termination,
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
        );
        if !truncated
            && (!self.active_content.indices.is_empty()
                || !self.active_tools.indices.is_empty()
                || !self.active_citations.indices.is_empty())
        {
            return Err(protocol("Cohere Chat SSE completed with unfinished blocks"));
        }
        let mut content = Vec::new();
        for (index, block) in std::mem::take(&mut self.content) {
            if !block.ended {
                events.push(block.value.kind.end(format!("content-{index}")));
            }
            if !block.value.text.is_empty() {
                content.push(block.value.kind.part(block.value.text));
            }
        }
        content.extend(
            std::mem::take(&mut self.calls)
                .into_values()
                .map(ContentPart::ToolCall),
        );
        for block in std::mem::take(&mut self.citations)
            .into_values()
            .filter(|block| block.ended)
        {
            content.extend(block.value.into_iter().map(ContentPart::Citation));
        }
        let response = build_response(
            self.id.take(),
            &self.model,
            termination,
            content,
            usage,
            self.tool_plan.take(),
            std::mem::take(&mut self.logprobs),
        )?;
        events.push(Event::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        }));
        Ok(events)
    }
}

impl LanguageStreamDecoder for ChatStreamDecoder {
    type ProtocolFrame = SseEvent;

    fn decode(&mut self, frame: &SseEvent) -> Result<Vec<Event>, Error> {
        self.lifecycle.ensure_decode_allowed()?;
        let events = self.decode_event(frame)?;
        self.lifecycle.record(&events)?;
        Ok(events)
    }

    fn finish(&mut self) -> Result<Vec<Event>, Error> {
        if self.lifecycle.begin_finish()? {
            Ok(Vec::new())
        } else {
            Err(Error::unexpected_eof())
        }
    }

    fn terminal_seen(&self) -> bool {
        self.lifecycle.terminal_seen()
    }
}

fn start_index<T>(
    blocks: &BTreeMap<usize, Block<T>>,
    index: Option<usize>,
) -> Result<usize, Error> {
    let index = match index {
        Some(index) => index,
        None => blocks
            .last_key_value()
            .map_or(Some(0), |(index, _)| index.checked_add(1))
            .ok_or_else(|| protocol("Cohere Chat SSE exhausted block indices"))?,
    };
    if blocks.contains_key(&index) {
        return Err(protocol("Cohere Chat SSE repeated a block start"));
    }
    Ok(index)
}

// A dense set gives indexless events constant-time access even after many blocks have closed.
#[derive(Default)]
struct ActiveBlocks {
    indices: Vec<usize>,
    positions: HashMap<usize, usize>,
}

impl ActiveBlocks {
    fn insert(&mut self, index: usize) {
        self.positions.insert(index, self.indices.len());
        self.indices.push(index);
    }

    fn remove(&mut self, index: usize) {
        if let Some(position) = self.positions.remove(&index) {
            self.indices.swap_remove(position);
            if let Some(swapped) = self.indices.get(position)
                && let Some(previous) = self.positions.get_mut(swapped)
            {
                *previous = position;
            }
        }
    }

    fn resolve(&self, index: Option<usize>) -> Result<usize, Error> {
        match (index, self.indices.as_slice()) {
            (Some(index), _) => Ok(index),
            (None, [index]) => Ok(*index),
            _ => Err(protocol(
                "Cohere Chat SSE omitted an unambiguous active block index",
            )),
        }
    }
}

fn active_block<T>(
    blocks: &mut BTreeMap<usize, Block<T>>,
    index: usize,
) -> Result<&mut Block<T>, Error> {
    blocks
        .get_mut(&index)
        .filter(|block| !block.ended)
        .ok_or_else(|| protocol("Cohere Chat SSE referenced a block that is not open"))
}

fn required_value<'a>(wire: &'a Value, pointer: &str) -> Result<&'a Value, Error> {
    wire.pointer(pointer)
        .filter(|value| !value.is_null())
        .ok_or_else(|| protocol("Cohere Chat SSE is missing a required field"))
}

fn required_string<'a>(wire: &'a Value, pointer: &str) -> Result<&'a str, Error> {
    required_value(wire, pointer)?
        .as_str()
        .ok_or_else(|| protocol("Cohere Chat SSE returned a non-string field"))
}

fn optional_identity_str<'a>(wire: &'a Value, pointer: &str) -> Result<Option<&'a str>, Error> {
    match wire.pointer(pointer) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok((!value.is_empty()).then_some(value.as_str())),
        Some(_) => Err(protocol(
            "Cohere Chat SSE returned a non-string tool identity field",
        )),
    }
}

fn decode_value<T: DeserializeOwned>(value: &Value) -> Result<T, Error> {
    T::deserialize(value).map_err(|source| {
        protocol("Cohere Chat SSE returned an invalid event payload").with_source(source)
    })
}

fn check_arguments_len(bytes: usize) -> Result<(), Error> {
    if bytes > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
        Err(Error::new(
            ErrorKind::ResponseLimit,
            "Cohere Chat SSE tool input exceeds its byte limit",
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use siumai_transport::{TransportLimits, framing::SseDecoder};

    #[test]
    fn sequential_indexless_events_resolve_only_open_blocks() {
        let mut framing = SseDecoder::new(&TransportLimits::default());
        let mut decoder =
            ChatStreamDecoder::new(ModelId::new("future-command").unwrap(), Default::default());
        let mut decode = |event: Value| {
            let frames = framing
                .push(format!("data: {event}\n\n").as_bytes())
                .unwrap();
            decoder.decode(&frames[0]).unwrap()
        };
        decode(json!({"type":"message-start"}));
        for kind in ["thinking", "text"] {
            decode(
                json!({"type":"content-start","delta":{"message":{"content":{"type":kind,(kind):""}}}}),
            );
            assert!(
                decode(json!({"type":"content-delta","delta":{"message":{"content":{(kind):""}}}}))
                    .is_empty()
            );
            decode(json!({"type":"content-end"}));
        }
        for index in 2..34 {
            decode(json!({"type":"content-start","delta":{"message":{"content":{"type":"text"}}}}));
            let events = decode(
                json!({"type":"content-delta","delta":{"message":{"content":{"text":"a"}}}}),
            );
            assert!(
                matches!(events.as_slice(), [Event::TextDelta { id, delta }] if id == &format!("content-{index}") && delta == "a")
            );
            decode(json!({"type":"content-end"}));
        }
        let events = decode(json!({"type":"message-end","delta":{"finish_reason":"COMPLETE"}}));
        assert!(
            matches!(events.as_slice(), [Event::Terminal(StreamTerminal::Completed { response })]
            if response.content().len() == 32 && response.output_text().as_deref() == Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"))
        );
    }

    #[test]
    fn tolerates_empty_keepalives_trimmed_event_names_and_response_id_drift() {
        let mut framing = SseDecoder::new(&TransportLimits::default());
        let mut decoder =
            ChatStreamDecoder::new(ModelId::new("future-command").unwrap(), Default::default());
        let raw = concat!(
            "data: \n\n",
            "data:   \t  \n\n",
            "event:  message-start \ndata: {\"type\":\"message-start\",\"id\":\"resp-first\"}\n\n",
            "event: content-start \ndata: {\"type\":\"content-start\",\"index\":0,\"delta\":{\"message\":{\"content\":{\"type\":\"text\"}}}}\n\n",
            "event: content-delta \ndata: {\"type\":\"content-delta\",\"index\":0,\"delta\":{\"message\":{\"content\":{\"text\":\"ok\"}}}}\n\n",
            "event: content-end \ndata: {\"type\":\"content-end\",\"index\":0}\n\n",
            "event: message-end \ndata: {\"type\":\"message-end\",\"id\":\"resp-drifted\",\"delta\":{\"finish_reason\":\"COMPLETE\"}}\n\n",
        );
        let frames = framing.push(raw.as_bytes()).unwrap();
        let mut events = Vec::new();
        for frame in &frames {
            events.extend(decoder.decode(frame).unwrap());
        }
        let Some(Event::Terminal(StreamTerminal::Completed { response })) = events.last() else {
            panic!("expected completed terminal: {events:?}");
        };
        assert_eq!(response.id(), Some("resp-first"));
        assert_eq!(response.output_text().as_deref(), Some("ok"));
    }

    #[test]
    fn tool_call_delta_accepts_matching_or_empty_identity_and_rejects_conflicts() {
        let mut framing = SseDecoder::new(&TransportLimits::default());
        let decode_one =
            |framing: &mut SseDecoder, decoder: &mut ChatStreamDecoder, event: Value| {
                let frames = framing
                    .push(format!("data: {event}\n\n").as_bytes())
                    .unwrap();
                decoder.decode(&frames[0])
            };

        // Matching and empty optional identity fields succeed.
        let mut ok_decoder =
            ChatStreamDecoder::new(ModelId::new("future-command").unwrap(), Default::default());
        decode_one(
            &mut framing,
            &mut ok_decoder,
            json!({"type":"message-start"}),
        )
        .unwrap();
        decode_one(
            &mut framing,
            &mut ok_decoder,
            json!({"type":"tool-call-start","index":0,"delta":{"message":{"tool_calls":{
                "id":"call-1","type":"function","function":{"name":"lookup","arguments":"{"}
            }}}}),
        )
        .unwrap();
        decode_one(
            &mut framing,
            &mut ok_decoder,
            json!({"type":"tool-call-delta","index":0,"delta":{"message":{"tool_calls":{
                "id":"call-1","type":"function","function":{"name":"lookup","arguments":"\"k\":"}
            }}}}),
        )
        .unwrap();
        decode_one(
            &mut framing,
            &mut ok_decoder,
            json!({"type":"tool-call-delta","index":0,"delta":{"message":{"tool_calls":{
                "id":"","type":"","function":{"name":"","arguments":"1}"}
            }}}}),
        )
        .unwrap();
        let ended = decode_one(
            &mut framing,
            &mut ok_decoder,
            json!({"type":"tool-call-end","index":0}),
        )
        .unwrap();
        assert!(matches!(
            ended.as_slice(),
            [Event::ToolCall(call)] if call.id() == "call-1" && call.name() == "lookup" && call.arguments() == &json!({"k": 1})
        ));

        // Conflicting id, unsupported type, or conflicting function name fail.
        for bad_tool_calls in [
            json!({"id":"call-2","function":{"arguments":"}"}}),
            json!({"type":"code","function":{"arguments":"}"}}),
            json!({"function":{"name":"other","arguments":"}"}}),
        ] {
            let mut decoder =
                ChatStreamDecoder::new(ModelId::new("future-command").unwrap(), Default::default());
            decode_one(&mut framing, &mut decoder, json!({"type":"message-start"})).unwrap();
            decode_one(
                &mut framing,
                &mut decoder,
                json!({"type":"tool-call-start","index":0,"delta":{"message":{"tool_calls":{
                    "id":"call-1","type":"function","function":{"name":"lookup","arguments":"{"}
                }}}}),
            )
            .unwrap();
            let err = decode_one(
                &mut framing,
                &mut decoder,
                json!({"type":"tool-call-delta","index":0,"delta":{"message":{"tool_calls":bad_tool_calls}}}),
            )
            .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Protocol);
        }
    }
}
