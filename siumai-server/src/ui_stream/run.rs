use std::collections::{BTreeMap, hash_map::RandomState};
use std::hash::BuildHasher;
use std::pin::Pin;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use futures::{Stream, StreamExt};
use siumai_core::{
    ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, LanguageStreamEvent, ToolCall, ToolResult,
};
use siumai_runtime::{RunEvent, RunStream, RunTerminal, StepRecord, SuspensionReason};

use crate::DEFAULT_JSON_RESPONSE_LIMIT_BYTES;
use crate::json::JsonByteCount;

use super::{
    UiMessageChunk, UiStreamOptions, citation_chunk, refusal_chunks, stream_error_chunk,
    text_chunks, tool_input_chunk, tool_input_start_chunk, tool_result_chunk, ui_finish_reason,
    write_ui_message_chunk_json,
};

const MAX_STEP_TOOL_INPUTS: usize = 256;
const MAX_STEP_TOOL_INPUT_BYTES: usize = 2 * DEFAULT_TOOL_INPUT_BYTE_LIMIT;
const MAX_STEP_DISPLAY_PARTS: usize = 256;
const MAX_PART_ID_BYTES: usize = 512;

/// Project a runtime tool run into UI Message Stream Protocol v1 chunks.
///
/// Each approval has an opaque ID. Persist the emitted ID with its pending run,
/// step, and frozen call for resume. Tool call IDs are scoped to the step.
/// Verify the association and authenticate the actor before honoring a decision.
///
/// The projection allows up to 256 tool inputs and 2 MiB of tool input per
/// step. Model-supplied output is provisional until the runtime completes the
/// step. A cancelled run ends with an `abort` chunk.
///
/// See the [AI SDK tool approval guide](https://ai-sdk.dev/docs/ai-sdk-ui/chatbot-tool-usage)
/// for the browser-side `useChat` flow.
pub fn project_run_stream_to_ui_chunks(
    mut stream: RunStream,
    options: UiStreamOptions,
) -> Pin<Box<dyn Stream<Item = UiMessageChunk> + Send>> {
    Box::pin(async_stream::stream! {
        yield UiMessageChunk::Start {
            message_id: options.message_id,
            message_metadata: options.message_metadata,
        };
        let mut step_open = false;
        let mut step = UiStep::default();
        while let Some(event) = stream.next().await {
            let chunks = match event {
                RunEvent::StepStarted { index, .. } => {
                    if step_open {
                        yield UiMessageChunk::FinishStep;
                    }
                    step_open = true;
                    step = UiStep { index, ..UiStep::default() };
                    yield UiMessageChunk::StartStep;
                    continue;
                }
                RunEvent::Terminal(terminal) => {
                    let finish_reason = match terminal {
                        RunTerminal::Completed { report } | RunTerminal::Stopped { report, .. } => {
                            report.final_response().map(|response| ui_finish_reason(response.termination()))
                        }
                        RunTerminal::Suspended { reason: SuspensionReason::AwaitingApproval { call_ids }, .. } => {
                            if !call_ids.iter().all(|id| step.tools.get(id).is_some_and(|tool| tool.published && !tool.local_output)) {
                                yield stream_error_chunk();
                                return;
                            }
                            for tool_call_id in call_ids {
                                yield approval_request(tool_call_id, new_approval_id());
                            }
                            Some("tool-calls")
                        }
                        RunTerminal::Suspended { reason: SuspensionReason::AwaitingProvider { .. }, .. } => {
                            // The runtime can suspend for a provider without a StepFinished record.
                            let Ok(chunks) = step.finish_prepared() else {
                                yield stream_error_chunk();
                                return;
                            };
                            for chunk in chunks {
                                yield chunk;
                            }
                            Some("tool-calls")
                        }
                        RunTerminal::Cancelled { .. } => {
                            yield UiMessageChunk::Abort;
                            return;
                        }
                        _ => {
                            yield stream_error_chunk();
                            return;
                        }
                    };
                    if step_open {
                        yield UiMessageChunk::FinishStep;
                    }
                    yield UiMessageChunk::Finish {
                        finish_reason: finish_reason.map(str::to_owned),
                        message_metadata: None,
                    };
                    return;
                }
                RunEvent::Model { event, .. } => step.model_chunks(event),
                RunEvent::ToolPrepared { call, .. } => step.prepare(call).map(|()| Vec::new()),
                RunEvent::ToolCompleted { result, .. } => {
                    step.record_result(result, ResultSource::Local).map(|()| Vec::new())
                }
                RunEvent::StepFinished { record } => step.finish(&record),
                _ => continue,
            };
            let Ok(chunks) = chunks else {
                yield stream_error_chunk();
                return;
            };
            for chunk in chunks {
                yield chunk;
            }
        }
        yield stream_error_chunk();
    })
}

#[derive(Default)]
pub(super) struct UiStep {
    pub(super) index: u32,
    tools: BTreeMap<String, StepTool>,
    prepared: Vec<String>,
    tool_input_bytes: usize,
    tool_result_bytes: usize,
    observed: Vec<ObservedPart>,
    display_bytes: usize,
}

#[derive(Default)]
struct StepTool {
    started: bool,
    published: bool,
    result_published: bool,
    local_output: bool,
    input_bytes: usize,
    prepared: Option<ToolCall>,
    result: Option<BufferedResult>,
}

struct BufferedResult {
    source: ResultSource,
    bytes: usize,
    name: String,
    chunk: UiMessageChunk,
}

#[derive(Clone, Copy, PartialOrd, Ord, PartialEq, Eq)]
pub(super) enum ResultSource {
    Model,
    Response,
    Local,
}

pub(super) struct InvalidStep;

fn push_result_chunks(chunk: UiMessageChunk, chunks: &mut Vec<UiMessageChunk>) {
    if let UiMessageChunk::ToolOutputDenied { tool_call_id } = &chunk {
        let approval_id = new_approval_id();
        chunks.push(approval_request(tool_call_id.clone(), approval_id.clone()));
        chunks.push(UiMessageChunk::ToolApprovalResponse {
            approval_id,
            approved: false,
            reason: None,
        });
    }
    chunks.push(chunk);
}

impl UiStep {
    pub(super) fn with_index(index: u32) -> Self {
        Self {
            index,
            ..Self::default()
        }
    }

    pub(super) fn model_chunks(
        &mut self,
        event: LanguageStreamEvent,
    ) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let chunk = match event {
            LanguageStreamEvent::TextStart { id } => self.start_text(id, false)?,
            LanguageStreamEvent::TextDelta { id, delta } => self.text_delta(id, delta, false)?,
            LanguageStreamEvent::TextEnd { id } => self.end_text(id, false)?,
            LanguageStreamEvent::ReasoningStart { id } => self.start_text(id, true)?,
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                self.text_delta(id, delta, true)?
            }
            LanguageStreamEvent::ReasoningEnd { id } => self.end_text(id, true)?,
            LanguageStreamEvent::Refusal { reason } => {
                let id = format!("step-{}-refusal-{}", self.index, self.observed.len());
                self.observe(
                    ObservedPart::Refusal(reason.clone()),
                    reason.as_ref().map_or(0, String::len),
                )?;
                return Ok(refusal_chunks(id, reason).into());
            }
            LanguageStreamEvent::Citation(citation) => {
                let Some(chunk) = citation_chunk(citation) else {
                    return Ok(Vec::new());
                };
                self.observe(
                    ObservedPart::Citation(chunk.clone()),
                    citation_bytes(&chunk),
                )?;
                chunk
            }
            LanguageStreamEvent::ToolInputStart { id, name, owner } => {
                if name.len() > 128 {
                    return Err(InvalidStep);
                }
                let tool = tool_entry(&mut self.tools, &id)?;
                if tool.started || tool.published {
                    return Ok(Vec::new());
                }
                tool.started = true;
                tool_input_start_chunk(id, name, &owner)
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => {
                let Some(tool) = self
                    .tools
                    .get_mut(&id)
                    .filter(|tool| tool.started && !tool.published)
                else {
                    return Ok(Vec::new());
                };
                charge_tool_input(
                    tool,
                    &mut self.tool_input_bytes,
                    tool.input_bytes.saturating_add(delta.len()),
                )?;
                let chunk = UiMessageChunk::ToolInputDelta {
                    tool_call_id: id,
                    input_text_delta: delta,
                };
                write_ui_message_chunk_json(&chunk, std::io::sink()).map_err(|_| InvalidStep)?;
                chunk
            }
            LanguageStreamEvent::ToolResult(result) => {
                self.record_result(result, ResultSource::Model)?;
                return Ok(Vec::new());
            }
            _ => return Ok(Vec::new()),
        };
        Ok(vec![chunk])
    }

    fn prepare(&mut self, call: ToolCall) -> Result<(), InvalidStep> {
        let tool = self.reserve_call(&call)?;
        if tool.prepared.is_none() {
            let id = call.id().to_owned();
            tool.prepared = Some(call);
            self.prepared.push(id);
        }
        Ok(())
    }

    fn reserve_call(&mut self, call: &ToolCall) -> Result<&mut StepTool, InvalidStep> {
        let tool = tool_entry(&mut self.tools, call.id())?;
        let bytes = tool.input_bytes.max(call.input().encoded_json_bytes());
        charge_tool_input(tool, &mut self.tool_input_bytes, bytes)?;
        Ok(tool)
    }

    fn record_result(
        &mut self,
        result: ToolResult,
        source: ResultSource,
    ) -> Result<(), InvalidStep> {
        let tool = tool_entry(&mut self.tools, &result.call_id)?;
        if tool
            .result
            .as_ref()
            .is_some_and(|pending| pending.source > source)
        {
            return Ok(());
        }
        if result.name.len() > 128 {
            return Err(InvalidStep);
        }
        let name = result.name.clone();
        let chunk = tool_result_chunk(result);
        let bytes = tool_chunk_bytes(&chunk)?;
        let previous = tool.result.as_ref().map_or(0, |pending| pending.bytes);
        let mut retained = self.tool_result_bytes - previous;
        charge_bytes(&mut retained, bytes, DEFAULT_JSON_RESPONSE_LIMIT_BYTES)?;
        self.tool_result_bytes = retained;
        tool.result = Some(BufferedResult {
            source,
            bytes,
            name,
            chunk,
        });
        Ok(())
    }

    pub(super) fn observe_refusal(
        &mut self,
        id: String,
        reason: Option<String>,
    ) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        self.observe(
            ObservedPart::Refusal(reason.clone()),
            reason.as_ref().map_or(0, String::len),
        )?;
        Ok(refusal_chunks(id, reason).into())
    }

    pub(super) fn record_or_publish_result(
        &mut self,
        result: ToolResult,
        source: ResultSource,
    ) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let call_id = result.call_id.clone();
        self.record_result(result, source)?;
        let Some(tool) = self.tools.get_mut(&call_id) else {
            return Ok(Vec::new());
        };
        if tool.published
            && !tool.result_published
            && let Some(buffered) = tool.result.take()
        {
            self.tool_result_bytes -= buffered.bytes;
            tool.result_published = true;
            tool.local_output = buffered.source == ResultSource::Local;
            let mut chunks = Vec::new();
            push_result_chunks(buffered.chunk, &mut chunks);
            return Ok(chunks);
        }
        Ok(Vec::new())
    }

    pub(super) fn publish_call(
        &mut self,
        call: ToolCall,
        chunks: &mut Vec<UiMessageChunk>,
    ) -> Result<(), InvalidStep> {
        let tool = self.reserve_call(&call)?;
        if tool.published {
            if !tool.result_published
                && let Some(result) = tool.result.take()
            {
                if result.name != call.name() {
                    return Err(InvalidStep);
                }
                tool.result_published = true;
                tool.local_output = result.source == ResultSource::Local;
                self.tool_result_bytes -= result.bytes;
                push_result_chunks(result.chunk, chunks);
            }
            return Ok(());
        }
        let result = tool.result.take();
        if result
            .as_ref()
            .is_some_and(|result| result.name != call.name())
        {
            return Err(InvalidStep);
        }
        let chunk = tool_input_chunk(call);
        write_ui_message_chunk_json(&chunk, std::io::sink()).map_err(|_| InvalidStep)?;
        tool.published = true;
        tool.local_output = result
            .as_ref()
            .is_some_and(|result| result.source == ResultSource::Local);
        if result.is_some() {
            tool.result_published = true;
        }
        chunks.push(chunk);
        if let Some(result) = result {
            self.tool_result_bytes -= result.bytes;
            push_result_chunks(result.chunk, chunks);
        }
        Ok(())
    }

    fn finish_prepared(&mut self) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let mut chunks = self.close_text();
        for id in std::mem::take(&mut self.prepared) {
            if let Some(call) = self
                .tools
                .get_mut(&id)
                .and_then(|tool| tool.prepared.take())
            {
                self.publish_call(call, &mut chunks)?;
            }
        }
        Ok(chunks)
    }

    pub(super) fn finish(
        &mut self,
        record: &StepRecord,
    ) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let content = record.response().content();
        // Local outcomes are authoritative for calls executed by the runtime.
        for result in record.tool_results() {
            self.record_result(result.clone(), ResultSource::Local)?;
        }
        for part in content {
            if let ContentPart::ToolResult(result) = part {
                self.record_result(result.clone(), ResultSource::Response)?;
            }
        }
        self.prepared.clear();

        let mut chunks = self.close_text();
        let mut matched = vec![false; self.observed.len()];
        let mut display_parts = self.observed.len();
        for (index, part) in content.iter().enumerate() {
            if let ContentPart::ToolCall(call) = part {
                let frozen = self
                    .tools
                    .get_mut(call.id())
                    .and_then(|tool| tool.prepared.take());
                self.publish_call(frozen.unwrap_or_else(|| call.clone()), &mut chunks)?;
                continue;
            }
            if let Some((_, matched)) = self
                .observed
                .iter()
                .zip(&mut matched)
                .find(|(seen, matched)| !**matched && seen.matches(part))
            {
                *matched = true;
                continue;
            }
            if let ContentPart::Refusal {
                reason: Some(reason),
            } = part
                && self.match_refusal_fragments(reason, &mut matched)
            {
                continue;
            }
            let id = || format!("step-{}-part-{index}", record.index());
            let added: Vec<_> = match part {
                ContentPart::Text { text } | ContentPart::Reasoning { text } => {
                    charge_bytes(
                        &mut self.display_bytes,
                        text.len(),
                        DEFAULT_JSON_RESPONSE_LIMIT_BYTES,
                    )?;
                    text_chunks(
                        id(),
                        text.clone(),
                        matches!(part, ContentPart::Reasoning { .. }),
                    )
                    .into()
                }
                ContentPart::Refusal { reason } => {
                    charge_bytes(
                        &mut self.display_bytes,
                        reason.as_ref().map_or(0, String::len),
                        DEFAULT_JSON_RESPONSE_LIMIT_BYTES,
                    )?;
                    refusal_chunks(id(), reason.clone()).into()
                }
                ContentPart::Citation(citation) if citation.url.is_some() => {
                    charge_bytes(
                        &mut self.display_bytes,
                        citation
                            .source_id
                            .len()
                            .saturating_add(citation.url.as_ref().map_or(0, String::len))
                            .saturating_add(citation.title.as_ref().map_or(0, String::len)),
                        DEFAULT_JSON_RESPONSE_LIMIT_BYTES,
                    )?;
                    citation_chunk(citation.clone()).into_iter().collect()
                }
                _ => continue,
            };
            charge_bytes(&mut display_parts, 1, MAX_STEP_DISPLAY_PARTS)?;
            chunks.extend(added);
        }
        Ok(chunks)
    }

    fn match_refusal_fragments(&self, reason: &str, matched: &mut [bool]) -> bool {
        // The canonical stream can deliver refusal fragments without part IDs.
        let mut remaining = reason;
        let mut fragment_indices = Vec::new();
        for (index, part) in self.observed.iter().enumerate() {
            if let ObservedPart::Refusal(Some(fragment)) = part
                && !matched[index]
                && !fragment.is_empty()
            {
                let Some(suffix) = remaining.strip_prefix(fragment) else {
                    return false;
                };
                fragment_indices.push(index);
                remaining = suffix;
                if remaining.is_empty() {
                    for index in fragment_indices {
                        matched[index] = true;
                    }
                    return true;
                }
            }
        }
        false
    }

    fn observe(&mut self, part: ObservedPart, bytes: usize) -> Result<(), InvalidStep> {
        if self.observed.len() >= MAX_STEP_DISPLAY_PARTS {
            return Err(InvalidStep);
        }
        charge_bytes(
            &mut self.display_bytes,
            bytes,
            DEFAULT_JSON_RESPONSE_LIMIT_BYTES,
        )?;
        self.observed.push(part);
        Ok(())
    }

    fn start_text(&mut self, id: String, reasoning: bool) -> Result<UiMessageChunk, InvalidStep> {
        if id.len() > MAX_PART_ID_BYTES || self.active_text(&id, reasoning).is_some() {
            return Err(InvalidStep);
        }
        let bytes = id.len();
        self.observe(
            ObservedPart::Text {
                id: id.clone(),
                reasoning,
                text: String::new(),
                ended: false,
            },
            bytes,
        )?;
        Ok(if reasoning {
            UiMessageChunk::ReasoningStart { id }
        } else {
            UiMessageChunk::TextStart { id }
        })
    }

    fn active_text(&self, id: &str, reasoning: bool) -> Option<usize> {
        self.observed.iter().position(|part| {
            matches!(part, ObservedPart::Text {
            id: seen, reasoning: kind, ended: false, ..
        } if seen == id && *kind == reasoning)
        })
    }

    fn text_delta(
        &mut self,
        id: String,
        delta: String,
        reasoning: bool,
    ) -> Result<UiMessageChunk, InvalidStep> {
        let index = self.active_text(&id, reasoning).ok_or(InvalidStep)?;
        charge_bytes(
            &mut self.display_bytes,
            delta.len(),
            DEFAULT_JSON_RESPONSE_LIMIT_BYTES,
        )?;
        if let ObservedPart::Text { text, .. } = &mut self.observed[index] {
            text.push_str(&delta);
        }
        Ok(if reasoning {
            UiMessageChunk::ReasoningDelta { id, delta }
        } else {
            UiMessageChunk::TextDelta { id, delta }
        })
    }

    fn end_text(&mut self, id: String, reasoning: bool) -> Result<UiMessageChunk, InvalidStep> {
        let index = self.active_text(&id, reasoning).ok_or(InvalidStep)?;
        if let ObservedPart::Text { ended, .. } = &mut self.observed[index] {
            *ended = true;
        }
        Ok(text_end(id, reasoning))
    }

    fn close_text(&mut self) -> Vec<UiMessageChunk> {
        self.observed
            .iter_mut()
            .filter_map(|part| match part {
                ObservedPart::Text {
                    id,
                    reasoning,
                    ended,
                    ..
                } if !*ended => {
                    *ended = true;
                    Some(text_end(id.clone(), *reasoning))
                }
                _ => None,
            })
            .collect()
    }
}

enum ObservedPart {
    Text {
        id: String,
        reasoning: bool,
        text: String,
        ended: bool,
    },
    Refusal(Option<String>),
    Citation(UiMessageChunk),
}

impl ObservedPart {
    fn matches(&self, part: &ContentPart) -> bool {
        match (self, part) {
            (
                Self::Text {
                    text,
                    reasoning: false,
                    ..
                },
                ContentPart::Text { text: terminal },
            )
            | (
                Self::Text {
                    text,
                    reasoning: true,
                    ..
                },
                ContentPart::Reasoning { text: terminal },
            ) => text == terminal,
            (Self::Refusal(seen), ContentPart::Refusal { reason }) => seen == reason,
            (
                Self::Citation(UiMessageChunk::SourceUrl {
                    source_id,
                    url,
                    title,
                }),
                ContentPart::Citation(citation),
            ) => {
                *source_id == citation.source_id
                    && Some(url) == citation.url.as_ref()
                    && *title == citation.title
            }
            _ => false,
        }
    }
}

fn tool_entry<'a>(
    tools: &'a mut BTreeMap<String, StepTool>,
    id: &str,
) -> Result<&'a mut StepTool, InvalidStep> {
    if id.len() > MAX_PART_ID_BYTES
        || (tools.len() >= MAX_STEP_TOOL_INPUTS && !tools.contains_key(id))
    {
        return Err(InvalidStep);
    }
    Ok(tools.entry(id.to_owned()).or_default())
}

fn charge_tool_input(
    tool: &mut StepTool,
    total: &mut usize,
    bytes: usize,
) -> Result<(), InvalidStep> {
    if bytes > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
        return Err(InvalidStep);
    }
    charge_bytes(total, bytes - tool.input_bytes, MAX_STEP_TOOL_INPUT_BYTES)?;
    tool.input_bytes = bytes;
    Ok(())
}

fn charge_bytes(total: &mut usize, bytes: usize, limit: usize) -> Result<(), InvalidStep> {
    *total = total
        .checked_add(bytes)
        .filter(|sum| *sum <= limit)
        .ok_or(InvalidStep)?;
    Ok(())
}

fn tool_chunk_bytes(chunk: &UiMessageChunk) -> Result<usize, InvalidStep> {
    let mut count = JsonByteCount::default();
    write_ui_message_chunk_json(chunk, &mut count).map_err(|_| InvalidStep)?;
    Ok(count.len())
}

fn citation_bytes(chunk: &UiMessageChunk) -> usize {
    match chunk {
        UiMessageChunk::SourceUrl {
            source_id,
            url,
            title,
        } => source_id
            .len()
            .saturating_add(url.len())
            .saturating_add(title.as_ref().map_or(0, String::len)),
        _ => 0,
    }
}

fn text_end(id: String, reasoning: bool) -> UiMessageChunk {
    if reasoning {
        UiMessageChunk::ReasoningEnd { id }
    } else {
        UiMessageChunk::TextEnd { id }
    }
}

fn new_approval_id() -> String {
    static NAMESPACE: LazyLock<u128> = LazyLock::new(|| {
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let random = RandomState::new();
        let process = std::process::id();
        (u128::from(random.hash_one((process, time, 0_u8))) << 64)
            | u128::from(random.hash_one((process, time, 1_u8)))
    });
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    format!(
        "approval_{:032x}_{:016x}",
        *NAMESPACE,
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    )
}

fn approval_request(tool_call_id: String, approval_id: String) -> UiMessageChunk {
    UiMessageChunk::ToolApprovalRequest {
        approval_id,
        tool_call_id,
        reason: None,
    }
}
