use std::borrow::BorrowMut;
use std::collections::{BTreeMap, hash_map::RandomState};
use std::hash::BuildHasher;
use std::pin::Pin;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use futures::Stream;
use serde_json::{Map, Value};
use siumai_core::{
    Citation, ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, ErrorKind, ExecutionOwner,
    LanguageStreamEvent, MediaPart, ToolCall, ToolResult,
};
use siumai_runtime::{RunEvent, RunStatus, RunStopReason, RunStream, StepRecord};

use crate::GatewayLimits;
use crate::json::json_size;

use super::resume::{ResumedUiPart, UiStreamResumeState, UiStreamStateHandle};
use super::{
    TOOL_EXECUTION_FAILED_TEXT, UiMessageChunk, UiMessageMetadataEvent, UiResumeReplayMode,
    UiStreamOptions, citation_annotation_value, citation_chunk, encode_bounded_media_url,
    finish_step_chunk, format_stream_error, refusal_chunks, stream_error_chunk, text_chunks,
    text_chunks_with_citations, tool_input_chunk, tool_input_start_chunk, tool_result_chunk,
    ui_finish_reason,
};

const MAX_STEP_TOOL_INPUTS: usize = 256;
const MAX_STEP_TOOL_INPUT_BYTES: usize = 2 * DEFAULT_TOOL_INPUT_BYTE_LIMIT;
const MAX_STEP_DISPLAY_PARTS: usize = 256;
const MAX_PART_ID_BYTES: usize = 512;

/// Project the run's canonical events into UI Message Stream Protocol v1 chunks.
///
/// The runtime publishes structured text after validation. Attempt previews use transient
/// `data-provisional-output` chunks with `{ attempt, value }`. A `data-repair-started` chunk
/// describes the repair attempt before its `start-step`.
///
/// Pass `&mut stream` to retain access to [`RunStream::finish`]. For an external approval,
/// persist the emitted approval ID with the corresponding pending request's step and frozen
/// call, and keep the typed suspension on the server. Match that association and authenticate
/// the actor before resuming. For continuation SSE, reuse the existing UI message ID.
///
/// See the [AI SDK tool approval guide](https://ai-sdk.dev/docs/ai-sdk-ui/chatbot-tool-usage).
pub fn project_run_stream_to_ui_chunks<'a, T: Send + 'a>(
    stream: impl BorrowMut<RunStream<T>> + Send + 'a,
    options: UiStreamOptions,
) -> Pin<Box<dyn Stream<Item = UiMessageChunk> + Send + 'a>> {
    project_run_stream_to_ui_chunks_with_state(stream, options, None).0
}

/// Project a run stream into UI Message Stream Protocol v1 chunks while recording resumable state.
///
/// When `resume` is `Some`, it seeds the active step's already-emitted text prefix, non-text
/// parts, and published tool IDs so resuming the same `messageId` emits only missing suffixes,
/// tool outcomes, and later steps. When `resume` is `None`, an approval continuation still
/// inherits the prior step's bounded progress from [`RunStream::resumed_step_progress`].
///
/// The returned [`UiStreamStateHandle`] updates as chunks are handed to the output stream (not
/// upon browser-side rendering confirmation).
pub fn project_run_stream_to_ui_chunks_with_state<'a, T: Send + 'a>(
    mut stream: impl BorrowMut<RunStream<T>> + Send + 'a,
    options: UiStreamOptions,
    resume: Option<UiStreamResumeState>,
) -> (
    Pin<Box<dyn Stream<Item = UiMessageChunk> + Send + 'a>>,
    UiStreamStateHandle,
) {
    let message_id = options
        .message_id
        .or_else(|| resume.as_ref().and_then(|state| state.message_id.clone()));
    let projection = options.projection;
    let start_metadata = projection
        .message_metadata
        .as_ref()
        .and_then(|hook| hook(UiMessageMetadataEvent::Start))
        .or(options.message_metadata);
    let limits = options.limits;
    let sse_limit = limits.sse_event_bytes().saturating_sub(b"data: \n\n".len());
    let validated_start_chunk = {
        let candidate = UiMessageChunk::Start {
            message_id: message_id.clone(),
            message_metadata: start_metadata,
        };
        json_size(&candidate, sse_limit).ok().map(|_| candidate)
    };
    let initial_resume = match projection.resume_replay_mode {
        UiResumeReplayMode::Delta => resume.or_else(|| {
            stream.borrow_mut().resumed_step_progress().map(|progress| {
                UiStreamResumeState::from_runtime_progress(message_id.clone(), progress)
            })
        }),
        UiResumeReplayMode::Full => None,
    };
    let initial_snapshot = initial_resume
        .clone()
        .unwrap_or_else(|| UiStreamResumeState {
            message_id: message_id.clone(),
            ..UiStreamResumeState::default()
        });
    let handle = UiStreamStateHandle::new(initial_snapshot);
    let state_handle = handle.clone();

    let output = Box::pin(async_stream::stream! {
        let text_mode = stream.borrow_mut().is_text_output();
        let flags = UiProjectionFlags {
            send_reasoning: projection.send_reasoning,
            send_sources: projection.send_sources,
            send_tool_errors: projection.send_tool_errors,
        };
        let mut step_open = false;
        let Some(start_chunk) = validated_start_chunk else {
            yield stream_error_chunk();
            return;
        };
        let mut step = match initial_resume {
            Some(state) => match UiStep::from_resume(state, limits, text_mode, flags) {
                Ok(resumed) => resumed,
                Err(InvalidStep) => {
                    yield start_chunk;
                    yield stream_error_chunk();
                    return;
                }
            },
            None => UiStep::new(0, limits, text_mode, flags),
        };
        let mut finish_reason = None;
        let mut last_step_record: Option<Box<StepRecord>> = None;
        state_handle.update(step.snapshot_state(message_id.clone(), step_open));
        yield start_chunk;
        while let Some(event) = stream.borrow_mut().next_event().await {
            let chunks = match event {
                Ok(RunEvent::StepStarted { index, .. }) => {
                    step_open = true;
                    step = UiStep::new(index, limits, text_mode, flags);
                    state_handle.update(step.snapshot_state(message_id.clone(), step_open));
                    yield UiMessageChunk::StartStep;
                    continue;
                }
                Ok(RunEvent::StepReset { step: index, .. }) => {
                    step = UiStep::new(index, limits, text_mode, flags);
                    state_handle.update(step.snapshot_state(message_id.clone(), step_open));
                    yield UiMessageChunk::ResetStep;
                    continue;
                }
                Ok(RunEvent::Terminal { status, reason }) => {
                    let reason = match (status, reason.as_deref()) {
                        (RunStatus::Completed, _) => finish_reason,
                        (RunStatus::Suspended, _)
                        | (RunStatus::Stopped, Some(RunStopReason::AwaitingProvider { .. })) => Some("tool-calls"),
                        (RunStatus::Stopped, Some(RunStopReason::Predicate | RunStopReason::ToolOutcome { .. })) => finish_reason,
                        _ => {
                            yield stream_error_chunk();
                            return;
                        }
                    };
                    if step_open {
                        for chunk in step.close_text() {
                            state_handle.update(step.snapshot_state(message_id.clone(), step_open));
                            yield chunk;
                        }
                        step_open = false;
                        state_handle.update(step.snapshot_state(message_id.clone(), step_open));
                        yield finish_step_chunk();
                    }
                    let finish_metadata = projection
                        .message_metadata
                        .as_ref()
                        .and_then(|hook| {
                            hook(UiMessageMetadataEvent::Finish {
                                finish_reason: reason,
                                last_step: last_step_record.as_deref(),
                            })
                        });
                    let finish_chunk = UiMessageChunk::Finish {
                        finish_reason: reason.map(str::to_owned),
                        message_metadata: finish_metadata,
                    };
                    if json_size(&finish_chunk, limits.sse_event_bytes() - b"data: \n\n".len()).is_err() {
                        yield stream_error_chunk();
                        return;
                    }
                    yield finish_chunk;
                    return;
                }
                Ok(RunEvent::Model { event, .. }) => step.model_chunks(event),
                Ok(RunEvent::TextDelta { step: index, delta }) => step.canonical_text(index, delta),
                Ok(RunEvent::ToolPrepared { call, .. } | RunEvent::ToolStarted { call, .. }) => step.call_chunks(call),
                Ok(RunEvent::ToolProgress { call_id, tool_name, payload }) => step.progress(call_id, &tool_name, payload),
                Ok(RunEvent::ToolCompleted { result, .. }) => step.complete_tool(&result),
                Ok(RunEvent::ToolFailed { call_id, .. }) => step.failed_tool(call_id),
                Ok(RunEvent::ApprovalRequested { request }) => step.request_approval(request.call().clone()),
                Ok(RunEvent::ApprovalDecided { call_id, approved }) => step.decide_approval(&call_id, approved),
                Ok(RunEvent::ProvisionalOutput { attempt, value }) => Ok(vec![transient_data(
                    "provisional-output", attempt, "value", value,
                )]),
                Ok(RunEvent::RepairStarted { attempt, failure }) => Ok(vec![transient_data(
                    "repair-started", attempt, "failure", failure.to_string().into(),
                )]),
                Ok(RunEvent::OutputValidated { .. }) => {
                    step.validated = true;
                    continue;
                }
                Ok(RunEvent::StepFinished { record }) => {
                    finish_reason = Some(ui_finish_reason(record.response().termination()));
                    step_open = false;
                    let step_metadata = projection
                        .message_metadata
                        .as_ref()
                        .and_then(|hook| hook(UiMessageMetadataEvent::StepFinished { record: &record }));
                    let result = step.finish(&record).and_then(|mut chunks| {
                        if let Some(metadata) = step_metadata {
                            let metadata_chunk = UiMessageChunk::MessageMetadata {
                                message_metadata: metadata,
                            };
                            step.measure(&metadata_chunk)?;
                            chunks.push(metadata_chunk);
                        }
                        chunks.push(finish_step_chunk());
                        Ok(chunks)
                    });
                    last_step_record = Some(record);
                    result
                }
                Ok(_) => continue,
                Err(error) => {
                    yield if error.kind() == ErrorKind::Cancelled {
                        UiMessageChunk::Abort { reason: None }
                    } else {
                        format_stream_error(
                            &error,
                            projection.on_error.as_ref(),
                            limits.sse_event_bytes(),
                        )
                    };
                    return;
                }
            };
            let Ok(chunks) = chunks else {
                yield stream_error_chunk();
                return;
            };
            state_handle.update(step.snapshot_state(message_id.clone(), step_open));
            for chunk in chunks {
                yield chunk;
            }
        }
        yield stream_error_chunk();
    });
    (output, handle)
}

fn transient_data(data_type: &str, attempt: u32, field: &str, value: Value) -> UiMessageChunk {
    UiMessageChunk::Data {
        data_type: data_type.to_owned(),
        id: Some(attempt.to_string()),
        data: Value::Object(Map::from_iter([
            ("attempt".into(), attempt.into()),
            (field.into(), value),
        ])),
        transient: Some(true),
    }
}

#[derive(Clone, Copy, Default)]
struct UiProjectionFlags {
    send_reasoning: bool,
    send_sources: bool,
    send_tool_errors: bool,
}

#[derive(Default)]
struct UiStep {
    index: u32,
    limits: GatewayLimits,
    text_id: Option<String>,
    text_without_model_part: bool,
    text_mode: bool,
    send_reasoning: bool,
    send_sources: bool,
    send_tool_errors: bool,
    validated: bool,
    resumed_text_bytes: usize,
    emitted_text_bytes: usize,
    resumed_truncated: bool,
    tools: BTreeMap<String, StepTool>,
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
    local: bool,
    input_bytes: usize,
    streamed_input: String,
    approval_id: Option<String>,
    call_name: Option<String>,
    result: Option<BufferedResult>,
}

struct BufferedResult {
    source: ResultSource,
    bytes: usize,
    name: String,
    chunk: UiMessageChunk,
}

#[derive(Clone, Copy, PartialOrd, Ord, PartialEq, Eq)]
enum ResultSource {
    Model,
    Response,
    Local,
}

pub(super) struct InvalidStep;

impl UiStep {
    fn new(index: u32, limits: GatewayLimits, text_mode: bool, flags: UiProjectionFlags) -> Self {
        Self {
            index,
            limits,
            text_mode,
            send_reasoning: flags.send_reasoning,
            send_sources: flags.send_sources,
            send_tool_errors: flags.send_tool_errors,
            ..Self::default()
        }
    }

    fn from_resume(
        state: UiStreamResumeState,
        limits: GatewayLimits,
        text_mode: bool,
        flags: UiProjectionFlags,
    ) -> Result<Self, InvalidStep> {
        let mut step = Self::new(state.step_index, limits, text_mode, flags);
        step.resumed_text_bytes = state.emitted_text_bytes;
        step.emitted_text_bytes = state.emitted_text_bytes;
        step.resumed_truncated = state.truncated;
        for id in state.published_tool_calls {
            let tool = tool_entry(&mut step.tools, &id)?;
            tool.published = true;
            tool.local = true;
        }
        for id in state.published_tool_results {
            let tool = tool_entry(&mut step.tools, &id)?;
            tool.published = true;
            tool.result_published = true;
            tool.local = true;
        }
        for (index, part) in state.emitted_parts.into_iter().enumerate() {
            let observed = part.into_observed(index);
            let bytes = match &observed {
                ObservedPart::Text { text, .. } => text.len(),
                ObservedPart::Refusal(reason) => reason.as_ref().map_or(0, String::len),
                ObservedPart::Citation {
                    source_id,
                    url,
                    title,
                } => {
                    source_id.len()
                        + url.as_ref().map_or(0, String::len)
                        + title.as_ref().map_or(0, String::len)
                }
            };
            step.observe(observed, bytes)?;
        }
        Ok(step)
    }

    fn snapshot_state(&self, message_id: Option<String>, step_open: bool) -> UiStreamResumeState {
        let mut published_tool_calls = Vec::new();
        let mut published_tool_results = Vec::new();
        for (id, tool) in &self.tools {
            if tool.published {
                published_tool_calls.push(id.clone());
            }
            if tool.result_published {
                published_tool_results.push(id.clone());
            }
        }
        let emitted_parts = self
            .observed
            .iter()
            .filter_map(ResumedUiPart::from_observed)
            .collect();
        UiStreamResumeState {
            message_id,
            step_index: self.index,
            step_open,
            emitted_text_bytes: self.emitted_text_bytes,
            published_tool_calls,
            published_tool_results,
            emitted_parts,
            truncated: self.resumed_truncated,
        }
    }

    fn measure(&self, value: &(impl serde::Serialize + ?Sized)) -> Result<usize, InvalidStep> {
        json_size(value, self.limits.sse_event_bytes() - b"data: \n\n".len())
            .map_err(|_| InvalidStep)
    }

    fn canonical_text(
        &mut self,
        step: u32,
        delta: String,
    ) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        // There is one canonical text delta after OutputValidated. Model text markers may
        // refer to a failed or unvalidated candidate, so use a new part for this value.
        if self.validated {
            return Ok(text_chunks(format!("step-{step}-output"), delta, false).into());
        }
        let id = self
            .text_id
            .get_or_insert_with(|| {
                self.text_without_model_part = true;
                format!("step-{step}-text")
            })
            .clone();
        let mut chunks = Vec::new();
        if self.active_text(&id, false).is_none() {
            chunks.push(self.start_text(id.clone(), false)?);
        }
        chunks.push(self.text_delta(id, delta, false)?);
        Ok(chunks)
    }

    fn model_chunks(
        &mut self,
        event: LanguageStreamEvent,
    ) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let chunk = match event {
            LanguageStreamEvent::TextStart { id } => {
                if id.len() > MAX_PART_ID_BYTES {
                    return Err(InvalidStep);
                }
                self.text_id = Some(id);
                return Ok(Vec::new());
            }
            LanguageStreamEvent::TextEnd { id } => {
                if self.text_id.as_deref() == Some(&id) {
                    self.text_id = None;
                }
                if self.active_text(&id, false).is_none() {
                    return Ok(Vec::new());
                }
                self.end_text(id, false)?
            }
            LanguageStreamEvent::ReasoningStart { id } => {
                if !self.send_reasoning {
                    return Ok(Vec::new());
                }
                self.start_text(id, true)?
            }
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                if !self.send_reasoning {
                    return Ok(Vec::new());
                }
                self.text_delta(id, delta, true)?
            }
            LanguageStreamEvent::ReasoningEnd { id } => {
                if !self.send_reasoning {
                    return Ok(Vec::new());
                }
                self.end_text(id, true)?
            }
            LanguageStreamEvent::Refusal { reason } => {
                let id = format!("step-{}-refusal-{}", self.index, self.observed.len());
                let bytes = self.measure(&reason)?;
                self.observe(ObservedPart::Refusal(reason.clone()), bytes)?;
                return Ok(refusal_chunks(id, reason).into());
            }
            LanguageStreamEvent::Citation(citation) => {
                if !self.send_sources {
                    return Ok(Vec::new());
                }
                let chunk = citation_chunk(&citation, self.limits.sse_event_bytes())
                    .map_err(|_| InvalidStep)?;
                let bytes = self.measure(&chunk)?;
                self.observe(
                    ObservedPart::Citation {
                        source_id: citation.source_id.clone(),
                        url: citation.url.clone(),
                        title: citation.title.clone(),
                    },
                    bytes,
                )?;
                self.attach_citation_to_open_text(&citation)?;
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
                tool.local = matches!(owner, ExecutionOwner::Local);
                tool.call_name.get_or_insert_with(|| name.clone());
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
                if !tool.local {
                    tool.streamed_input.push_str(&delta);
                }
                let chunk = UiMessageChunk::ToolInputDelta {
                    tool_call_id: id,
                    input_text_delta: delta,
                };
                self.measure(&chunk)?;
                chunk
            }
            LanguageStreamEvent::ToolResult(result) => {
                self.record_result(&result, ResultSource::Model)?;
                return Ok(Vec::new());
            }
            _ => return Ok(Vec::new()),
        };
        Ok(vec![chunk])
    }

    fn call_chunks(&mut self, call: ToolCall) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let mut chunks = self.close_unmarked_text();
        self.publish_call(call, &mut chunks)?;
        Ok(chunks)
    }

    fn reserve_call(&mut self, call: &ToolCall) -> Result<&mut StepTool, InvalidStep> {
        let tool = tool_entry(&mut self.tools, call.id())?;
        let bytes = tool.input_bytes.max(call.input().encoded_json_bytes());
        charge_tool_input(tool, &mut self.tool_input_bytes, bytes)?;
        if tool
            .call_name
            .as_deref()
            .is_some_and(|name| name != call.name())
        {
            return Err(InvalidStep);
        }
        tool.call_name.get_or_insert_with(|| call.name().to_owned());
        tool.local = matches!(call.owner(), siumai_core::ExecutionOwner::Local);
        Ok(tool)
    }

    fn record_result(
        &mut self,
        result: &ToolResult,
        source: ResultSource,
    ) -> Result<(), InvalidStep> {
        let tool = tool_entry(&mut self.tools, &result.call_id)?;
        if tool.result_published
            || tool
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
        let provider_executed = match source {
            ResultSource::Local => None,
            ResultSource::Model | ResultSource::Response => Some(true),
        };
        let chunk = tool_result_chunk(
            result,
            provider_executed,
            self.send_tool_errors,
            self.limits.sse_event_bytes(),
        )
        .map_err(|_| InvalidStep)?;
        let bytes = json_size(&chunk, self.limits.sse_event_bytes() - b"data: \n\n".len())
            .map_err(|_| InvalidStep)?;
        let previous = tool.result.as_ref().map_or(0, |pending| pending.bytes);
        let mut retained = self.tool_result_bytes - previous;
        charge_bytes(&mut retained, bytes, self.limits.json_response_bytes())?;
        self.tool_result_bytes = retained;
        tool.result = Some(BufferedResult {
            source,
            bytes,
            name,
            chunk,
        });
        Ok(())
    }

    fn complete_tool(&mut self, result: &ToolResult) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        self.record_result(result, ResultSource::Local)?;
        let mut chunks = Vec::new();
        self.publish_result(&result.call_id, &mut chunks)?;
        Ok(chunks)
    }

    fn publish_result(
        &mut self,
        call_id: &str,
        chunks: &mut Vec<UiMessageChunk>,
    ) -> Result<(), InvalidStep> {
        let tool = self.tools.get_mut(call_id).ok_or(InvalidStep)?;
        if tool.published
            && tool.result.as_ref().is_some_and(|result| {
                matches!(
                    (tool.local, result.source),
                    (true, ResultSource::Local)
                        | (false, ResultSource::Model | ResultSource::Response)
                )
            })
            && let Some(result) = tool.result.take()
        {
            if tool
                .call_name
                .as_deref()
                .is_some_and(|name| name != result.name)
            {
                return Err(InvalidStep);
            }
            tool.result_published = true;
            self.tool_result_bytes -= result.bytes;
            chunks.push(result.chunk);
        }
        Ok(())
    }

    fn publish_call(
        &mut self,
        call: ToolCall,
        chunks: &mut Vec<UiMessageChunk>,
    ) -> Result<(), InvalidStep> {
        let tool = self.reserve_call(&call)?;
        if !tool.published {
            tool.published = true;
            chunks.push(tool_input_chunk(call));
        }
        Ok(())
    }

    fn progress(
        &self,
        call_id: String,
        name: &str,
        payload: Value,
    ) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let tool = self.tools.get(&call_id).ok_or(InvalidStep)?;
        if !tool.published
            || !tool.local
            || tool.result_published
            || tool.call_name.as_deref() != Some(name)
        {
            return Err(InvalidStep);
        }
        Ok(vec![UiMessageChunk::ToolOutputAvailable {
            tool_call_id: call_id,
            output: payload,
            preliminary: Some(true),
            provider_executed: None,
            provider_metadata: None,
            tool_metadata: None,
            dynamic: None,
        }])
    }

    fn failed_tool(&mut self, call_id: String) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let tool = self.tools.get_mut(&call_id).ok_or(InvalidStep)?;
        if !tool.published || tool.result_published {
            return Ok(Vec::new());
        }
        let provider_executed = (!tool.local).then_some(true);
        if let Some(result) = tool.result.take() {
            self.tool_result_bytes -= result.bytes;
        }
        tool.result_published = true;
        Ok(vec![UiMessageChunk::ToolOutputError {
            tool_call_id: call_id,
            error_text: TOOL_EXECUTION_FAILED_TEXT.to_owned(),
            provider_executed,
            provider_metadata: None,
            tool_metadata: None,
            dynamic: None,
        }])
    }

    fn request_approval(&mut self, call: ToolCall) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let call_id = call.id().to_owned();
        let mut chunks = self.call_chunks(call)?;
        let tool = self.tools.get_mut(&call_id).ok_or(InvalidStep)?;
        let approval_id = tool.approval_id.get_or_insert_with(new_approval_id).clone();
        chunks.push(approval_request(call_id, approval_id));
        Ok(chunks)
    }

    fn decide_approval(
        &mut self,
        call_id: &str,
        approved: bool,
    ) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let tool = tool_entry(&mut self.tools, call_id)?;
        let Some(approval_id) = tool.approval_id.take() else {
            // A continuation starts with an already-submitted decision. The browser has
            // the original invocation and its approval ID in the previous response.
            tool.published = true;
            tool.local = true;
            return Ok(Vec::new());
        };
        Ok(vec![UiMessageChunk::ToolApprovalResponse {
            approval_id,
            approved,
            reason: None,
            provider_executed: None,
            provider_metadata: None,
        }])
    }

    fn close_unmarked_text(&mut self) -> Vec<UiMessageChunk> {
        if self.text_without_model_part {
            self.close_text()
        } else {
            Vec::new()
        }
    }

    fn finish(&mut self, record: &StepRecord) -> Result<Vec<UiMessageChunk>, InvalidStep> {
        let content = record.response().content();
        // Reserve all local tool calls first so response-only ToolResult parts for
        // unexecuted local calls are never mistaken for provider-executed tools.
        for part in content {
            if let ContentPart::ToolCall(call) = part {
                self.reserve_call(call)?;
            }
        }
        // Local outcomes are authoritative for calls executed by the runtime.
        for result in record.tool_results() {
            self.record_result(result, ResultSource::Local)?;
        }
        for part in content {
            if let ContentPart::ToolResult(result) = part {
                self.record_result(result, ResultSource::Response)?;
            }
        }
        if self.send_sources && self.open_text_index().is_some() {
            let mut matched_citations = vec![false; self.observed.len()];
            for part in content {
                if let ContentPart::Citation(citation) = part {
                    if let Some((_, seen)) = self
                        .observed
                        .iter()
                        .zip(&mut matched_citations)
                        .find(|(obs, seen)| !**seen && obs.matches(part))
                    {
                        *seen = true;
                        continue;
                    }
                    self.attach_citation_to_open_text(citation)?;
                }
            }
        }
        let mut chunks = self.close_text();
        let mut matched = vec![false; self.observed.len()];
        let mut display_parts = self.observed.len();
        let mut observed_text = String::new();
        if self.text_mode && !self.validated {
            for part in &self.observed {
                if let ObservedPart::Text {
                    reasoning: false,
                    text,
                    ..
                } = part
                {
                    observed_text.push_str(text);
                }
            }
        }
        let mut observed_cursor = observed_text.as_str();
        let mut resumed_text_remaining = if self.text_mode && !self.validated {
            self.resumed_text_bytes
        } else {
            0
        };
        for (index, part) in content.iter().enumerate() {
            if let ContentPart::ToolCall(call) = part {
                self.publish_call(call.clone(), &mut chunks)?;
                self.publish_result(call.id(), &mut chunks)?;
                continue;
            }
            if let ContentPart::ToolResult(result) = part {
                let publish_provider = self
                    .tools
                    .get(&result.call_id)
                    .is_some_and(|tool| !tool.local && !tool.result_published);
                if publish_provider {
                    let tool = self.tools.get_mut(&result.call_id).ok_or(InvalidStep)?;
                    if !tool.published {
                        let input = if tool.streamed_input.is_empty() {
                            Value::Null
                        } else {
                            serde_json::from_str(&tool.streamed_input).unwrap_or(Value::Null)
                        };
                        let tool_name = tool
                            .call_name
                            .get_or_insert_with(|| result.name.clone())
                            .clone();
                        let input_chunk = UiMessageChunk::ToolInputAvailable {
                            tool_call_id: result.call_id.clone(),
                            tool_name,
                            input,
                            provider_executed: Some(true),
                            provider_metadata: None,
                            tool_metadata: None,
                            dynamic: None,
                            title: None,
                        };
                        let input_bytes = json_size(
                            &input_chunk,
                            self.limits.sse_event_bytes() - b"data: \n\n".len(),
                        )
                        .map_err(|_| InvalidStep)?;
                        charge_bytes(
                            &mut self.display_bytes,
                            input_bytes,
                            self.limits.json_response_bytes(),
                        )?;
                        tool.published = true;
                        chunks.push(input_chunk);
                    }
                    self.publish_result(&result.call_id, &mut chunks)?;
                }
                continue;
            }
            if let ContentPart::Text { text } = part {
                // A step record can contain raw structured candidates even when validation failed.
                // Terminal text reconciliation is safe only for ordinary text runs.
                if !self.text_mode || self.validated {
                    continue;
                }
                let text = if resumed_text_remaining >= text.len() {
                    resumed_text_remaining -= text.len();
                    continue;
                } else if resumed_text_remaining > 0 {
                    if !text.is_char_boundary(resumed_text_remaining) {
                        return Err(InvalidStep);
                    }
                    let slice = &text[resumed_text_remaining..];
                    resumed_text_remaining = 0;
                    slice
                } else {
                    text.as_str()
                };
                let missing = if observed_cursor.is_empty() {
                    text
                } else if let Some(rest) = observed_cursor.strip_prefix(text) {
                    observed_cursor = rest;
                    continue;
                } else if let Some(suffix) = text.strip_prefix(observed_cursor) {
                    observed_cursor = "";
                    suffix
                } else {
                    return Err(InvalidStep);
                };
                if missing.is_empty() {
                    continue;
                }
                let part_id = format!("step-{}-part-{index}", record.index());
                let part_citations = if self.send_sources {
                    let mut annotations = Vec::new();
                    for next_part in &content[index + 1..] {
                        match next_part {
                            ContentPart::Citation(citation) => {
                                if self.observed.iter().any(|seen| seen.matches(next_part)) {
                                    continue;
                                }
                                let value = citation_annotation_value(citation);
                                let mut candidate = annotations.clone();
                                candidate.push(value.clone());
                                let candidate_end = UiMessageChunk::TextEnd {
                                    id: part_id.clone(),
                                    citations: Some(candidate),
                                    provider_metadata: None,
                                };
                                self.measure(&candidate_end)?;
                                annotations.push(value);
                            }
                            ContentPart::Text { .. }
                            | ContentPart::ToolCall(_)
                            | ContentPart::Refusal { .. } => break,
                            _ => {}
                        }
                    }
                    (!annotations.is_empty()).then_some(annotations)
                } else {
                    None
                };
                if let Some(citations) = &part_citations {
                    let citation_bytes = self.measure(citations)?;
                    charge_bytes(
                        &mut self.display_bytes,
                        citation_bytes,
                        self.limits.json_response_bytes(),
                    )?;
                }
                let bytes = self.measure(missing)?;
                charge_bytes(
                    &mut self.display_bytes,
                    bytes,
                    self.limits.json_response_bytes(),
                )?;
                charge_bytes(&mut display_parts, 1, MAX_STEP_DISPLAY_PARTS)?;
                self.emitted_text_bytes = self.emitted_text_bytes.saturating_add(missing.len());
                chunks.extend(text_chunks_with_citations(
                    part_id,
                    missing.to_owned(),
                    false,
                    part_citations,
                ));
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
                ContentPart::Reasoning { text } => {
                    if !self.send_reasoning {
                        continue;
                    }
                    let bytes = self.measure(text)?;
                    charge_bytes(
                        &mut self.display_bytes,
                        bytes,
                        self.limits.json_response_bytes(),
                    )?;
                    text_chunks(id(), text.clone(), true).into()
                }
                ContentPart::Refusal { reason } => {
                    let bytes = self.measure(reason)?;
                    charge_bytes(
                        &mut self.display_bytes,
                        bytes,
                        self.limits.json_response_bytes(),
                    )?;
                    refusal_chunks(id(), reason.clone()).into()
                }
                ContentPart::Citation(citation) => {
                    if !self.send_sources {
                        continue;
                    }
                    let chunk = citation_chunk(citation, self.limits.sse_event_bytes())
                        .map_err(|_| InvalidStep)?;
                    let bytes = self.measure(&chunk)?;
                    charge_bytes(
                        &mut self.display_bytes,
                        bytes,
                        self.limits.json_response_bytes(),
                    )?;
                    vec![chunk]
                }
                ContentPart::Media(media) => {
                    let chunk = file_chunk(media, self.limits.sse_event_bytes())?;
                    let bytes = self.measure(&chunk)?;
                    charge_bytes(
                        &mut self.display_bytes,
                        bytes,
                        self.limits.json_response_bytes(),
                    )?;
                    vec![chunk]
                }
                _ => continue,
            };
            charge_bytes(&mut display_parts, 1, MAX_STEP_DISPLAY_PARTS)?;
            chunks.extend(added);
        }
        if self.text_mode
            && !self.validated
            && (!observed_cursor.is_empty() || resumed_text_remaining != 0)
        {
            return Err(InvalidStep);
        }
        self.resumed_text_bytes = 0;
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
            self.limits.json_response_bytes(),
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
                citations: Vec::new(),
            },
            bytes,
        )?;
        Ok(if reasoning {
            UiMessageChunk::ReasoningStart {
                id,
                provider_metadata: None,
            }
        } else {
            UiMessageChunk::TextStart {
                id,
                provider_metadata: None,
            }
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
        self.measure(&delta)?;
        charge_bytes(
            &mut self.display_bytes,
            delta.len(),
            self.limits.json_response_bytes(),
        )?;
        if let ObservedPart::Text { text, .. } = &mut self.observed[index] {
            text.push_str(&delta);
        }
        if !reasoning {
            self.emitted_text_bytes = self.emitted_text_bytes.saturating_add(delta.len());
        }
        Ok(if reasoning {
            UiMessageChunk::ReasoningDelta {
                id,
                delta,
                provider_metadata: None,
            }
        } else {
            UiMessageChunk::TextDelta {
                id,
                delta,
                provider_metadata: None,
            }
        })
    }

    fn open_text_index(&self) -> Option<usize> {
        self.observed.iter().rposition(|part| {
            matches!(
                part,
                ObservedPart::Text {
                    reasoning: false,
                    ended: false,
                    ..
                }
            )
        })
    }

    fn attach_citation_to_open_text(&mut self, citation: &Citation) -> Result<(), InvalidStep> {
        let Some(index) = self.open_text_index() else {
            return Ok(());
        };
        let value = citation_annotation_value(citation);
        let value_bytes = self.measure(&value)?;
        let candidate_end = match &self.observed[index] {
            ObservedPart::Text { id, citations, .. } => {
                let mut next = citations.clone();
                next.push(value.clone());
                UiMessageChunk::TextEnd {
                    id: id.clone(),
                    citations: Some(next),
                    provider_metadata: None,
                }
            }
            _ => return Ok(()),
        };
        self.measure(&candidate_end)?;
        charge_bytes(
            &mut self.display_bytes,
            value_bytes,
            self.limits.json_response_bytes(),
        )?;
        if let ObservedPart::Text { citations, .. } = &mut self.observed[index] {
            citations.push(value);
        }
        Ok(())
    }

    fn end_text(&mut self, id: String, reasoning: bool) -> Result<UiMessageChunk, InvalidStep> {
        let index = self.active_text(&id, reasoning).ok_or(InvalidStep)?;
        let citations = if let ObservedPart::Text {
            ended, citations, ..
        } = &mut self.observed[index]
        {
            *ended = true;
            (!citations.is_empty()).then(|| std::mem::take(citations))
        } else {
            None
        };
        Ok(text_end(id, reasoning, citations))
    }

    fn close_text(&mut self) -> Vec<UiMessageChunk> {
        self.observed
            .iter_mut()
            .filter_map(|part| match part {
                ObservedPart::Text {
                    id,
                    reasoning,
                    ended,
                    citations,
                    ..
                } if !*ended => {
                    *ended = true;
                    let citations = (!citations.is_empty()).then(|| std::mem::take(citations));
                    Some(text_end(id.clone(), *reasoning, citations))
                }
                _ => None,
            })
            .collect()
    }
}

pub(super) enum ObservedPart {
    Text {
        id: String,
        reasoning: bool,
        text: String,
        ended: bool,
        citations: Vec<Value>,
    },
    Refusal(Option<String>),
    Citation {
        source_id: String,
        url: Option<String>,
        title: Option<String>,
    },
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
                Self::Citation {
                    source_id,
                    url,
                    title,
                },
                ContentPart::Citation(citation),
            ) => {
                *source_id == citation.source_id && *url == citation.url && *title == citation.title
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

pub(super) fn file_chunk(media: &MediaPart, limit: usize) -> Result<UiMessageChunk, InvalidStep> {
    const FILE_JSON_OVERHEAD: usize = br#"{"type":"file","url":,"mediaType":}"#.len();
    let budget = limit.checked_sub(b"data: \n\n".len()).ok_or(InvalidStep)?;
    let (url, _) = encode_bounded_media_url(media, FILE_JSON_OVERHEAD, budget, limit)
        .map_err(|_| InvalidStep)?;
    Ok(UiMessageChunk::File {
        url,
        media_type: media.media_type.clone(),
        filename: media.name.clone(),
        provider_metadata: None,
    })
}

fn text_end(id: String, reasoning: bool, citations: Option<Vec<Value>>) -> UiMessageChunk {
    if reasoning {
        UiMessageChunk::ReasoningEnd {
            id,
            provider_metadata: None,
        }
    } else {
        UiMessageChunk::TextEnd {
            id,
            provider_metadata: None,
            citations,
        }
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
        approval_descriptor: None,
        input_schema_input: None,
        is_automatic: None,
        signature: None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use siumai_core::{ExecutionOwner, ProviderId, ToolOutcome};

    use super::*;

    #[test]
    fn run_pairs_early_and_terminal_only_results_after_input_publication() {
        let mut step = UiStep::new(
            0,
            GatewayLimits::default(),
            true,
            UiProjectionFlags {
                send_reasoning: true,
                send_sources: true,
                send_tool_errors: false,
            },
        );
        let result = |id: &str, value: &str| ToolResult {
            call_id: id.into(),
            name: "lookup".into(),
            outcome: ToolOutcome::Success {
                value: json!(value),
            },
        };
        for (id, value, source) in [
            ("early", "stale", ResultSource::Model),
            ("early", "early-result", ResultSource::Model),
            ("terminal", "replaced-by-terminal", ResultSource::Model),
            ("terminal", "terminal-result", ResultSource::Response),
        ] {
            assert!(step.record_result(&result(id, value), source).is_ok());
        }

        let mut chunks = Vec::new();
        for id in ["early", "terminal"] {
            assert!(step.publish_result(id, &mut chunks).is_ok());
        }
        assert!(chunks.is_empty());

        for id in ["early", "terminal"] {
            chunks.extend(
                step.model_chunks(LanguageStreamEvent::ToolInputStart {
                    id: id.into(),
                    name: "lookup".into(),
                    owner: ExecutionOwner::Provider {
                        provider: ProviderId::new("fixture").unwrap(),
                    },
                })
                .unwrap_or_else(|_| panic!("valid provider input")),
            );
            let tool = step.tools.get_mut(id).unwrap();
            tool.published = true;
            tool.call_name = Some("lookup".into());
            assert!(step.publish_result(id, &mut chunks).is_ok());
        }

        assert_eq!(
            serde_json::to_value(chunks).unwrap(),
            json!([
                {"type":"tool-input-start", "toolCallId":"early", "toolName":"lookup", "providerExecuted":true},
                {"type":"tool-output-available", "toolCallId":"early", "output":"early-result", "providerExecuted":true},
                {"type":"tool-input-start", "toolCallId":"terminal", "toolName":"lookup", "providerExecuted":true},
                {"type":"tool-output-available", "toolCallId":"terminal", "output":"terminal-result", "providerExecuted":true},
            ])
        );
    }
}
