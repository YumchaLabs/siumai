use std::collections::BTreeSet;
use std::pin::Pin;

use futures::{Stream, StreamExt};
use siumai_core::{ContentPart, LanguageStreamEvent};
use siumai_runtime::{RunEvent, RunStream, RunTerminal, SuspensionReason};

use super::{
    UiMessageChunk, UiStreamOptions, citation_chunk, refusal_chunks, stream_error_chunk,
    text_chunks, tool_input_chunk, tool_input_start_chunk, tool_result_chunk, ui_finish_reason,
};

const MAX_STEP_TOOL_INPUTS: usize = 256;

/// Project a runtime tool run into UI Message Stream Protocol v1 chunks.
///
/// A suspension awaiting approval publishes one request per pending call. The
/// approval ID is the runtime tool call ID. Hosts associate it with the pending
/// run and verify the actor before acting on a submitted decision.
/// The projection does not authorize tools or resume a suspended run.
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
        let mut refusal_seq = 0;
        while let Some(event) = stream.next().await {
            match event {
                RunEvent::StepStarted { .. } => {
                    if step_open {
                        yield UiMessageChunk::FinishStep;
                    }
                    step_open = true;
                    step = UiStep::default();
                    yield UiMessageChunk::StartStep;
                }
                RunEvent::ToolPrepared { call, .. } => {
                    // Publish the frozen call from the completed model step. Its input
                    // is the one the runtime presents to the trusted approval policy.
                    if !step.tools.contains(call.id()) {
                        if step.tools.len() >= MAX_STEP_TOOL_INPUTS {
                            yield stream_error_chunk();
                            return;
                        }
                        step.tools.insert(call.id().to_owned());
                        yield tool_input_chunk(call);
                    }
                }
                RunEvent::Model { event: LanguageStreamEvent::Refusal { reason }, .. } => {
                    step.refusal = true;
                    let id = format!("refusal-{refusal_seq}");
                    refusal_seq += 1;
                    for chunk in refusal_chunks(id, reason) {
                        yield chunk;
                    }
                }
                RunEvent::Model { event: LanguageStreamEvent::ToolResult(result), .. }
                | RunEvent::ToolCompleted { result, .. } => {
                    if step.tools.contains(&result.call_id) {
                        yield tool_result_chunk(result);
                    }
                }
                RunEvent::Model { event, .. } => {
                    if let Some(chunk) = step.model_chunk(event) {
                        yield chunk;
                    }
                }
                RunEvent::StepFinished { record } => {
                    for (index, part) in record.response().content().iter().enumerate() {
                        let id = || format!("step-{}-part-{index}", record.index());
                        match part {
                            ContentPart::Text { text } if !step.text => {
                                for chunk in text_chunks(id(), text.clone(), false) {
                                    yield chunk;
                                }
                            }
                            ContentPart::Reasoning { text } if !step.reasoning => {
                                for chunk in text_chunks(id(), text.clone(), true) {
                                    yield chunk;
                                }
                            }
                            ContentPart::Refusal { reason } if !step.refusal => {
                                for chunk in refusal_chunks(id(), reason.clone()) {
                                    yield chunk;
                                }
                            }
                            ContentPart::ToolCall(call) if !step.tools.contains(call.id()) => {
                                if step.tools.len() >= MAX_STEP_TOOL_INPUTS {
                                    yield stream_error_chunk();
                                    return;
                                }
                                step.tools.insert(call.id().to_owned());
                                yield tool_input_chunk(call.clone());
                                if let Some(result) = record.tool_results().iter().find(|r| r.call_id == call.id()) {
                                    yield tool_result_chunk(result.clone());
                                }
                            }
                            _ => {}
                        }
                    }
                    // Await the next step or terminal so any approval requests belong to this step.
                }
                RunEvent::Terminal(terminal) => {
                    let finish_reason = match terminal {
                        RunTerminal::Completed { report } | RunTerminal::Stopped { report, .. } => {
                            report.final_response().map(|response| ui_finish_reason(response.termination()))
                        }
                        RunTerminal::Suspended { reason: SuspensionReason::AwaitingApproval { call_ids }, .. } => {
                            if !call_ids.iter().all(|id| step.tools.contains(id)) {
                                yield stream_error_chunk();
                                return;
                            }
                            for tool_call_id in call_ids {
                                yield UiMessageChunk::ToolApprovalRequest {
                                    approval_id: tool_call_id.clone(),
                                    tool_call_id,
                                    reason: None,
                                };
                            }
                            Some("tool-calls")
                        }
                        RunTerminal::Suspended { reason: SuspensionReason::AwaitingProvider { .. }, .. } => {
                            Some("tool-calls")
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
                _ => {}
            }
        }
        yield stream_error_chunk();
    })
}

#[derive(Default)]
struct UiStep {
    tools: BTreeSet<String>,
    text: bool,
    reasoning: bool,
    refusal: bool,
}

impl UiStep {
    fn model_chunk(&mut self, event: LanguageStreamEvent) -> Option<UiMessageChunk> {
        Some(match event {
            LanguageStreamEvent::TextStart { id } => {
                self.text = true;
                UiMessageChunk::TextStart { id }
            }
            LanguageStreamEvent::TextDelta { id, delta } => {
                self.text = true;
                UiMessageChunk::TextDelta { id, delta }
            }
            LanguageStreamEvent::TextEnd { id } => UiMessageChunk::TextEnd { id },
            LanguageStreamEvent::ReasoningStart { id } => {
                self.reasoning = true;
                UiMessageChunk::ReasoningStart { id }
            }
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                self.reasoning = true;
                UiMessageChunk::ReasoningDelta { id, delta }
            }
            LanguageStreamEvent::ReasoningEnd { id } => UiMessageChunk::ReasoningEnd { id },
            LanguageStreamEvent::ToolInputStart { id, name, owner } => {
                tool_input_start_chunk(id, name, &owner)
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => UiMessageChunk::ToolInputDelta {
                tool_call_id: id,
                input_text_delta: delta,
            },
            LanguageStreamEvent::Citation(citation) => return citation_chunk(citation),
            _ => return None,
        })
    }
}
