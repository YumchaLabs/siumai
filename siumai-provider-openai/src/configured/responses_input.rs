//! Ordered HTTP continuation input for OpenAI Responses.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use serde_json::Value;
use siumai_core::{
    Error, LanguageRequest, Message, MessageRole, ModelId, ProviderInstanceId, ProviderScope,
};
use siumai_protocol_openai::responses::{
    OutputItem, ResponseWire, ResponsesContinuationItem, ResponsesInputInsertion,
    validate_native_output,
};

pub use siumai_protocol_openai::responses::{
    ResponsesCacheBreakpoint as OpenAiVideoCacheBreakpoint,
    ResponsesClientVideoOutput as OpenAiClientVideoOutput, ResponsesVideoAudio as OpenAiVideoAudio,
    ResponsesVideoCrop as OpenAiVideoCrop, ResponsesVideoFrame as OpenAiVideoFrame,
    ResponsesVideoFrameOptions as OpenAiVideoFrameOptions,
    ResponsesVideoFrameSize as OpenAiVideoFrameSize, ResponsesVideoItem as OpenAiVideoItem,
    ResponsesVideoMedia as OpenAiVideoMedia, ResponsesVideoMetadata as OpenAiVideoMetadata,
    ResponsesVideoMetadataCall as OpenAiVideoMetadataCall,
    ResponsesVideoMetadataCallOutput as OpenAiVideoMetadataCallOutput,
    ResponsesVideoModality as OpenAiVideoModality, ResponsesVideoReadCall as OpenAiVideoReadCall,
    ResponsesVideoReadCallOutput as OpenAiVideoReadCallOutput,
    ResponsesVideoResult as OpenAiVideoResult,
};

use super::tools::OpenAiVideoReadExecution;

#[derive(Clone)]
pub(super) struct ResponsesReplayOrigin {
    pub(super) scope: Arc<ProviderScope>,
    pub(super) instance: ProviderInstanceId,
    pub(super) model: ModelId,
    pub(super) request_store: Option<bool>,
}

/// One immutable, scope-bound batch of native output items in provider order.
/// Obtain it from a native result or terminal stream frame, or retrieve it from OpenAI.
#[derive(Clone)]
pub struct OpenAiResponsesOutputBatch {
    response: Arc<ResponseWire>,
    origin: ResponsesReplayOrigin,
}

impl OpenAiResponsesOutputBatch {
    pub(super) fn new(
        response: Arc<ResponseWire>,
        origin: ResponsesReplayOrigin,
    ) -> Result<Self, Error> {
        validate_native_output(&response)?;
        Ok(Self { response, origin })
    }

    pub fn response_id(&self) -> &str {
        &self.response.id
    }

    /// The request model for generated batches or the response model for retrieved batches.
    pub fn model(&self) -> &str {
        self.origin.model.as_str()
    }

    pub fn scope(&self) -> &ProviderScope {
        &self.origin.scope
    }

    pub fn video_items(&self) -> impl Iterator<Item = &OpenAiVideoItem> {
        self.response.video_items()
    }

    pub fn items(&self) -> &[OutputItem] {
        &self.response.output
    }

    fn is_unstored(&self) -> bool {
        self.origin.request_store == Some(false)
            || self.response.extra.get("store").and_then(Value::as_bool) == Some(false)
    }

    fn validate_target(
        &self,
        scope: &ProviderScope,
        instance: &ProviderInstanceId,
        model: &ModelId,
    ) -> Result<(), Error> {
        if !self.scope().shares_replay_domain(scope)
            || (self
                .scope()
                .replay_domain()
                .and_then(|domain| domain.caller_scope())
                .is_none()
                && &self.origin.instance != instance)
        {
            return Err(Error::invalid_input(
                "OpenAI native response history belongs to a different replay scope",
            ));
        }
        if self.model() != model.as_str() {
            return Err(Error::invalid_input(
                "OpenAI native response history belongs to a different model",
            ));
        }
        Ok(())
    }

    fn pending_client_video_calls(&self) -> Vec<&OutputItem> {
        let completed: BTreeSet<_> = self
            .video_items()
            .filter_map(|item| match item {
                OpenAiVideoItem::MetadataOutput(output) => {
                    Some(("video_metadata_call", output.call_id.as_str()))
                }
                OpenAiVideoItem::ReadOutput(output) => {
                    Some(("video_read_call", output.call_id.as_str()))
                }
                _ => None,
            })
            .collect();
        self.items()
            .iter()
            .filter(|item| {
                let execution = match item.video_item() {
                    Some(OpenAiVideoItem::MetadataCall(call)) => call.execution,
                    Some(OpenAiVideoItem::ReadCall(call)) => call.execution,
                    _ => return false,
                };
                execution == OpenAiVideoReadExecution::Client
                    && item
                        .call_id()
                        .is_some_and(|id| !completed.contains(&(item.kind(), id)))
            })
            .collect()
    }
}

impl fmt::Debug for OpenAiResponsesOutputBatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiResponsesOutputBatch")
            .field("item_count", &self.items().len())
            .finish_non_exhaustive()
    }
}

/// Canonical messages and native Responses entries in their exact submission order.
///
/// Start with a [`LanguageRequest`] to keep its generation settings and tool definitions.
/// For stateless HTTP, append each prior native output batch and the new input in order.
/// Use [`Self::from_previous_response`] for stored continuation with matched call identities.
#[derive(Clone)]
pub struct OpenAiResponsesInput {
    pub(super) request: LanguageRequest,
    pub(super) history: ResponsesInputHistory,
}

#[derive(Clone, Default)]
pub(super) struct ResponsesInputHistory {
    previous: Option<OpenAiResponsesOutputBatch>,
    entries: Vec<OrderedEntry>,
}

#[derive(Clone)]
struct OrderedEntry {
    before_message: usize,
    item: Entry,
}

#[derive(Clone)]
enum Entry {
    Output(OpenAiResponsesOutputBatch),
    Video(OpenAiClientVideoOutput),
    RenewPersistentReasoning,
}

impl Default for OpenAiResponsesInput {
    fn default() -> Self {
        Self::from(LanguageRequest::new(Vec::new()))
    }
}

impl From<LanguageRequest> for OpenAiResponsesInput {
    fn from(request: LanguageRequest) -> Self {
        Self {
            request,
            history: ResponsesInputHistory::default(),
        }
    }
}

impl fmt::Debug for OpenAiResponsesInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiResponsesInput")
            .field("message_count", &self.request.messages.len())
            .field("native_entry_count", &self.history.entries.len())
            .field("stored_continuation", &self.history.previous.is_some())
            .finish_non_exhaustive()
    }
}

impl OpenAiResponsesInput {
    /// Start an empty native input sequence.
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind a stored turn as `previous_response_id` without replaying its output in `input`.
    pub fn from_previous_response(batch: OpenAiResponsesOutputBatch) -> Self {
        Self::new().with_previous_response(batch)
    }

    /// Bind a stored turn while retaining this input's generation settings and new messages.
    pub fn with_previous_response(mut self, batch: OpenAiResponsesOutputBatch) -> Self {
        self.history.previous = Some(batch);
        self
    }

    /// Append a canonical message, including its provider content annotations.
    pub fn with_message(mut self, message: Message) -> Self {
        self.request.messages.push(message);
        self
    }

    /// Append a complete prior output batch to inline history.
    /// Submission requires the original media URLs of any video read results in the batch.
    pub fn with_output(self, batch: OpenAiResponsesOutputBatch) -> Self {
        self.with_entry(Entry::Output(batch))
    }

    /// Append the result of a completed client video call.
    pub fn with_video_output(self, output: OpenAiClientVideoOutput) -> Self {
        self.with_entry(Entry::Video(output))
    }

    /// Append a beta Persistent Reasoning deadline renewal for the current turn.
    ///
    /// Supply Persistent Reasoning options and a stored or inline prior turn. Append one
    /// renewal after the results of all pending function, custom, and client video calls.
    pub fn with_reasoning_renewal(self) -> Self {
        self.with_entry(Entry::RenewPersistentReasoning)
    }

    fn with_entry(mut self, item: Entry) -> Self {
        self.history.entries.push(OrderedEntry {
            before_message: self.request.messages.len(),
            item,
        });
        self
    }
}

impl ResponsesInputHistory {
    pub(super) fn previous_output(&self) -> Option<&[OutputItem]> {
        self.previous
            .as_ref()
            .map(OpenAiResponsesOutputBatch::items)
    }

    pub(super) fn previous_video_execution(
        &self,
    ) -> Result<Option<OpenAiVideoReadExecution>, Error> {
        let mut executions = self
            .previous_output()
            .into_iter()
            .flatten()
            .filter_map(|item| item.video_item().map(OpenAiVideoItem::execution));
        let execution = executions.next();
        if executions.any(|mode| Some(mode) != execution) {
            return Err(Error::invalid_input(
                "OpenAI stored video history contains conflicting execution modes",
            ));
        }
        Ok(execution)
    }

    pub(super) fn prepare<'a>(
        &'a self,
        scope: &ProviderScope,
        instance: &ProviderInstanceId,
        model: &ModelId,
        messages: &[Message],
        options: &mut BTreeMap<String, Value>,
    ) -> Result<Vec<ResponsesInputInsertion<'a>>, Error> {
        let mut pending = None;
        if let Some(previous) = &self.previous {
            previous.validate_target(scope, instance, model)?;
            if previous.is_unstored() {
                return Err(Error::invalid_input(
                    "an unstored OpenAI turn requires inline native output, not previous_response_id",
                ));
            }
            if options
                .get("previous_response_id")
                .is_some_and(|id| !id.is_null() && id.as_str() != Some(previous.response_id()))
                || options
                    .get("conversation")
                    .is_some_and(|value| !value.is_null())
            {
                return Err(Error::invalid_input(
                    "OpenAI stored continuation conflicts with previous_response_id or conversation options",
                ));
            }
            options.insert(
                "previous_response_id".into(),
                Value::from(previous.response_id()),
            );
            pending = Some(previous.pending_client_video_calls().into_iter());
        }

        let uses_stored_history = options
            .get("previous_response_id")
            .is_some_and(|value| !value.is_null());
        let uses_conversation = options
            .get("conversation")
            .is_some_and(|value| !value.is_null());
        let mut response_ids = BTreeSet::new();
        let mut answered = BTreeSet::new();
        let mut insertions = Vec::with_capacity(self.entries.len());
        let mut previous_message_index = 0;
        for entry in &self.entries {
            if pending.as_ref().is_some_and(|calls| calls.len() != 0)
                && messages[previous_message_index..entry.before_message]
                    .iter()
                    .any(|message| message.role() != MessageRole::Tool)
            {
                return Err(Error::invalid_input(
                    "OpenAI video results must precede the next message",
                ));
            }
            previous_message_index = entry.before_message;
            let item = match &entry.item {
                Entry::Output(batch) => {
                    if uses_stored_history || uses_conversation {
                        return Err(Error::invalid_input(
                            "OpenAI inline output batches cannot be combined with previous_response_id or conversation",
                        ));
                    }
                    batch.validate_target(scope, instance, model)?;
                    if pending.as_ref().is_some_and(|calls| calls.len() != 0) {
                        return Err(Error::invalid_input(
                            "OpenAI video results must follow their output batch before the next batch",
                        ));
                    }
                    if !response_ids.insert(batch.response_id()) {
                        return Err(Error::invalid_input(
                            "OpenAI inline history contains duplicate native item or call identities",
                        ));
                    }
                    pending = Some(batch.pending_client_video_calls().into_iter());
                    ResponsesContinuationItem::Output(batch.items())
                }
                Entry::Video(output) => {
                    if !answered.insert((output.call_kind(), output.call_id())) {
                        return Err(Error::invalid_input(
                            "OpenAI native input answered a video call more than once",
                        ));
                    }
                    if let Some(pending) = &mut pending {
                        if !pending
                            .next()
                            .and_then(OutputItem::video_item)
                            .is_some_and(|item| output.matches_call(item))
                        {
                            return Err(Error::invalid_input(
                                "OpenAI video results must match the original calls in provider output order",
                            ));
                        }
                    } else {
                        return Err(Error::invalid_input(
                            "OpenAI client video results require a stored or inline native output batch that requested them",
                        ));
                    }
                    ResponsesContinuationItem::ClientVideo(output)
                }
                Entry::RenewPersistentReasoning => {
                    if pending.as_ref().is_some_and(|calls| calls.len() != 0) {
                        return Err(Error::invalid_input(
                            "OpenAI video results must precede a reasoning deadline renewal",
                        ));
                    }
                    ResponsesContinuationItem::RenewPersistentReasoning
                }
            };
            insertions.push(ResponsesInputInsertion {
                before_message: entry.before_message,
                item,
            });
        }
        if pending.is_some_and(|calls| calls.len() != 0) {
            return Err(Error::invalid_input(
                "OpenAI native input is missing results for pending client video calls",
            ));
        }
        Ok(insertions)
    }
}
