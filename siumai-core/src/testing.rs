//! Deterministic, network-free models for tests. Cloning a mock shares its
//! scripted turns and call history. Each history retains up to 1,024 requests
//! and 4 MiB of JSON-encoded request data by default. The call count includes
//! all attempts, including requests that were too large to record or evicted.
//!
//! ```
//! use siumai_core::{CallOptions, LanguageModel, LanguageRequest, Message};
//! use siumai_core::testing::MockLanguageModel;
//!
//! # async fn example() -> Result<(), siumai_core::Error> {
//! let mock = MockLanguageModel::new().with_text("ready");
//! let model = mock.clone();
//! let request = LanguageRequest::new(vec![Message::user("status")]);
//! let response = model.generate(request.clone(), CallOptions::default()).await?;
//! assert_eq!(response.output_text().as_deref(), Some("ready"));
//! assert_eq!(mock.recorded_requests(), vec![request]);
//! # Ok(())
//! # }
//! ```

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt, stream};
use serde::Serialize;
use serde_json::Value;

use crate::json_budget::encoded_size;
use crate::stream::{established_stream, replay_response_events};
use crate::{
    CallOptions, ContentPart, EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse,
    Error, ErrorKind, ImageArtifact, ImageLimits, ImageModel, ImageRequest, ImageResponse,
    LanguageCompletionReason, LanguageModel, LanguageRequest, LanguageResponse, LanguageStream,
    LanguageStreamEvent, MediaData, MessageRole, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelListPage, ModelListRequest, Provider, ProviderId, RemoteModelCatalog, RemoteModelInfo,
    RerankLimits, RerankModel, RerankRequest, RerankResponse, RerankResult, RouteId, SpeechLimits,
    SpeechModel, SpeechRequest, SpeechResponse, StreamTerminal, StructuredOutputSchemaRules,
    ToolCall, TranscriptionLimits, TranscriptionModel, TranscriptionRequest, TranscriptionResponse,
    Usage,
};

const MAX_RECORDED_CALLS: usize = 1_024;
const DEFAULT_RECORDING_BYTE_LIMIT: usize = 4 * 1024 * 1024;

struct Script<Call, Turn> {
    turns: VecDeque<Turn>,
    calls: VecDeque<(Call, usize)>,
    call_count: usize,
    recording_byte_limit: usize,
    recorded_bytes: usize,
}

impl<Call, Turn> Default for Script<Call, Turn> {
    fn default() -> Self {
        Self {
            turns: VecDeque::new(),
            calls: VecDeque::new(),
            call_count: 0,
            recording_byte_limit: DEFAULT_RECORDING_BYTE_LIMIT,
            recorded_bytes: 0,
        }
    }
}

impl<Call, Turn> Script<Call, Turn> {
    fn record(&mut self, request: &impl Serialize, make_call: impl FnOnce() -> Call) {
        self.record_with_overhead(request, 0, make_call);
    }

    fn record_with_overhead(
        &mut self,
        request: &impl Serialize,
        extra_bytes: usize,
        make_call: impl FnOnce() -> Call,
    ) {
        self.call_count = self.call_count.saturating_add(1);
        let Some(remaining) = self.recording_byte_limit.checked_sub(extra_bytes) else {
            return;
        };
        let Some(request_bytes) = encoded_size(request, remaining) else {
            return;
        };
        let bytes = request_bytes + extra_bytes;
        while self.calls.len() >= MAX_RECORDED_CALLS
            || self.recorded_bytes > self.recording_byte_limit - bytes
        {
            self.evict_oldest();
        }
        self.calls.push_back((make_call(), bytes));
        self.recorded_bytes += bytes;
    }

    fn set_recording_byte_limit(&mut self, maximum: usize) {
        self.recording_byte_limit = maximum;
        while self.recorded_bytes > maximum {
            self.evict_oldest();
        }
    }

    fn evict_oldest(&mut self) {
        if let Some((_, bytes)) = self.calls.pop_front() {
            self.recorded_bytes -= bytes;
        }
    }

    fn recorded_calls(&self) -> impl Iterator<Item = &Call> {
        self.calls.iter().map(|(call, _)| call)
    }

    fn reset_recordings(&mut self) {
        self.calls.clear();
        self.recorded_bytes = 0;
        self.call_count = 0;
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn ensure_active(options: &CallOptions) -> Result<(), Error> {
    if options.cancellation().is_cancelled() {
        return Err(Error::cancelled("mock model call cancelled"));
    }
    if options
        .deadline()
        .is_some_and(|deadline| Instant::now() >= deadline)
    {
        return Err(Error::new(
            ErrorKind::Timeout,
            "mock model call deadline elapsed",
        ));
    }
    Ok(())
}

fn mock_descriptor(family: ModelFamily) -> Arc<ModelDescriptor> {
    Arc::new(ModelDescriptor::new(
        ProviderId::new("mock").expect("the mock provider ID is valid"),
        ModelId::new("mock-model").expect("the mock model ID is valid"),
        family,
    ))
}

/// One recorded language call. Request contents are available for explicit
/// assertions and are redacted in `Debug`.
#[derive(Clone)]
pub struct RecordedCall {
    pub request: LanguageRequest,
    pub tools_disabled: bool,
    pub is_stream: bool,
    /// Whether the caller supplied an absolute deadline or a relative timeout.
    pub has_deadline: bool,
}

impl fmt::Debug for RecordedCall {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RecordedCall")
            .field("tools_disabled", &self.tools_disabled)
            .field("is_stream", &self.is_stream)
            .field("has_deadline", &self.has_deadline)
            .finish_non_exhaustive()
    }
}

type Handler =
    dyn Fn(&LanguageRequest, &CallOptions) -> Result<LanguageResponse, Error> + Send + Sync;

#[derive(Default)]
struct LanguageScript {
    steps: Script<(RecordedCall, CallOptions), LanguageTurn>,
    tool_call_count: usize,
}

enum LanguageTurn {
    Completion(Vec<ContentPart>, LanguageCompletionReason),
    Response(Box<LanguageResponse>),
    Chunks(Vec<String>),
    StreamEvents(Vec<Result<LanguageStreamEvent, Error>>),
    StreamError { chunks: Vec<String>, error: Error },
    Error(Error),
}

enum LanguageTurnOutput {
    Response(Box<LanguageResponse>, Option<Vec<String>>),
    Stream(LanguageStream),
}

/// A FIFO-scripted language model with a shared call log and an optional
/// fallback handler. Both call modes consume from the same script.
///
/// Scripted responses are kept verbatim so tests can exercise callers' handling
/// of unexpected provider output. Tool suppression is advertised by default
/// and the incoming suppression flag is recorded independently of the script.
#[derive(Clone)]
pub struct MockLanguageModel {
    descriptor: Arc<ModelDescriptor>,
    route_id: Option<RouteId>,
    structured_output_schema_rules: StructuredOutputSchemaRules,
    invalid_provider: bool,
    invalid_model: bool,
    supports_tool_suppression: bool,
    reject_generate: bool,
    script: Arc<Mutex<LanguageScript>>,
    handler: Option<Arc<Handler>>,
}

impl MockLanguageModel {
    /// Create an empty mock with provider `mock` and model `mock-model`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the provider identity and its technical scope. An invalid ID
    /// produces an `InvalidInput` error when the mock is called.
    pub fn with_provider_id(mut self, id: impl ToString) -> Self {
        let provider = ProviderId::new(id.to_string());
        self.invalid_provider = provider.is_err();
        if let Ok(provider) = provider {
            self.descriptor = Arc::new(ModelDescriptor::new(
                provider,
                self.descriptor.model().clone(),
                ModelFamily::Language,
            ));
        }
        self
    }

    /// Replace the model identity within the current scope. An invalid ID
    /// produces an `InvalidInput` error when the mock is called.
    pub fn with_model_id(mut self, id: impl ToString) -> Self {
        let model = ModelId::new(id.to_string());
        self.invalid_model = model.is_err();
        if let Ok(model) = model {
            self.descriptor = Arc::new(ModelDescriptor::from_scope(
                self.descriptor.scope().clone(),
                model,
                ModelFamily::Language,
                self.descriptor.instance_id().clone(),
            ));
        }
        self
    }

    /// Set the full language descriptor, including its configured instance.
    pub fn with_descriptor(mut self, descriptor: ModelDescriptor) -> Self {
        self.descriptor = Arc::new(descriptor);
        self.invalid_provider = false;
        self.invalid_model = false;
        self
    }

    /// Attach an explicit route identity reported by `Model::route_id`.
    pub fn with_route_id(mut self, route_id: RouteId) -> Self {
        self.route_id = Some(route_id);
        self
    }

    /// Override the structured-output schema rules advertised by this mock model.
    pub fn with_structured_output_schema_rules(
        mut self,
        rules: StructuredOutputSchemaRules,
    ) -> Self {
        self.structured_output_schema_rules = rules;
        self
    }

    /// Control whether this mock advertises [`LanguageModel::supports_tool_suppression`].
    pub fn with_tool_suppression(mut self, enabled: bool) -> Self {
        self.supports_tool_suppression = enabled;
        self
    }

    /// Reject non-streaming `generate` calls while still recording attempts.
    pub fn stream_only(mut self) -> Self {
        self.reject_generate = true;
        self
    }

    /// Script a completed turn returning plain assistant `text`.
    pub fn with_text(self, text: impl Into<String>) -> Self {
        self.with_completion(
            vec![ContentPart::text(text)],
            LanguageCompletionReason::Stop,
        )
    }

    /// Script a completed turn whose streaming deltas follow the explicit `chunks` sequence.
    pub fn with_chunks(self, chunks: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.with_turn(LanguageTurn::Chunks(
            chunks.into_iter().map(Into::into).collect(),
        ))
    }

    /// Script a completed turn emitting both reasoning text and final assistant text.
    pub fn with_reasoning(self, reasoning: impl Into<String>, text: impl Into<String>) -> Self {
        self.with_completion(
            vec![
                ContentPart::Reasoning {
                    text: reasoning.into(),
                },
                ContentPart::text(text),
            ],
            LanguageCompletionReason::Stop,
        )
    }

    /// Append a local tool call with the next sequential `mock-call-N` ID.
    pub fn with_tool_call(self, name: impl Into<String>, args: Value) -> Self {
        let name = name.into();
        {
            let mut script = lock(&self.script);
            script.tool_call_count = script.tool_call_count.saturating_add(1);
            let id = format!("mock-call-{}", script.tool_call_count);
            script
                .steps
                .turns
                .push_back(local_tool_turn(id, name, args));
        }
        self
    }

    /// Append a local tool call with an explicit caller-supplied call `id`.
    pub fn with_tool_call_id(
        self,
        id: impl Into<String>,
        name: impl Into<String>,
        args: Value,
    ) -> Self {
        self.with_turn(local_tool_turn(id, name, args))
    }

    /// Script a turn emitting multiple explicit [`ToolCall`] entries.
    pub fn with_tool_calls(self, calls: Vec<ToolCall>) -> Self {
        self.with_completion(
            calls.into_iter().map(ContentPart::ToolCall).collect(),
            LanguageCompletionReason::ToolCalls,
        )
    }

    /// Script a completed turn returning serialized JSON text for structured-output tests.
    pub fn with_json(self, value: Value) -> Self {
        self.with_text(value.to_string())
    }

    /// Script a refusal turn with an optional refusal reason.
    pub fn with_refusal(self, reason: Option<String>) -> Self {
        self.with_completion(
            vec![ContentPart::Refusal { reason }],
            LanguageCompletionReason::Refusal,
        )
    }

    /// Script an explicit pre-built [`LanguageResponse`].
    pub fn with_response(self, response: LanguageResponse) -> Self {
        self.with_turn(LanguageTurn::Response(Box::new(response)))
    }

    /// Append raw events. A generate call drains the same canonical stream and
    /// returns its terminal response or its error with bounded partial output.
    pub fn with_stream_events(self, events: Vec<Result<LanguageStreamEvent, Error>>) -> Self {
        self.with_turn(LanguageTurn::StreamEvents(events))
    }

    /// Script an immediate outer call error before stream establishment.
    pub fn with_error(self, error: Error) -> Self {
        self.with_turn(LanguageTurn::Error(error))
    }

    /// Yield the supplied text deltas before reporting an established-call
    /// error. A cancellation error produces the canonical cancelled terminal.
    pub fn with_stream_error(
        self,
        partial_chunks: impl IntoIterator<Item = impl Into<String>>,
        error: Error,
    ) -> Self {
        self.with_turn(LanguageTurn::StreamError {
            chunks: partial_chunks.into_iter().map(Into::into).collect(),
            error,
        })
    }

    /// Handle calls made after the script runs out. The handler runs outside
    /// the recording lock and receives the original request and options.
    pub fn with_handler(
        mut self,
        handler: impl Fn(&LanguageRequest, &CallOptions) -> Result<LanguageResponse, Error>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.handler = Some(Arc::new(handler));
        self
    }

    /// Echo the concatenated text parts of the most recent user message.
    pub fn echo() -> Self {
        Self::new().with_handler(|request, _| {
            let text = request
                .messages
                .iter()
                .rfind(|message| message.role() == MessageRole::User)
                .into_iter()
                .flat_map(|message| message.content())
                .filter_map(|part| match part.content() {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<String>();
            mock_completion(
                vec![ContentPart::text(text)],
                LanguageCompletionReason::Stop,
            )
        })
    }

    /// Return the total number of calls received across all clones of this mock.
    pub fn call_count(&self) -> usize {
        lock(&self.script).steps.call_count
    }

    /// Set the retained request byte budget across clones. Zero disables recording.
    pub fn with_recording_byte_limit(self, maximum: usize) -> Self {
        lock(&self.script).steps.set_recording_byte_limit(maximum);
        self
    }

    /// Return all retained [`RecordedCall`] snapshots in invocation order.
    pub fn recorded_calls(&self) -> Vec<RecordedCall> {
        lock(&self.script)
            .steps
            .recorded_calls()
            .map(|(call, _)| call.clone())
            .collect()
    }

    /// Return all retained [`LanguageRequest`] payloads in invocation order.
    pub fn recorded_requests(&self) -> Vec<LanguageRequest> {
        lock(&self.script)
            .steps
            .recorded_calls()
            .map(|(call, _)| call.request.clone())
            .collect()
    }

    /// Return all retained [`CallOptions`] values in invocation order.
    pub fn recorded_options(&self) -> Vec<CallOptions> {
        lock(&self.script)
            .steps
            .recorded_calls()
            .map(|(_, options)| options.clone())
            .collect()
    }

    /// Return the most recently recorded [`LanguageRequest`], if any.
    pub fn last_request(&self) -> Option<LanguageRequest> {
        lock(&self.script)
            .steps
            .calls
            .back()
            .map(|((call, _), _)| call.request.clone())
    }

    /// Return the recorded `tools_disabled` flag for each retained invocation.
    pub fn recorded_tools_disabled(&self) -> Vec<bool> {
        lock(&self.script)
            .steps
            .recorded_calls()
            .map(|(call, _)| call.tools_disabled)
            .collect()
    }

    /// Return the number of scripted turns still queued on this mock.
    pub fn remaining_turns(&self) -> usize {
        lock(&self.script).steps.turns.len()
    }

    /// Clear the retained calls and reset the count across all clones.
    pub fn reset_recordings(&self) {
        lock(&self.script).steps.reset_recordings();
    }

    fn with_completion(self, content: Vec<ContentPart>, reason: LanguageCompletionReason) -> Self {
        self.with_turn(LanguageTurn::Completion(content, reason))
    }

    fn with_turn(self, turn: LanguageTurn) -> Self {
        lock(&self.script).steps.turns.push_back(turn);
        self
    }

    fn start_turn(
        &self,
        request: &LanguageRequest,
        options: CallOptions,
        is_stream: bool,
    ) -> Result<LanguageTurnOutput, Error> {
        let tools_disabled = options.tools_disabled();
        let has_deadline = options.deadline().is_some() || options.timeout().is_some();
        let options_bytes = options.retained_bytes();
        let (turn, options) = {
            let mut script = lock(&self.script);
            script
                .steps
                .record_with_overhead(request, options_bytes, || {
                    (
                        RecordedCall {
                            request: request.clone(),
                            tools_disabled,
                            is_stream,
                            has_deadline,
                        },
                        options.clone(),
                    )
                });
            let options = options.resolve_deadline().map_err(Error::from)?;
            ensure_active(&options)?;
            if !is_stream && self.reject_generate {
                return Err(Error::new(
                    ErrorKind::Internal,
                    "mock language model requires streaming calls",
                ));
            }
            if self.invalid_provider || self.invalid_model || self.family() != ModelFamily::Language
            {
                return Err(Error::invalid_input(
                    "invalid mock language model descriptor",
                ));
            }
            (script.steps.turns.pop_front(), options)
        };

        let Some(turn) = turn else {
            let handler = self
                .handler
                .as_ref()
                .ok_or_else(|| Error::invalid_input("mock language model script exhausted"))?;
            ensure_active(&options)?;
            return handler(request, &options)
                .map(|response| LanguageTurnOutput::Response(Box::new(response), None));
        };
        let model = self.model_id();
        match turn {
            LanguageTurn::Completion(content, reason) => {
                let response = mock_completion(content, reason)?.with_model(model.clone());
                Ok(LanguageTurnOutput::Response(Box::new(response), None))
            }
            LanguageTurn::Response(response) => Ok(LanguageTurnOutput::Response(response, None)),
            LanguageTurn::Chunks(chunks) => {
                let response = mock_completion(
                    vec![ContentPart::text(chunks.concat())],
                    LanguageCompletionReason::Stop,
                )?
                .with_model(model.clone());
                Ok(LanguageTurnOutput::Response(
                    Box::new(response),
                    Some(chunks),
                ))
            }
            LanguageTurn::StreamEvents(events) => Ok(LanguageTurnOutput::Stream(
                established_stream(options.cancellation().clone(), |_| stream::iter(events)),
            )),
            LanguageTurn::StreamError { chunks, error } => {
                let model = model.clone();
                Ok(LanguageTurnOutput::Stream(established_stream(
                    options.cancellation().clone(),
                    |_| {
                        async_stream::stream! {
                            yield Ok(LanguageStreamEvent::Started { id: None, model: Some(model) });
                            if !chunks.is_empty() {
                                let id = "text-0".to_owned();
                                yield Ok(LanguageStreamEvent::TextStart { id: id.clone() });
                                for delta in chunks {
                                    yield Ok(LanguageStreamEvent::TextDelta { id: id.clone(), delta });
                                }
                            }
                            yield Err(error);
                        }
                    },
                )))
            }
            LanguageTurn::Error(error) => Err(error),
        }
    }
}

fn mock_completion(
    content: Vec<ContentPart>,
    reason: LanguageCompletionReason,
) -> Result<LanguageResponse, Error> {
    LanguageResponse::completed(content, reason, Usage::default()).map_err(|source| {
        Error::invalid_input("invalid mock language response").with_source(source)
    })
}

fn local_tool_turn(id: impl Into<String>, name: impl Into<String>, args: Value) -> LanguageTurn {
    match ToolCall::local(id, name, args) {
        Ok(call) => LanguageTurn::Completion(
            vec![ContentPart::ToolCall(call)],
            LanguageCompletionReason::ToolCalls,
        ),
        Err(source) => {
            LanguageTurn::Error(Error::invalid_input("invalid mock tool call").with_source(source))
        }
    }
}

impl Default for MockLanguageModel {
    fn default() -> Self {
        Self {
            descriptor: mock_descriptor(ModelFamily::Language),
            route_id: None,
            structured_output_schema_rules: StructuredOutputSchemaRules::default(),
            invalid_provider: false,
            invalid_model: false,
            supports_tool_suppression: true,
            reject_generate: false,
            script: Arc::default(),
            handler: None,
        }
    }
}

impl fmt::Debug for MockLanguageModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let script = lock(&self.script);
        formatter
            .debug_struct("MockLanguageModel")
            .field("call_count", &script.steps.call_count)
            .field("remaining_turns", &script.steps.turns.len())
            .finish_non_exhaustive()
    }
}

impl Model for MockLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn route_id(&self) -> Option<&RouteId> {
        self.route_id.as_ref()
    }
}

#[async_trait]
impl LanguageModel for MockLanguageModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        let mut stream = match self.start_turn(&request, options, false)? {
            LanguageTurnOutput::Response(response, _) => return Ok(*response),
            LanguageTurnOutput::Stream(stream) => stream,
        };
        while let Some(event) = stream.next().await {
            match event {
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    return Ok(*response);
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }) => {
                    return Err(match partial {
                        Some(partial) => error.with_partial(partial),
                        None => error,
                    });
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { partial, .. }) => {
                    let mut error = Error::cancelled("mock language call cancelled");
                    if let Some(partial) = partial {
                        error = error.with_partial(partial);
                    }
                    return Err(error);
                }
                _ => {}
            }
        }
        Err(Error::unexpected_eof())
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let cancellation = options.cancellation().clone();
        match self.start_turn(&request, options, true)? {
            LanguageTurnOutput::Response(response, chunks) => {
                Ok(established_stream(cancellation, move |_| {
                    replay_response_events(*response, chunks, true)
                }))
            }
            LanguageTurnOutput::Stream(stream) => Ok(stream),
        }
    }

    fn supports_tool_suppression(&self) -> bool {
        self.supports_tool_suppression
    }

    fn structured_output_schema_rules(&self) -> StructuredOutputSchemaRules {
        self.structured_output_schema_rules
    }
}

type FamilyScript<Request, Response> = Arc<Mutex<Script<Request, Result<Response, Error>>>>;

macro_rules! mock_family {
    ($model:ident, $family:ident, $trait:ident, $method:ident, $request:ident, $response:ident,
     $limits:ident, $name:literal) => {
        #[doc = concat!("A FIFO-scripted ", $name, " model with shared call recording.")]
        #[derive(Clone)]
        pub struct $model {
            descriptor: Arc<ModelDescriptor>,
            route_id: Option<RouteId>,
            limits: $limits,
            script: FamilyScript<$request, $response>,
        }

        impl $model {
            /// Create a new empty scripted mock model.
            pub fn new() -> Self {
                Self::default()
            }

            /// Override the model descriptor reported by [`Model::descriptor`].
            pub fn with_descriptor(mut self, descriptor: ModelDescriptor) -> Self {
                self.descriptor = Arc::new(descriptor);
                self
            }

            /// Attach an explicit Registry route identity reported by [`Model::route_id`].
            pub fn with_route_id(mut self, route_id: RouteId) -> Self {
                self.route_id = Some(route_id);
                self
            }

            /// Queue one scripted success response.
            pub fn with_response(self, response: $response) -> Self {
                lock(&self.script).turns.push_back(Ok(response));
                self
            }

            /// Queue one scripted error response.
            pub fn with_error(self, error: Error) -> Self {
                lock(&self.script).turns.push_back(Err(error));
                self
            }

            /// Override the published limits enforced by this mock model.
            pub fn with_limits(mut self, limits: $limits) -> Self {
                self.limits = limits;
                self
            }

            /// Return the total number of calls received across all clones of this mock.
            pub fn call_count(&self) -> usize {
                lock(&self.script).call_count
            }

            /// Set the retained request byte budget across clones. Zero disables recording.
            pub fn with_recording_byte_limit(self, maximum: usize) -> Self {
                lock(&self.script).set_recording_byte_limit(maximum);
                self
            }

            /// Return all retained requests recorded in invocation order.
            pub fn recorded_requests(&self) -> Vec<$request> {
                lock(&self.script).recorded_calls().cloned().collect()
            }
        }

        impl Default for $model {
            fn default() -> Self {
                Self {
                    descriptor: mock_descriptor(ModelFamily::$family),
                    route_id: None,
                    limits: $limits::default(),
                    script: Arc::default(),
                }
            }
        }

        impl fmt::Debug for $model {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                let script = lock(&self.script);
                formatter
                    .debug_struct(stringify!($model))
                    .field("call_count", &script.call_count)
                    .field("remaining_turns", &script.turns.len())
                    .finish_non_exhaustive()
            }
        }

        impl Model for $model {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.descriptor
            }

            fn route_id(&self) -> Option<&RouteId> {
                self.route_id.as_ref()
            }
        }

        #[async_trait]
        impl $trait for $model {
            fn limits(&self) -> $limits {
                self.limits
            }

            async fn $method(
                &self,
                request: $request,
                options: CallOptions,
            ) -> Result<$response, Error> {
                let options = options.resolve_deadline();
                let mut script = lock(&self.script);
                script.record(&request, || request.clone());
                ensure_active(&options.map_err(Error::from)?)?;
                if self.family() != ModelFamily::$family {
                    return Err(Error::invalid_input(concat!(
                        "invalid mock ",
                        $name,
                        " model descriptor"
                    )));
                }
                self.limits.validate(&request)?;
                script.turns.pop_front().unwrap_or_else(|| {
                    Err(Error::invalid_input(concat!(
                        "mock ",
                        $name,
                        " model script exhausted"
                    )))
                })
            }
        }
    };
}

mock_family!(
    MockEmbeddingModel,
    Embedding,
    EmbeddingModel,
    embed,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingLimits,
    "embedding"
);
mock_family!(
    MockImageModel,
    Image,
    ImageModel,
    generate_image,
    ImageRequest,
    ImageResponse,
    ImageLimits,
    "image"
);
mock_family!(
    MockSpeechModel,
    Speech,
    SpeechModel,
    synthesize,
    SpeechRequest,
    SpeechResponse,
    SpeechLimits,
    "speech"
);
mock_family!(
    MockTranscriptionModel,
    Transcription,
    TranscriptionModel,
    transcribe,
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionLimits,
    "transcription"
);
mock_family!(
    MockRerankModel,
    Rerank,
    RerankModel,
    rerank,
    RerankRequest,
    RerankResponse,
    RerankLimits,
    "rerank"
);

impl MockEmbeddingModel {
    /// Queue a response containing a single embedding vector.
    pub fn with_embedding(self, embedding: Vec<f32>) -> Self {
        self.with_embeddings(vec![embedding])
    }

    /// Queue a response containing a batch of embedding vectors.
    pub fn with_embeddings(self, embeddings: Vec<Vec<f32>>) -> Self {
        self.with_response(EmbeddingResponse {
            embeddings,
            metadata: Default::default(),
            usage: Usage::default(),
            warnings: Vec::new(),
            provider: Default::default(),
        })
    }
}

impl MockImageModel {
    /// Queue a response containing one inline image artifact.
    pub fn with_image_bytes(self, media_type: impl Into<String>, bytes: impl Into<Bytes>) -> Self {
        self.with_response(ImageResponse {
            images: vec![ImageArtifact {
                media_type: media_type.into(),
                data: MediaData::Bytes(bytes.into()),
                revised_prompt: None,
            }],
            metadata: Default::default(),
            usage: Usage::default(),
            warnings: Vec::new(),
            provider: Default::default(),
        })
    }
}

impl MockSpeechModel {
    /// Queue a response containing inline synthesized audio bytes.
    pub fn with_audio_bytes(self, media_type: impl Into<String>, bytes: impl Into<Bytes>) -> Self {
        self.with_response(SpeechResponse {
            media_type: media_type.into(),
            audio: bytes.into(),
            duration_seconds: None,
            sample_rate_hz: None,
            metadata: Default::default(),
            usage: Usage::default(),
            warnings: Vec::new(),
            provider: Default::default(),
        })
    }
}

impl MockTranscriptionModel {
    /// Queue a transcription response returning plain `text`.
    pub fn with_text(self, text: impl Into<String>) -> Self {
        self.with_response(TranscriptionResponse {
            text: text.into(),
            language: None,
            confidence: None,
            duration_seconds: None,
            segments: Vec::new(),
            metadata: Default::default(),
            usage: Usage::default(),
            warnings: Vec::new(),
            provider: Default::default(),
        })
    }
}

impl MockRerankModel {
    /// Queue a rerank response returning `results`.
    pub fn with_results(self, results: Vec<RerankResult>) -> Self {
        self.with_response(RerankResponse {
            results,
            metadata: Default::default(),
            usage: Usage::default(),
            warnings: Vec::new(),
            provider: Default::default(),
        })
    }
}

/// Deterministic, network-free remote model catalog for tests.
///
/// Cloning shares scripted pages and recorded request history.
#[derive(Clone)]
pub struct MockModelCatalog {
    provider_id: Arc<ProviderId>,
    script: Arc<Mutex<Script<ModelListRequest, Result<ModelListPage, Error>>>>,
}

impl Default for MockModelCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl MockModelCatalog {
    /// Construct an empty mock remote model catalog under provider `"mock"`.
    pub fn new() -> Self {
        Self {
            provider_id: Arc::new(ProviderId::new("mock").expect("static mock provider ID")),
            script: Arc::new(Mutex::new(Script::default())),
        }
    }

    /// Override the mock provider ID.
    pub fn with_provider_id(mut self, provider_id: ProviderId) -> Self {
        self.provider_id = Arc::new(provider_id);
        self
    }

    /// Queue one scripted model list page.
    pub fn with_page(self, page: ModelListPage) -> Self {
        lock(&self.script).turns.push_back(Ok(page));
        self
    }

    /// Queue one single-page list of models from model IDs.
    pub fn with_models(self, models: impl IntoIterator<Item = RemoteModelInfo>) -> Self {
        self.with_page(ModelListPage::new(models.into_iter().collect()))
    }

    /// Queue one scripted error.
    pub fn with_error(self, error: Error) -> Self {
        lock(&self.script).turns.push_back(Err(error));
        self
    }

    /// Return all recorded model list requests in call order.
    pub fn recorded_requests(&self) -> Vec<ModelListRequest> {
        lock(&self.script).recorded_calls().cloned().collect()
    }

    /// Return the total number of calls made against this catalog.
    pub fn call_count(&self) -> usize {
        lock(&self.script).call_count
    }

    /// Clear recorded requests and reset the call counter.
    pub fn reset_recordings(&self) {
        lock(&self.script).reset_recordings();
    }
}

impl fmt::Debug for MockModelCatalog {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let script = lock(&self.script);
        formatter
            .debug_struct("MockModelCatalog")
            .field("provider_id", &self.provider_id)
            .field("queued_turns", &script.turns.len())
            .field("call_count", &script.call_count)
            .finish_non_exhaustive()
    }
}

impl Provider for MockModelCatalog {
    fn provider_id(&self) -> &ProviderId {
        self.provider_id.as_ref()
    }
}

#[async_trait]
impl RemoteModelCatalog for MockModelCatalog {
    async fn list_models_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<ModelListPage, Error> {
        request.validate()?;
        if options.has_provider_options() {
            return Err(Error::invalid_input(
                "model catalog operations do not accept model provider options",
            ));
        }
        let options = options.resolve_deadline().map_err(Error::from)?;
        ensure_active(&options)?;
        let mut script = lock(&self.script);
        script.record(&request, || request.clone());
        match script.turns.pop_front() {
            Some(turn) => turn,
            None => Err(Error::new(
                ErrorKind::Provider,
                "mock model catalog has no queued turn remaining",
            )),
        }
    }
}
