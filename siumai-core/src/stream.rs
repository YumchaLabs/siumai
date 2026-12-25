//! Canonical established-stream lifecycle and event vocabulary.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures::stream;
use futures::{FutureExt, Stream, StreamExt, pin_mut, select_biased};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::error::{Error, ErrorKind, ResponseDiagnostics, StreamProbeFailure};
use crate::language::{
    Citation, ContentPart, DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT,
    DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_COUNT_LIMIT,
    DEFAULT_PARTIAL_LANGUAGE_OUTPUT_TOTAL_BYTE_LIMIT, LanguageResponse, OpaqueProviderItem,
    PartialLanguageOutput, PartialLanguageOutputPart,
};
use crate::model::ModelDescriptor;
use crate::options::Cancellation;
use crate::provider::{ModelId, RouteId};
use crate::tool::{ExecutionOwner, ToolCall, ToolResult};
use crate::usage::Usage;

/// An established stream that enforces the canonical terminal lifecycle.
///
/// Values can only be created through [`established_stream`]. Dropping the
/// carrier cancels the child operation owned by the stream without cancelling
/// the caller's parent token.
pub struct LanguageStream {
    inner: Pin<Box<dyn Stream<Item = LanguageStreamEvent> + Send + 'static>>,
    buffered_event_count: usize,
    cancellation: Cancellation,
    executed_descriptor: Option<ModelDescriptor>,
    executed_route: Option<RouteId>,
    restricts_partial_text: bool,
}

impl fmt::Debug for LanguageStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LanguageStream")
            .field("is_cancelled", &self.cancellation.is_cancelled())
            .field("executed_descriptor", &self.executed_descriptor)
            .field("executed_route", &self.executed_route)
            .field("restricts_partial_text", &self.restricts_partial_text)
            .finish_non_exhaustive()
    }
}

impl Stream for LanguageStream {
    type Item = LanguageStreamEvent;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let event = self.inner.as_mut().poll_next(context);
        if matches!(event, Poll::Ready(Some(_))) {
            self.buffered_event_count = self.buffered_event_count.saturating_sub(1);
        }
        event
    }
}

impl LanguageStream {
    /// Record the concrete executing model descriptor and optional Registry route
    /// that established this stream and propagate them to the terminal response.
    pub fn with_execution_identity(
        self,
        descriptor: ModelDescriptor,
        route: Option<RouteId>,
    ) -> Self {
        let d = descriptor.clone();
        let r = route.clone();
        let mut mapped = self.map_events(move |event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                    response: Box::new(response.with_execution_identity(d.clone(), r.clone())),
                })
            }
            other => other,
        });
        mapped.executed_descriptor = Some(descriptor);
        mapped.executed_route = route;
        mapped
    }

    /// Record the executing identity only when an inner candidate has not already
    /// stamped one, and propagate it to the terminal response when unstamped.
    ///
    /// Identity is recorded atomically so an outer fallback wrapper never grafts
    /// its primary route onto an inner direct candidate that already stamped
    /// `(descriptor, None)`.
    pub fn ensure_execution_identity(
        self,
        descriptor: ModelDescriptor,
        route: Option<RouteId>,
    ) -> Self {
        if self.executed_descriptor.is_some() {
            return self;
        }
        let d = descriptor.clone();
        let r = route.clone();
        let mut mapped = self.map_events(move |event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                    response: Box::new(response.ensure_execution_identity(d.clone(), r.clone())),
                })
            }
            other => other,
        });
        mapped.executed_descriptor = Some(descriptor);
        mapped.executed_route = route;
        mapped
    }

    pub(crate) fn inherit_execution_identity(
        mut self,
        descriptor: Option<ModelDescriptor>,
        route: Option<RouteId>,
    ) -> Self {
        if let Some(descriptor) = descriptor {
            self.executed_descriptor = Some(descriptor);
            self.executed_route = route;
        } else if route.is_some() {
            self.executed_route = route;
        }
        self
    }

    /// Return the actual executing model descriptor when recorded.
    pub fn executed_descriptor(&self) -> Option<&ModelDescriptor> {
        self.executed_descriptor.as_ref()
    }

    /// Return the actual executing Registry route when recorded.
    pub fn executed_route(&self) -> Option<&RouteId> {
        self.executed_route.as_ref()
    }

    /// Whether output policy restricts which text can be retained on interruption.
    ///
    /// Live deltas are not necessarily approved. On failure or cancellation,
    /// use only the partial content supplied by the terminal event or its
    /// error rather than reconstructing content from those deltas.
    pub fn restricts_partial_text(&self) -> bool {
        self.restricts_partial_text
    }

    pub(crate) fn restrict_partial_text(mut self) -> Self {
        self.restricts_partial_text = true;
        self
    }

    /// Probe up to the first event after an optional initial `Started`.
    /// A failed terminal without partial output is returned as an error. Otherwise the
    /// stream replays all events read by the probe in order.
    ///
    /// The callback receives whether the probe is waiting for the first event. Its future
    /// stays pending until the caller's cancellation or deadline interrupts the probe.
    #[doc(hidden)]
    pub async fn probe_pre_output<Failure: From<Error>, Interrupt: Future<Output = Failure>>(
        mut self,
        mut wait_interrupt: impl FnMut(bool) -> Interrupt,
    ) -> Result<Self, Failure> {
        let mut preamble = None;
        let decisive = loop {
            let first = preamble.is_none();
            let interrupted = wait_interrupt(first).fuse();
            pin_mut!(interrupted);
            let event = select_biased! {
                failure = interrupted => return Err(failure),
                event = self.next().fuse() => event,
            }
            .ok_or_else(Error::unexpected_eof)?;
            if first && matches!(event, LanguageStreamEvent::Started { .. }) {
                preamble = Some(event);
            } else {
                break event;
            }
        };
        match decisive {
            LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                mut error,
                partial: None,
            }) if error.partial().is_none() => {
                if error.context().route.is_none()
                    && let Some(route) = &self.executed_route
                {
                    error = error.with_route(route.clone());
                }
                Err(error
                    .with_stream_probe_failure(StreamProbeFailure::Terminal)
                    .into())
            }
            event => Ok(self.prepend_events(preamble, event)),
        }
    }

    fn prepend_events(
        mut self,
        preamble: Option<LanguageStreamEvent>,
        decisive: LanguageStreamEvent,
    ) -> Self {
        self.buffered_event_count += 1 + usize::from(preamble.is_some());
        let remaining = std::mem::replace(&mut self.inner, Box::pin(stream::empty()));
        let prefix = stream::iter(preamble.into_iter().chain(std::iter::once(decisive)));
        self.inner = Box::pin(prefix.chain(remaining));
        self
    }

    /// Advance the stream by one event already read by a pre-output probe, without
    /// polling the source. Taken events will not be emitted again by the stream.
    #[doc(hidden)]
    pub fn take_buffered_event(&mut self) -> Option<LanguageStreamEvent> {
        if self.buffered_event_count == 0 {
            return None;
        }
        self.next().now_or_never().flatten()
    }

    /// Preserve the established stream lifecycle while adding outer route
    /// context to provider failures.
    pub fn with_route_context(self, route: crate::RouteId) -> Self {
        let route = self.executed_route.clone().unwrap_or(route);
        let executed_route = Some(route.clone());
        let mut mapped = self.map_events(move |event| with_route_context(event, &route));
        mapped.executed_route = executed_route;
        mapped
    }

    /// Map canonical events without introducing a second cancellation boundary.
    /// The mapper must preserve the terminal position and validity.
    pub(crate) fn map_events(
        self,
        map: impl FnMut(LanguageStreamEvent) -> LanguageStreamEvent + Send + 'static,
    ) -> Self {
        let buffered_event_count = self.buffered_event_count;
        let cancellation = self.cancellation.clone();
        let executed_descriptor = self.executed_descriptor.clone();
        let executed_route = self.executed_route.clone();
        let restricts_partial_text = self.restricts_partial_text;
        Self {
            cancellation,
            inner: Box::pin(self.map(map)),
            buffered_event_count,
            executed_descriptor,
            executed_route,
            restricts_partial_text,
        }
    }
}

fn with_route_context(event: LanguageStreamEvent, route: &crate::RouteId) -> LanguageStreamEvent {
    match event {
        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(response.ensure_executed_route(route.clone())),
            })
        }
        LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial })
            if error.context().route.is_none() =>
        {
            LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error: error.with_route(route.clone()),
                partial,
            })
        }
        event => event,
    }
}

impl Drop for LanguageStream {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

/// Events emitted after a language stream has been established.
///
/// Debug formatting reports event metadata without exposing content payloads.
#[non_exhaustive]
pub enum LanguageStreamEvent {
    /// Stream metadata observed at the start of generation.
    Started {
        /// Optional provider-assigned response identifier.
        id: Option<String>,
        /// Optional upstream-reported model identifier.
        model: Option<ModelId>,
    },
    /// Beginning of an assistant text content block.
    TextStart {
        /// Block identifier correlating subsequent deltas and end markers.
        id: String,
    },
    /// Incremental UTF-8 text chunk for an active text block.
    TextDelta {
        /// Block identifier matching [`Self::TextStart`].
        id: String,
        /// Incremental text delta.
        delta: String,
    },
    /// Completion of an active assistant text block.
    TextEnd {
        /// Block identifier matching [`Self::TextStart`].
        id: String,
    },
    /// Beginning of an assistant reasoning/thinking block.
    ReasoningStart {
        /// Block identifier correlating subsequent reasoning deltas.
        id: String,
    },
    /// Incremental UTF-8 reasoning text chunk.
    ReasoningDelta {
        /// Block identifier matching [`Self::ReasoningStart`].
        id: String,
        /// Incremental reasoning delta.
        delta: String,
    },
    /// Completion of an active reasoning block.
    ReasoningEnd {
        /// Block identifier matching [`Self::ReasoningStart`].
        id: String,
    },
    /// Beginning of streamed argument JSON for a tool call.
    ToolInputStart {
        /// Tool call or block identifier.
        id: String,
        /// Name of the tool being invoked.
        name: String,
        /// Whether the tool is executed locally or by the provider.
        owner: ExecutionOwner,
    },
    /// Incremental raw JSON fragment for a tool call's arguments.
    ToolInputDelta {
        /// Tool call or block identifier matching [`Self::ToolInputStart`].
        id: String,
        /// Raw JSON argument fragment.
        delta: String,
    },
    /// Complete validated executable local tool call.
    ToolCall(ToolCall),
    /// Provider-reported tool execution result emitted in-stream.
    ToolResult(ToolResult),
    /// Source citation emitted during streaming.
    Citation(Citation),
    /// Safety or policy refusal emitted during streaming.
    Refusal {
        /// Optional refusal explanation.
        reason: Option<String>,
    },
    /// Deferred provider-side operation state preserved for replay.
    ProviderDeferred {
        /// Deferred item identifier.
        id: String,
        /// Bounded opaque provider state.
        state: OpaqueProviderItem,
    },
    /// Replay-scoped opaque provider item emitted during streaming.
    ProviderOpaque(OpaqueProviderItem),
    /// Incremental or cumulative token usage observation.
    Usage(UsageUpdate),
    /// Unique canonical terminal event closing the stream.
    Terminal(StreamTerminal),
}

impl fmt::Debug for LanguageStreamEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (variant, id) = match self {
            Self::Started { id, model } => {
                return formatter
                    .debug_struct("Started")
                    .field("id_bytes", &id.as_ref().map(String::len))
                    .field("model", model)
                    .finish();
            }
            Self::TextStart { id } => ("TextStart", id),
            Self::TextDelta { id, delta } => return debug_delta(formatter, "TextDelta", id, delta),
            Self::TextEnd { id } => ("TextEnd", id),
            Self::ReasoningStart { id } => ("ReasoningStart", id),
            Self::ReasoningDelta { id, delta } => {
                return debug_delta(formatter, "ReasoningDelta", id, delta);
            }
            Self::ReasoningEnd { id } => ("ReasoningEnd", id),
            Self::ToolInputStart { id, name, .. } => {
                return formatter
                    .debug_struct("ToolInputStart")
                    .field("id_bytes", &id.len())
                    .field("name_bytes", &name.len())
                    .finish();
            }
            Self::ToolInputDelta { id, delta } => {
                return debug_delta(formatter, "ToolInputDelta", id, delta);
            }
            Self::ToolCall(call) => {
                return formatter
                    .debug_struct("ToolCall")
                    .field("id_bytes", &call.id().len())
                    .field("name_bytes", &call.name().len())
                    .finish_non_exhaustive();
            }
            Self::ToolResult(result) => {
                return formatter
                    .debug_struct("ToolResult")
                    .field("id_bytes", &result.call_id.len())
                    .field("name_bytes", &result.name.len())
                    .finish_non_exhaustive();
            }
            Self::Citation(citation) => {
                return formatter.debug_tuple("Citation").field(citation).finish();
            }
            Self::Refusal { reason } => {
                return formatter
                    .debug_struct("Refusal")
                    .field("reason_bytes", &reason.as_ref().map(String::len))
                    .finish();
            }
            Self::ProviderDeferred { id, .. } => ("ProviderDeferred", id),
            Self::ProviderOpaque(item) => {
                return formatter
                    .debug_struct("ProviderOpaque")
                    .field("encoded_json_bytes", &item.encoded_json_bytes())
                    .finish_non_exhaustive();
            }
            Self::Usage(update) => return formatter.debug_tuple("Usage").field(update).finish(),
            Self::Terminal(terminal) => {
                return formatter.debug_tuple("Terminal").field(terminal).finish();
            }
        };
        formatter
            .debug_struct(variant)
            .field("id_bytes", &id.len())
            .finish_non_exhaustive()
    }
}

fn debug_delta(
    formatter: &mut fmt::Formatter<'_>,
    variant: &str,
    id: &str,
    delta: &str,
) -> fmt::Result {
    formatter
        .debug_struct(variant)
        .field("id_bytes", &id.len())
        .field("delta_bytes", &delta.len())
        .finish()
}

impl LanguageStreamEvent {
    /// Borrow the terminal outcome if this event is [`Self::Terminal`].
    pub fn terminal(&self) -> Option<&StreamTerminal> {
        match self {
            Self::Terminal(terminal) => Some(terminal),
            _ => None,
        }
    }
}

/// Whether a usage event reports cumulative counts or adds to the observed counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum UsageUpdateKind {
    /// Counts represent cumulative totals observed so far.
    #[default]
    Snapshot,
    /// Counts represent increments to add to previously observed totals.
    Delta,
}

/// A provider usage observation with explicit accumulation semantics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageUpdate {
    /// Whether `usage` is a cumulative snapshot or an additive delta.
    pub kind: UsageUpdateKind,
    /// Reported token usage dimensions.
    pub usage: Usage,
}

impl UsageUpdate {
    /// Construct a [`UsageUpdate`] with an explicit [`UsageUpdateKind`].
    pub fn new(kind: UsageUpdateKind, usage: Usage) -> Self {
        Self { kind, usage }
    }

    /// Construct a cumulative [`UsageUpdateKind::Snapshot`] update.
    pub fn snapshot(usage: Usage) -> Self {
        Self::new(UsageUpdateKind::Snapshot, usage)
    }

    /// Construct an additive [`UsageUpdateKind::Delta`] update.
    pub fn delta(usage: Usage) -> Self {
        Self::new(UsageUpdateKind::Delta, usage)
    }

    /// Return the accumulation semantics of this update.
    pub fn kind(&self) -> UsageUpdateKind {
        self.kind
    }

    /// Borrow the reported [`Usage`] counts.
    pub fn usage(&self) -> &Usage {
        &self.usage
    }

    /// Consume this update and return its [`Usage`].
    pub fn into_usage(self) -> Usage {
        self.usage
    }

    pub(crate) fn merge_token_counts(&self, current: &mut Usage) {
        match self.kind {
            UsageUpdateKind::Snapshot => current.reconcile_token_snapshot(&self.usage),
            UsageUpdateKind::Delta => current.reconcile_token_delta(&self.usage),
        }
    }
}

impl From<Usage> for UsageUpdate {
    fn from(usage: Usage) -> Self {
        Self::snapshot(usage)
    }
}

/// Exactly one terminal outcome for an observed established stream.
#[non_exhaustive]
pub enum StreamTerminal {
    /// The stream reached a successful protocol terminal. The response
    /// termination may be completed or incomplete.
    Completed { response: Box<LanguageResponse> },
    /// Generation failed after establishment. Only bounded observational
    /// content and usage are retained; complete failed provider resources stay
    /// behind provider-native APIs.
    Failed {
        error: Error,
        partial: Option<PartialLanguageOutput>,
    },
    /// Generation was cancelled after establishment. Only bounded observational
    /// content and usage are retained.
    Cancelled {
        reason: String,
        partial: Option<PartialLanguageOutput>,
    },
}

impl fmt::Debug for StreamTerminal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Completed { response } => formatter
                .debug_struct("Completed")
                .field("content_items", &response.content().len())
                .field("usage", response.usage())
                .finish_non_exhaustive(),
            Self::Failed { error, partial } => formatter
                .debug_struct("Failed")
                .field("error_kind", &error.kind())
                .field("partial", partial)
                .field("has_error_partial", &error.partial().is_some())
                .finish_non_exhaustive(),
            Self::Cancelled { reason, partial } => formatter
                .debug_struct("Cancelled")
                .field("reason_bytes", &reason.len())
                .field("partial", partial)
                .finish_non_exhaustive(),
        }
    }
}

impl StreamTerminal {
    fn validate(&self) -> Result<(), StreamContractError> {
        match self {
            Self::Completed { response } => response
                .validate()
                .map_err(|_| StreamContractError::InvalidTerminalResponse),
            Self::Failed { partial, .. } | Self::Cancelled { partial, .. } => {
                partial.as_ref().map_or(Ok(()), |partial| {
                    partial
                        .validate()
                        .map_err(|_| StreamContractError::InvalidPartialOutput)
                })
            }
        }
    }
}

/// Violation of the canonical established-stream lifecycle contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum StreamContractError {
    /// A stream or decoder attempted to emit a second terminal event.
    #[error("stream emitted more than one terminal event")]
    DuplicateTerminal,
    /// A stream or decoder emitted a non-terminal event after its terminal event.
    #[error("stream emitted an event after its terminal event")]
    EventAfterTerminal,
    /// A protocol decoder received another wire frame after emitting a terminal event.
    #[error("protocol decoder received a frame after its terminal event")]
    FrameAfterTerminal,
    /// A protocol decoder received another wire frame after `finish()` was called.
    #[error("protocol decoder received a frame after it was finished")]
    FrameAfterFinish,
    /// `finish()` was invoked more than once on the same protocol decoder.
    #[error("protocol decoder finish was called more than once")]
    DuplicateFinish,
    /// A completed terminal carried an invalid [`LanguageResponse`].
    #[error("stream terminal contains an invalid language response")]
    InvalidTerminalResponse,
    /// A failed or cancelled terminal carried an invalid [`PartialLanguageOutput`].
    #[error("stream terminal contains invalid partial language output")]
    InvalidPartialOutput,
}

impl From<StreamContractError> for Error {
    fn from(error: StreamContractError) -> Self {
        let message = match error {
            StreamContractError::DuplicateTerminal => "stream emitted more than one terminal event",
            StreamContractError::EventAfterTerminal => {
                "stream emitted an event after its terminal event"
            }
            StreamContractError::FrameAfterTerminal => {
                "protocol decoder received a frame after its terminal event"
            }
            StreamContractError::FrameAfterFinish => {
                "protocol decoder received a frame after it was finished"
            }
            StreamContractError::DuplicateFinish => {
                "protocol decoder finish was called more than once"
            }
            StreamContractError::InvalidTerminalResponse => {
                "stream terminal contains an invalid language response"
            }
            StreamContractError::InvalidPartialOutput => {
                "stream terminal contains invalid partial language output"
            }
        };
        Self::new(ErrorKind::Protocol, message).with_source(error)
    }
}

/// Decoder-side lifecycle guard used before events reach the public stream.
#[derive(Debug, Default)]
pub struct StreamLifecycle {
    terminal_seen: bool,
}

impl StreamLifecycle {
    /// Validate and record a single emitted stream event.
    pub fn record(&mut self, event: &LanguageStreamEvent) -> Result<(), StreamContractError> {
        self.record_all(std::iter::once(event))
    }

    /// Validate and record one decoder output batch atomically.
    ///
    /// A terminal event must be the final item in its batch. Invalid batches do
    /// not partially advance the lifecycle, so a decoder error cannot leave the
    /// shared guard in a misleading terminal state.
    pub fn record_all<'a>(
        &mut self,
        events: impl IntoIterator<Item = &'a LanguageStreamEvent>,
    ) -> Result<(), StreamContractError> {
        let mut terminal_seen = self.terminal_seen;
        for event in events {
            if let Some(terminal) = event.terminal() {
                terminal.validate()?;
            }
            if terminal_seen {
                return if event.terminal().is_some() {
                    Err(StreamContractError::DuplicateTerminal)
                } else {
                    Err(StreamContractError::EventAfterTerminal)
                };
            }
            terminal_seen = event.terminal().is_some();
        }
        self.terminal_seen = terminal_seen;
        Ok(())
    }

    /// Return `true` once a canonical terminal event has been recorded.
    pub fn terminal_seen(&self) -> bool {
        self.terminal_seen
    }
}

/// Shared lifecycle state for a protocol-specific language stream decoder.
///
/// Protocol decoders keep their own wire state machines and embed this guard to
/// enforce frame, finish, and canonical terminal ordering without depending on
/// a provider or transport implementation.
#[derive(Debug, Default)]
pub struct DecoderLifecycle {
    events: StreamLifecycle,
    finish_seen: bool,
}

impl DecoderLifecycle {
    /// Reject a wire frame after a terminal event or EOF finalization.
    pub fn ensure_decode_allowed(&self) -> Result<(), StreamContractError> {
        if self.finish_seen {
            return Err(StreamContractError::FrameAfterFinish);
        }
        if self.events.terminal_seen() {
            return Err(StreamContractError::FrameAfterTerminal);
        }
        Ok(())
    }

    /// Record one decoded canonical event batch.
    pub fn record(&mut self, events: &[LanguageStreamEvent]) -> Result<(), StreamContractError> {
        self.events.record_all(events)
    }

    /// Begin the decoder's single EOF/finalization path.
    ///
    /// The return value reports whether a protocol terminal was already emitted
    /// by `decode`. When it is `false`, the decoder's finalizer must emit one
    /// terminal event or return [`Error::unexpected_eof`].
    pub fn begin_finish(&mut self) -> Result<bool, StreamContractError> {
        if self.finish_seen {
            return Err(StreamContractError::DuplicateFinish);
        }
        self.finish_seen = true;
        Ok(self.events.terminal_seen())
    }

    /// Return `true` once a canonical terminal event has been recorded.
    pub fn terminal_seen(&self) -> bool {
        self.events.terminal_seen()
    }

    /// Return `true` once [`Self::begin_finish`] has been called.
    pub fn finish_seen(&self) -> bool {
        self.finish_seen
    }
}

/// Lifecycle contract implemented by each language wire protocol decoder.
///
/// Transport framing is deliberately outside this trait. An implementation
/// owns one protocol state machine, consumes its associated framed value, and
/// emits canonical events. `finish` is called exactly once at clean framing
/// EOF. A protocol may emit its terminal event from `decode` (for an explicit
/// wire terminal) or from `finish` (for EOF-terminated protocols), but a
/// successful lifecycle emits exactly one terminal event in total.
pub trait LanguageStreamDecoder {
    /// One transport-framed protocol value, such as SSE data, JSONL JSON, or a
    /// decoded WebSocket message.
    type ProtocolFrame: ?Sized;

    /// Attach bounded transport diagnostics before the first protocol frame is decoded.
    ///
    /// Decoders use this context only when an established stream reports an in-band failure.
    /// The default implementation ignores it for protocols that do not expose such failures.
    fn set_response_diagnostics(&mut self, _diagnostics: ResponseDiagnostics) {}

    /// Consume one protocol frame and emit zero or more canonical events.
    fn decode(&mut self, frame: &Self::ProtocolFrame) -> Result<Vec<LanguageStreamEvent>, Error>;

    /// Signal clean framing EOF and finalize pending protocol state.
    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error>;

    /// Whether this decoder has successfully emitted its unique terminal event.
    fn terminal_seen(&self) -> bool;
}

/// Convert a protocol/runtime source into the public terminal-event contract.
///
/// Source errors become `Failed` or `Cancelled` events after establishment.
/// EOF without a terminal becomes `Failed(UnexpectedEof)`. The source is
/// dropped before the terminal event is yielded.
/// An invalid terminal becomes a non-replayable failure that retains any safe
/// usage counts and the cancellation error kind, when applicable.
pub fn established_stream<S, F>(cancellation: Cancellation, source: F) -> LanguageStream
where
    F: FnOnce(Cancellation) -> S,
    S: Stream<Item = Result<LanguageStreamEvent, Error>> + Send + 'static,
{
    established_stream_with_partial_policy(cancellation, false, source)
}

pub(crate) fn established_stream_with_partial_policy<S, F>(
    cancellation: Cancellation,
    restricts_partial_text: bool,
    source: F,
) -> LanguageStream
where
    F: FnOnce(Cancellation) -> S,
    S: Stream<Item = Result<LanguageStreamEvent, Error>> + Send + 'static,
{
    let stream_cancellation = cancellation.child();
    let lifecycle_cancellation = stream_cancellation.clone();
    let source = source(stream_cancellation.clone());
    let inner = Box::pin(async_stream::stream! {
        let terminal = {
            let source = source.fuse();
            let cancelled = lifecycle_cancellation.token().cancelled_owned().fuse();
            pin_mut!(source, cancelled);
            let mut observation = PartialObservation::default();

            let terminal = loop {
                select_biased! {
                    _ = cancelled => break StreamTerminal::Cancelled {
                        reason: "call cancelled".to_string(),
                        partial: None,
                    },
                    item = source.next() => match item {
                        Some(Ok(LanguageStreamEvent::Terminal(terminal))) => break terminal,
                        Some(Ok(event)) => {
                            observation.observe(&event, restricts_partial_text);
                            yield event;
                        }
                        Some(Err(mut error)) if error.kind() == ErrorKind::Cancelled => {
                            break StreamTerminal::Cancelled {
                                reason: error.message().to_string(),
                                partial: error.take_partial(),
                            };
                        }
                        Some(Err(error)) => break StreamTerminal::Failed { error, partial: None },
                        None => break StreamTerminal::Failed {
                            error: Error::unexpected_eof(),
                            partial: None,
                        },
                    }
                }
            };
            observation.complete_terminal(terminal)
        };
        yield LanguageStreamEvent::Terminal(terminal);
    });
    LanguageStream {
        inner,
        buffered_event_count: 0,
        cancellation: stream_cancellation,
        executed_descriptor: None,
        executed_route: None,
        restricts_partial_text,
    }
}

/// Replay a final response using the canonical event vocabulary. A scripted
/// chunk list replaces the deltas of the first text part, when supplied.
pub(crate) fn replay_response_events(
    response: LanguageResponse,
    mut text_chunks: Option<Vec<String>>,
    emit_tool_input: bool,
) -> impl Stream<Item = Result<LanguageStreamEvent, Error>> + Send + 'static {
    async_stream::stream! {
        yield Ok(LanguageStreamEvent::Started {
            id: response.id().map(ToOwned::to_owned),
            model: response.model().cloned(),
        });
        for (index, part) in response.content().iter().enumerate() {
            match part {
                ContentPart::Text { text } => {
                    let id = format!("text-{index}");
                    yield Ok(LanguageStreamEvent::TextStart { id: id.clone() });
                    if let Some(chunks) = text_chunks.take() {
                        for delta in chunks {
                            yield Ok(LanguageStreamEvent::TextDelta { id: id.clone(), delta });
                        }
                    } else if !text.is_empty() {
                        yield Ok(LanguageStreamEvent::TextDelta {
                            id: id.clone(),
                            delta: text.clone(),
                        });
                    }
                    yield Ok(LanguageStreamEvent::TextEnd { id });
                }
                ContentPart::Reasoning { text } => {
                    let id = format!("reasoning-{index}");
                    yield Ok(LanguageStreamEvent::ReasoningStart { id: id.clone() });
                    if !text.is_empty() {
                        yield Ok(LanguageStreamEvent::ReasoningDelta {
                            id: id.clone(),
                            delta: text.clone(),
                        });
                    }
                    yield Ok(LanguageStreamEvent::ReasoningEnd { id });
                }
                ContentPart::ToolCall(call) => {
                    if emit_tool_input {
                        let id = call.id().to_owned();
                        yield Ok(LanguageStreamEvent::ToolInputStart {
                            id: id.clone(),
                            name: call.name().to_owned(),
                            owner: call.owner().clone(),
                        });
                        yield Ok(LanguageStreamEvent::ToolInputDelta {
                            id,
                            delta: call.arguments().to_string(),
                        });
                    }
                    yield Ok(LanguageStreamEvent::ToolCall(call.clone()));
                }
                ContentPart::ToolResult(result) => {
                    yield Ok(LanguageStreamEvent::ToolResult(result.clone()));
                }
                ContentPart::Citation(citation) => {
                    yield Ok(LanguageStreamEvent::Citation(citation.clone()));
                }
                ContentPart::Refusal { reason } => {
                    yield Ok(LanguageStreamEvent::Refusal { reason: reason.clone() });
                }
                ContentPart::ProviderOpaque(opaque) => {
                    yield Ok(LanguageStreamEvent::ProviderOpaque(opaque.clone()));
                }
                ContentPart::Media(_) => {}
            }
        }
        yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        }));
    }
}

#[derive(Default)]
struct PartialObservation {
    parts: Vec<PartialLanguageOutputPart>,
    text_parts: BTreeMap<String, usize>,
    reasoning_parts: BTreeMap<String, usize>,
    usage: Usage,
    has_usage: bool,
    observed_content_bytes: usize,
    content_disabled: bool,
}

impl PartialObservation {
    fn observe(&mut self, event: &LanguageStreamEvent, restricts_partial_text: bool) {
        if let LanguageStreamEvent::Usage(update) = event {
            update.merge_token_counts(&mut self.usage);
            self.has_usage = true;
            return;
        }
        if self.content_disabled || restricts_partial_text {
            return;
        }
        match event {
            LanguageStreamEvent::TextStart { id } => {
                self.ensure_text_part(id, false);
            }
            LanguageStreamEvent::TextDelta { id, delta } => {
                self.push_delta(id, delta, false);
            }
            LanguageStreamEvent::ReasoningStart { id } => {
                self.ensure_text_part(id, true);
            }
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                self.push_delta(id, delta, true);
            }
            LanguageStreamEvent::Refusal { reason }
                if self.reserve_part(reason.as_ref().map_or(0, String::len)) =>
            {
                self.parts.push(PartialLanguageOutputPart::Refusal {
                    reason: reason.clone(),
                });
            }
            _ => {}
        }
    }

    fn complete_terminal(self, terminal: StreamTerminal) -> StreamTerminal {
        if let Err(validation) = terminal.validate() {
            return self.invalid_terminal(terminal, validation);
        }
        match terminal {
            StreamTerminal::Failed { error, partial } => StreamTerminal::Failed {
                partial: self.finish(partial, error.partial()),
                error,
            },
            StreamTerminal::Cancelled { reason, partial } => StreamTerminal::Cancelled {
                reason,
                partial: self.finish(partial, None),
            },
            terminal @ StreamTerminal::Completed { .. } => terminal,
        }
    }

    fn invalid_terminal(
        mut self,
        terminal: StreamTerminal,
        validation: StreamContractError,
    ) -> StreamTerminal {
        let error = match terminal {
            StreamTerminal::Completed { response } => {
                self.usage.reconcile_token_snapshot(response.usage());
                Error::from(validation)
            }
            StreamTerminal::Failed { error, partial } => {
                for partial in partial.iter().chain(error.partial()) {
                    self.usage.reconcile_token_snapshot(partial.usage());
                }
                Error::from(validation)
            }
            StreamTerminal::Cancelled { partial, .. } => {
                if let Some(partial) = partial {
                    self.usage.reconcile_token_snapshot(partial.usage());
                }
                Error::cancelled("stream cancelled with invalid terminal partial output")
                    .with_source(validation)
            }
        };
        self.has_usage |= self.usage != Usage::default();
        StreamTerminal::Failed {
            error: error.with_stream_probe_failure(StreamProbeFailure::Interrupted),
            partial: self.finish(None, None),
        }
    }

    fn ensure_text_part(&mut self, id: &str, reasoning: bool) -> Option<usize> {
        let existing = if reasoning {
            self.reasoning_parts.get(id)
        } else {
            self.text_parts.get(id)
        };
        if let Some(index) = existing {
            return Some(*index);
        }
        if !self.reserve_part(id.len()) {
            return None;
        }
        let index = self.parts.len();
        let part = if reasoning {
            PartialLanguageOutputPart::Reasoning {
                text: String::new(),
            }
        } else {
            PartialLanguageOutputPart::Text {
                text: String::new(),
            }
        };
        self.parts.push(part);
        if reasoning {
            self.reasoning_parts.insert(id.to_string(), index);
        } else {
            self.text_parts.insert(id.to_string(), index);
        }
        Some(index)
    }

    fn push_delta(&mut self, id: &str, delta: &str, reasoning: bool) {
        let Some(index) = self.ensure_text_part(id, reasoning) else {
            return;
        };
        let current_bytes = match &self.parts[index] {
            PartialLanguageOutputPart::Text { text }
            | PartialLanguageOutputPart::Reasoning { text } => text.len(),
            PartialLanguageOutputPart::Refusal { .. }
            | PartialLanguageOutputPart::TruncatedToolCall { .. } => return,
        };
        let item_bytes = id
            .len()
            .saturating_add(current_bytes)
            .saturating_add(delta.len());
        if item_bytes > DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT {
            self.disable();
            return;
        }
        let total_bytes = self.observed_content_bytes.saturating_add(delta.len());
        if total_bytes > DEFAULT_PARTIAL_LANGUAGE_OUTPUT_TOTAL_BYTE_LIMIT {
            self.disable();
            return;
        }
        self.observed_content_bytes = total_bytes;
        match &mut self.parts[index] {
            PartialLanguageOutputPart::Text { text }
            | PartialLanguageOutputPart::Reasoning { text } => text.push_str(delta),
            PartialLanguageOutputPart::Refusal { .. }
            | PartialLanguageOutputPart::TruncatedToolCall { .. } => {}
        }
    }

    fn reserve_part(&mut self, bytes: usize) -> bool {
        if self.parts.len() >= DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_COUNT_LIMIT
            || bytes > DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT
        {
            self.disable();
            return false;
        }
        let total_bytes = self.observed_content_bytes.saturating_add(bytes);
        if total_bytes > DEFAULT_PARTIAL_LANGUAGE_OUTPUT_TOTAL_BYTE_LIMIT {
            self.disable();
            return false;
        }
        self.observed_content_bytes = total_bytes;
        true
    }

    fn finish(
        mut self,
        terminal: Option<PartialLanguageOutput>,
        error: Option<&PartialLanguageOutput>,
    ) -> Option<PartialLanguageOutput> {
        for partial in terminal.as_ref().into_iter().chain(error) {
            self.usage.reconcile_token_snapshot(partial.usage());
            self.has_usage = true;
        }
        let content = terminal
            .or_else(|| error.cloned())
            .map_or(self.parts, |partial| partial.into_parts().0);
        if content.is_empty() && !self.has_usage {
            return None;
        }
        bounded_partial(content, self.usage, self.has_usage)
    }

    fn disable(&mut self) {
        self.content_disabled = true;
        self.parts.clear();
        self.text_parts.clear();
        self.reasoning_parts.clear();
        self.observed_content_bytes = 0;
    }
}

pub(crate) fn bounded_partial(
    content: Vec<PartialLanguageOutputPart>,
    usage: Usage,
    has_usage: bool,
) -> Option<PartialLanguageOutput> {
    PartialLanguageOutput::new(content, usage.clone())
        .or_else(|error| {
            if has_usage {
                PartialLanguageOutput::new(Vec::new(), usage)
            } else {
                Err(error)
            }
        })
        .ok()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use futures::stream;
    use serde_json::json;

    use super::*;
    use crate::language::{
        LanguageCompletionReason, LanguageIncompleteReason, PartialLanguageOutputPart,
        ProviderProvenance,
    };
    use crate::provider::{ProtocolId, ProviderId, ProviderScope, ReplayDomain, ReplayDomainId};
    use crate::tool::ToolOutcome;

    #[tokio::test]
    async fn probing_replays_the_observed_events_once_across_stream_mapping() {
        let response = LanguageResponse::completed(
            vec![ContentPart::text("provider output")],
            LanguageCompletionReason::Stop,
            Usage::default(),
        )
        .unwrap();
        let source = stream::iter([
            Ok(LanguageStreamEvent::Started {
                id: None,
                model: None,
            }),
            Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(response),
            })),
        ]);
        let mut stream = established_stream(Cancellation::new(), |_| source);
        assert!(stream.take_buffered_event().is_none());
        let mut waits = Vec::new();
        let mut stream = stream
            .probe_pre_output(|first| {
                waits.push(first);
                std::future::pending::<Error>()
            })
            .await
            .unwrap()
            .with_route_context(RouteId::new("route").unwrap());
        assert_eq!(waits, [true, false]);
        assert!(matches!(
            stream.take_buffered_event(),
            Some(LanguageStreamEvent::Started { .. })
        ));
        assert!(matches!(
            stream.take_buffered_event(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                if response.output_text().as_deref() == Some("provider output")
                    && response.executed_route().map(RouteId::as_str) == Some("route")
        ));
        assert!(stream.take_buffered_event().is_none());
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn eof_without_terminal_becomes_failed_unexpected_eof() {
        let source = stream::iter(vec![
            Ok(LanguageStreamEvent::TextDelta {
                id: "text".to_string(),
                delta: "hello".to_string(),
            }),
            Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default().with_output_tokens(1_u64),
            ))),
        ]);
        let events = established_stream(Cancellation::new(), |_| source)
            .collect::<Vec<_>>()
            .await;

        assert!(matches!(
            events.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error,
                partial: Some(partial),
            })) if error.kind() == ErrorKind::UnexpectedEof
                && matches!(
                    partial.content(),
                    [PartialLanguageOutputPart::Text { text }] if text == "hello"
                )
                && partial.usage().output_tokens == crate::UsageValue::Known(1)
        ));
    }

    #[tokio::test]
    async fn route_context_is_added_to_stream_failures_without_changing_events() {
        let source = stream::iter(vec![Err(Error::new(ErrorKind::Provider, "request failed"))]);
        let events = established_stream(Cancellation::new(), |_| source)
            .with_route_context(crate::RouteId::new("production").unwrap())
            .collect::<Vec<_>>()
            .await;

        assert!(matches!(
            events.as_slice(),
            [LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. })]
                if error.context().route.as_ref().map(crate::RouteId::as_str)
                    == Some("production")
        ));
    }

    #[tokio::test]
    async fn outer_route_preserves_an_already_recorded_stream_failure_route() {
        let inner = crate::RouteId::new("inner").unwrap();
        let outer = crate::RouteId::new("outer").unwrap();
        let source = stream::iter([Err(
            Error::new(ErrorKind::Provider, "request failed").with_route(inner.clone())
        )]);
        let mut stream =
            established_stream(Cancellation::new(), |_| source).with_route_context(outer);
        assert!(matches!(
            stream.next().await,
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }))
                if error.context().route.as_ref() == Some(&inner)
        ));
    }

    #[test]
    fn lifecycle_rejects_duplicate_terminal_events() {
        let mut lifecycle = StreamLifecycle::default();
        let terminal = LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
            reason: "cancelled".to_string(),
            partial: None,
        });
        lifecycle.record(&terminal).unwrap();
        assert_eq!(
            lifecycle.record(&terminal),
            Err(StreamContractError::DuplicateTerminal)
        );
    }

    #[test]
    fn lifecycle_rejects_invalid_batches_atomically() {
        let mut lifecycle = StreamLifecycle::default();
        let events = [
            LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                reason: "cancelled".to_string(),
                partial: None,
            }),
            LanguageStreamEvent::TextDelta {
                id: "text".to_string(),
                delta: "late".to_string(),
            },
        ];

        assert_eq!(
            lifecycle.record_all(&events),
            Err(StreamContractError::EventAfterTerminal)
        );
        assert!(!lifecycle.terminal_seen());
    }

    #[test]
    fn failed_terminal_accepts_bounded_observational_partial_output() {
        let partial = PartialLanguageOutput::new(
            vec![PartialLanguageOutputPart::Text {
                text: "partial".to_string(),
            }],
            Usage::default().with_output_tokens(2_u64),
        )
        .unwrap();
        let terminal = LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error: Error::new(ErrorKind::Provider, "generation failed"),
            partial: Some(partial),
        });

        StreamLifecycle::default().record(&terminal).unwrap();
        assert!(matches!(
            terminal,
            LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                partial: Some(partial),
                ..
            }) if matches!(
                partial.content(),
                [PartialLanguageOutputPart::Text { text }] if text == "partial"
            )
        ));
    }

    #[test]
    fn completed_terminal_accepts_an_incomplete_response() {
        let response = LanguageResponse::incomplete(
            Vec::new(),
            LanguageIncompleteReason::MaxOutputTokens,
            Usage::default(),
        )
        .unwrap();
        let terminal = LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        });

        StreamLifecycle::default().record(&terminal).unwrap();
    }

    #[test]
    fn usage_events_are_explicit_snapshots_or_deltas() {
        assert_eq!(UsageUpdate::default().kind(), UsageUpdateKind::Snapshot);
        let snapshot = UsageUpdate::from(Usage::default().with_input_tokens(4_u64));
        assert_eq!(snapshot.kind(), UsageUpdateKind::Snapshot);
        assert_eq!(snapshot.usage().input_tokens, crate::UsageValue::Known(4));

        let delta = UsageUpdate::delta(Usage::default().with_output_tokens(2_u64));
        assert_eq!(delta.kind(), UsageUpdateKind::Delta);
        assert_eq!(delta.usage().output_tokens, crate::UsageValue::Known(2));

        let event = LanguageStreamEvent::Usage(snapshot.clone());
        assert!(matches!(event, LanguageStreamEvent::Usage(update) if update == snapshot));
        let decoded: UsageUpdate =
            serde_json::from_value(serde_json::to_value(delta).unwrap()).unwrap();
        assert_eq!(decoded.kind(), UsageUpdateKind::Delta);
    }

    #[tokio::test]
    async fn explicit_cancellation_is_a_terminal_event() {
        let cancellation = Cancellation::new();
        cancellation.cancel();
        let source = stream::pending::<Result<LanguageStreamEvent, Error>>();
        let events = established_stream(cancellation, |_| source)
            .collect::<Vec<_>>()
            .await;

        assert!(matches!(
            events.as_slice(),
            [LanguageStreamEvent::Terminal(
                StreamTerminal::Cancelled { .. }
            )]
        ));
    }

    #[tokio::test]
    async fn post_establishment_error_is_a_failed_terminal_event() {
        let source = stream::iter(vec![
            Ok(LanguageStreamEvent::ReasoningDelta {
                id: "reasoning".to_string(),
                delta: "partial reasoning".to_string(),
            }),
            Err(Error::new(ErrorKind::Transport, "connection reset")),
        ]);
        let events = established_stream(Cancellation::new(), |_| source)
            .collect::<Vec<_>>()
            .await;

        assert!(matches!(
            events.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error,
                partial: Some(partial),
            })) if error.kind() == ErrorKind::Transport
                && matches!(
                    partial.content(),
                    [PartialLanguageOutputPart::Reasoning { text }]
                        if text == "partial reasoning"
                )
        ));
    }

    #[tokio::test]
    async fn cancelled_source_error_preserves_the_cancelled_terminal_kind() {
        let source = stream::iter(vec![Err(Error::cancelled("provider cancelled"))]);
        let events = established_stream(Cancellation::new(), |_| source)
            .collect::<Vec<_>>()
            .await;

        assert!(matches!(
            events.as_slice(),
            [LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { reason, .. })]
                if reason == "provider cancelled"
        ));
    }

    #[tokio::test]
    async fn cancelled_source_error_reconciles_its_partial_with_observed_usage() {
        let partial = PartialLanguageOutput::new(
            vec![PartialLanguageOutputPart::Text {
                text: "source partial".into(),
            }],
            Usage::default().with_output_tokens(3),
        )
        .unwrap();
        let source = stream::iter([
            Ok(LanguageStreamEvent::Usage(UsageUpdate::delta(
                Usage::default().with_input_tokens(0),
            ))),
            Err(Error::cancelled("provider cancelled").with_partial(partial)),
        ]);
        let mut stream = established_stream(Cancellation::new(), |_| source);
        assert!(matches!(
            stream.next().await,
            Some(LanguageStreamEvent::Usage(_))
        ));
        assert!(matches!(
            stream.next().await,
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                partial: Some(partial), ..
            })) if partial.output_text().as_deref() == Some("source partial")
                && partial.usage().input_tokens_opt() == Some(0)
                && partial.usage().output_tokens_opt() == Some(3)
                && partial.usage().total_tokens_opt().is_none()
        ));
    }

    #[tokio::test]
    async fn failed_terminal_reconciles_all_usage_sources_without_replacing_terminal_content() {
        let terminal_partial = PartialLanguageOutput::new(
            vec![PartialLanguageOutputPart::Text {
                text: "terminal partial".into(),
            }],
            Usage::default().with_output_tokens(4),
        )
        .unwrap();
        let error_partial =
            PartialLanguageOutput::new(Vec::new(), Usage::default().with_cache_read_tokens(2))
                .unwrap();
        let source = stream::iter([
            Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default().with_input_tokens(6).with_output_tokens(5),
            ))),
            Ok(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error: Error::new(ErrorKind::Provider, "failure").with_partial(error_partial),
                partial: Some(terminal_partial),
            })),
        ]);
        let mut stream = established_stream(Cancellation::new(), |_| source);
        assert!(matches!(
            stream.next().await,
            Some(LanguageStreamEvent::Usage(_))
        ));
        assert!(matches!(
            stream.next().await,
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                partial: Some(partial), ..
            })) if partial.output_text().as_deref() == Some("terminal partial")
                && partial.usage().input_tokens_opt() == Some(6)
                && partial.usage().output_tokens_opt() == Some(5)
                && partial.usage().cache_read_tokens_opt() == Some(2)
        ));
    }

    #[test]
    fn partial_observation_bounds_retained_ids_and_does_not_store_provider_usage() {
        let mut per_item = PartialObservation::default();
        per_item.observe(
            &LanguageStreamEvent::TextDelta {
                id: "a".repeat(DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT),
                delta: "over limit including id".into(),
            },
            false,
        );
        assert!(per_item.content_disabled);
        assert!(per_item.text_parts.is_empty());

        let mut total = PartialObservation {
            observed_content_bytes: DEFAULT_PARTIAL_LANGUAGE_OUTPUT_TOTAL_BYTE_LIMIT - 1,
            ..PartialObservation::default()
        };
        total.observe(
            &LanguageStreamEvent::ReasoningStart { id: "id".into() },
            false,
        );
        assert!(total.content_disabled);
        assert!(total.reasoning_parts.is_empty());
        for kind in [UsageUpdateKind::Snapshot, UsageUpdateKind::Delta] {
            total.observe(
                &LanguageStreamEvent::Usage(UsageUpdate::new(
                    kind,
                    Usage::default()
                        .with_output_tokens(2)
                        .with_provider_value("private", json!({"payload": true})),
                )),
                false,
            );
            assert!(total.usage.provider.is_empty());
        }
        let partial = total.finish(None, None).unwrap();
        assert!(partial.content().is_empty());
        assert_eq!(partial.usage().output_tokens_opt(), Some(4));
    }

    #[test]
    fn event_debug_redacts_payloads_and_terminal_diagnostics() {
        let secret = "private-stream-fixture";
        let id = secret.to_owned();
        let delta = secret.to_owned();
        let events = [
            LanguageStreamEvent::TextDelta {
                id: id.clone(),
                delta: delta.clone(),
            },
            LanguageStreamEvent::ReasoningDelta {
                id: id.clone(),
                delta: delta.clone(),
            },
            LanguageStreamEvent::ToolInputDelta { id, delta },
            LanguageStreamEvent::Refusal {
                reason: Some(secret.into()),
            },
            LanguageStreamEvent::ToolResult(ToolResult {
                call_id: secret.into(),
                name: "result".into(),
                outcome: ToolOutcome::Success {
                    value: json!({"content": secret}),
                },
            }),
            LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                reason: secret.into(),
                partial: None,
            }),
            LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error: Error::new(ErrorKind::Provider, secret),
                partial: None,
            }),
            LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(
                    LanguageResponse::incomplete(
                        vec![ContentPart::text(secret)],
                        LanguageIncompleteReason::Other(secret.into()),
                        Usage::default(),
                    )
                    .unwrap(),
                ),
            }),
        ];
        for (event, variant) in events.iter().zip([
            "TextDelta",
            "ReasoningDelta",
            "ToolInputDelta",
            "Refusal",
            "ToolResult",
            "Cancelled",
            "Failed",
            "Completed",
        ]) {
            let debug = format!("{event:?}");
            assert!(debug.contains(variant));
            assert!(!debug.contains(secret), "{debug}");
        }
    }

    #[tokio::test]
    async fn provider_tool_results_are_first_class_stream_events() {
        let result = ToolResult {
            call_id: "call_1".to_string(),
            name: "web_search".to_string(),
            outcome: ToolOutcome::Success {
                value: json!({"answer": 42}),
            },
        };
        let source = stream::iter(vec![
            Ok(LanguageStreamEvent::ToolResult(result)),
            Ok(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                reason: "test complete".to_string(),
                partial: None,
            })),
        ]);
        let events = established_stream(Cancellation::new(), |_| source)
            .collect::<Vec<_>>()
            .await;

        assert!(matches!(
            events.first(),
            Some(LanguageStreamEvent::ToolResult(result))
                if result.call_id == "call_1" && result.name == "web_search"
        ));
    }

    #[tokio::test]
    async fn opaque_events_preserve_provider_provenance() {
        let scope = ProviderScope::new(ProviderId::new("openai").unwrap())
            .with_protocol(ProtocolId::new("responses").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("openai-public-api").unwrap(),
            ));
        let item = OpaqueProviderItem::new(
            ProviderProvenance::from_scope(&scope, ModelId::new("future:model").unwrap()).unwrap(),
            "reasoning.encrypted",
            json!({"encrypted_content": "opaque"}),
        )
        .unwrap();
        let source = stream::iter(vec![
            Ok(LanguageStreamEvent::ProviderOpaque(item)),
            Ok(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                reason: "test complete".to_string(),
                partial: None,
            })),
        ]);
        let events = established_stream(Cancellation::new(), |_| source)
            .collect::<Vec<_>>()
            .await;

        assert!(matches!(
            events.first(),
            Some(LanguageStreamEvent::ProviderOpaque(item))
                if item.provenance().protocol().as_str() == "responses"
                    && item.provenance().model().as_str() == "future:model"
        ));
    }

    #[tokio::test]
    async fn consumer_drop_releases_the_source_without_fabricating_an_event() {
        struct DropMarker(Arc<AtomicBool>);
        impl Drop for DropMarker {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let marker = DropMarker(dropped.clone());
        let source = async_stream::stream! {
            let _marker = marker;
            yield Ok(LanguageStreamEvent::TextDelta {
                id: "text".to_string(),
                delta: "a".to_string(),
            });
            std::future::pending::<()>().await;
        };
        let mut stream = established_stream(Cancellation::new(), |_| source);
        assert!(stream.next().await.is_some());
        drop(stream);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn canonical_terminal_releases_the_source_before_the_consumer_polls_again() {
        let response = LanguageResponse::incomplete(
            Vec::new(),
            LanguageIncompleteReason::MaxOutputTokens,
            Usage::default(),
        )
        .unwrap();
        for terminal in [
            StreamTerminal::Completed {
                response: Box::new(response),
            },
            StreamTerminal::Failed {
                error: Error::new(ErrorKind::Provider, "failure"),
                partial: None,
            },
            StreamTerminal::Cancelled {
                reason: "cancelled".into(),
                partial: None,
            },
        ] {
            let marker = Arc::new(());
            let upstream_marker = Arc::clone(&marker);
            let mut stream = established_stream(Cancellation::new(), |_| {
                async_stream::stream! {
                    let _marker = upstream_marker;
                    yield Ok(LanguageStreamEvent::Terminal(terminal));
                    std::future::pending::<()>().await;
                }
            });
            assert_eq!(Arc::strong_count(&marker), 2);
            assert!(matches!(
                stream.next().await,
                Some(LanguageStreamEvent::Terminal(_))
            ));
            assert_eq!(Arc::strong_count(&marker), 1);
        }
    }

    #[tokio::test]
    async fn consumer_drop_cancels_only_the_stream_child() {
        let parent = Cancellation::new();
        let cancelled = Arc::new(AtomicBool::new(false));
        let observed = cancelled.clone();
        let stream = established_stream(parent.clone(), move |stream_cancellation| {
            tokio::spawn(async move {
                stream_cancellation.cancelled().await;
                observed.store(true, Ordering::SeqCst);
            });
            stream::pending::<Result<LanguageStreamEvent, Error>>()
        });

        drop(stream);
        tokio::task::yield_now().await;

        assert!(!parent.is_cancelled());
        assert!(cancelled.load(Ordering::SeqCst));
    }
}
