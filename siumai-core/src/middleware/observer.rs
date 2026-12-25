use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tracing::{Instrument, Level, Span, field};

use crate::{
    CallOptions, Error, ErrorKind, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageRequest, LanguageResponse, LanguageStream, LanguageStreamEvent, LanguageTermination,
    ModelDescriptor, ModelId, PartialLanguageOutput, StreamTerminal, Usage,
};

use super::{LanguageModelMiddleware, NextGenerate, NextStream};

/// The outcome of a language call as observed at the middleware's position in
/// the stack. Successful calls carry the response's usage, which can include
/// unknown counts. Failed or cancelled calls can carry usage observed so far.
#[derive(Clone)]
#[non_exhaustive]
pub struct TelemetryEvent {
    /// Descriptor of the target model.
    pub descriptor: ModelDescriptor,
    /// Whether the call used streaming (`true`) or buffered generation (`false`).
    pub is_stream: bool,
    /// Total wall-clock elapsed time for the call.
    pub elapsed: Duration,
    /// Latency to the first non-empty stream delta, if observed.
    pub time_to_first_token: Option<Duration>,
    /// Final or partial usage recorded for the call, if available.
    pub usage: Option<Usage>,
    /// Terminal completion or incompleteness outcome, if the call completed.
    pub termination: Option<LanguageTermination>,
    /// Failure classification if the call ended in an error or cancellation.
    pub error_kind: Option<ErrorKind>,
    /// `true` when the call terminated due to cancellation.
    pub cancelled: bool,
}

impl fmt::Debug for TelemetryEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TelemetryEvent")
            .field("provider", self.descriptor.provider())
            .field("family", &self.descriptor.family())
            .field("is_stream", &self.is_stream)
            .field("elapsed", &self.elapsed)
            .field("time_to_first_token", &self.time_to_first_token)
            .field("has_usage", &self.usage.is_some())
            .field("termination", &self.termination.as_ref().map(finish_reason))
            .field("error_kind", &self.error_kind)
            .field("cancelled", &self.cancelled)
            .finish_non_exhaustive()
    }
}

/// Observe completed, failed, and cancelled calls for host metrics.
///
/// The callback runs inline once when a call finishes or when an in-progress
/// call or stream is dropped. It should return promptly and avoid panicking.
/// Place the layer inside a cache to observe calls that reach the model, or
/// outside it to observe the host's logical calls, including replayed usage.
#[derive(Clone)]
pub struct TelemetryMiddleware {
    callback: Arc<dyn Fn(TelemetryEvent) + Send + Sync>,
}

impl TelemetryMiddleware {
    /// Create a telemetry middleware that invokes `callback` once per finished call.
    pub fn new(callback: impl Fn(TelemetryEvent) + Send + Sync + 'static) -> Self {
        Self {
            callback: Arc::new(callback),
        }
    }

    fn observe(
        &self,
        descriptor: ModelDescriptor,
        is_stream: bool,
    ) -> CallObserver<impl FnOnce(CallOutcome<'_>) + Send + 'static> {
        let callback = Arc::clone(&self.callback);
        CallObserver::new(move |outcome: CallOutcome<'_>| {
            callback(TelemetryEvent {
                descriptor,
                is_stream,
                elapsed: outcome.elapsed,
                time_to_first_token: outcome.time_to_first_token,
                usage: outcome.usage(),
                termination: outcome.termination.cloned(),
                error_kind: outcome.error_kind,
                cancelled: outcome.error_kind == Some(ErrorKind::Cancelled),
            });
        })
    }
}

impl fmt::Debug for TelemetryMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TelemetryMiddleware")
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl LanguageModelMiddleware for TelemetryMiddleware {
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, Error> {
        let mut observer = self.observe(next.descriptor().clone(), false);
        let result = next.run(request, options).await;
        observer.observe_generate(&result);
        result
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let observer = self.observe(next.descriptor().clone(), true);
        observer.observe_stream(next.run(request, options).await)
    }
}

/// Emits sanitized `tracing` spans and events using GenAI semantic attributes.
/// Stream latency to first token is measured at the first non-empty text,
/// reasoning, or tool-input delta observed by this layer.
/// `gen_ai.response.finish_reasons` is formatted as a single-element array
/// when a model response supplies a termination outcome. By default, the
/// response model is recorded only when it matches the requested model; call
/// [`Self::with_upstream_response_model`] to opt into recording resolved
/// upstream snapshot identifiers.
#[derive(Debug, Clone, Copy, Default)]
pub struct TracingMiddleware {
    record_upstream_response_model: bool,
}

impl TracingMiddleware {
    /// Create a tracing middleware with default sanitized GenAI span attributes.
    pub const fn new() -> Self {
        Self {
            record_upstream_response_model: false,
        }
    }

    /// Record upstream-reported `gen_ai.response.model` values even when they
    /// differ from the requested model (for example alias-to-snapshot resolution).
    pub const fn with_upstream_response_model(mut self, enabled: bool) -> Self {
        self.record_upstream_response_model = enabled;
        self
    }
}

#[async_trait]
impl LanguageModelMiddleware for TracingMiddleware {
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, Error> {
        let (span, mut observer) = trace_call(
            next.descriptor().clone(),
            false,
            self.record_upstream_response_model,
        );
        let result = next.run(request, options).instrument(span).await;
        observer.observe_generate(&result);
        result
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let (span, observer) = trace_call(
            next.descriptor().clone(),
            true,
            self.record_upstream_response_model,
        );
        observer.observe_stream(next.run(request, options).instrument(span).await)
    }
}

fn trace_call(
    descriptor: ModelDescriptor,
    is_stream: bool,
    record_upstream_response_model: bool,
) -> (
    Span,
    CallObserver<impl FnOnce(CallOutcome<'_>) + Send + 'static>,
) {
    let span = tracing::info_span!(
        target: "siumai::language",
        "gen_ai.chat",
        gen_ai.operation.name = "chat",
        gen_ai.provider.name = descriptor.provider().as_str(),
        gen_ai.request.model = descriptor.model().as_str(),
        gen_ai.response.model = field::Empty,
        gen_ai.response.finish_reasons = field::Empty,
        gen_ai.usage.input_tokens = field::Empty,
        gen_ai.usage.output_tokens = field::Empty,
        gen_ai.usage.reasoning.output_tokens = field::Empty,
        gen_ai.usage.cache_read.input_tokens = field::Empty,
        gen_ai.usage.cache_creation.input_tokens = field::Empty,
        siumai.api_mode = descriptor.api_mode().unwrap_or("default"),
        siumai.is_stream = is_stream,
        siumai.elapsed_ms = field::Empty,
        siumai.ttft_ms = field::Empty,
        error.type = field::Empty,
    );
    let report_span = span.clone();
    let observer = CallObserver::new(move |outcome: CallOutcome<'_>| {
        trace_outcome(
            &report_span,
            &descriptor,
            is_stream,
            record_upstream_response_model,
            outcome,
        );
    });
    (span, observer)
}

fn trace_outcome(
    span: &Span,
    descriptor: &ModelDescriptor,
    is_stream: bool,
    record_upstream_response_model: bool,
    outcome: CallOutcome<'_>,
) {
    let response_model = outcome
        .response_model
        .filter(|&model| record_upstream_response_model || model == descriptor.model())
        .map(ModelId::as_str);
    let finish = outcome
        .termination
        .map(|termination| field::debug([finish_reason(termination)]));
    let input_tokens = outcome.tokens(Usage::input_tokens_opt);
    let output_tokens = outcome.tokens(Usage::output_tokens_opt);
    let reasoning_tokens = outcome.tokens(Usage::reasoning_tokens_opt);
    let cache_read_tokens = outcome.tokens(Usage::cache_read_tokens_opt);
    let cache_creation_tokens = outcome.tokens(Usage::cache_write_tokens_opt);
    let elapsed_ms = outcome.elapsed.as_secs_f64() * 1_000.0;
    let ttft_ms = outcome
        .time_to_first_token
        .map(|time| time.as_secs_f64() * 1_000.0);
    let error_type = outcome.error_kind.map(field::debug);
    span.record("gen_ai.response.model", response_model);
    span.record("gen_ai.response.finish_reasons", finish.as_ref());
    span.record("gen_ai.usage.input_tokens", input_tokens);
    span.record("gen_ai.usage.output_tokens", output_tokens);
    span.record("gen_ai.usage.reasoning.output_tokens", reasoning_tokens);
    span.record("gen_ai.usage.cache_read.input_tokens", cache_read_tokens);
    span.record(
        "gen_ai.usage.cache_creation.input_tokens",
        cache_creation_tokens,
    );
    span.record("siumai.elapsed_ms", elapsed_ms);
    span.record("siumai.ttft_ms", ttft_ms);
    span.record("error.type", error_type.as_ref());

    macro_rules! emit {
        ($level:expr) => {{
            tracing::event!(
                target: "siumai::language",
                parent: span,
                $level,
                gen_ai.operation.name = "chat",
                gen_ai.provider.name = descriptor.provider().as_str(),
                gen_ai.request.model = descriptor.model().as_str(),
                gen_ai.response.model = response_model,
                gen_ai.response.finish_reasons = finish.as_ref(),
                gen_ai.usage.input_tokens = input_tokens,
                gen_ai.usage.output_tokens = output_tokens,
                gen_ai.usage.reasoning.output_tokens = reasoning_tokens,
                gen_ai.usage.cache_read.input_tokens = cache_read_tokens,
                gen_ai.usage.cache_creation.input_tokens = cache_creation_tokens,
                siumai.api_mode = descriptor.api_mode().unwrap_or("default"),
                siumai.is_stream = is_stream,
                siumai.elapsed_ms = elapsed_ms,
                siumai.ttft_ms = ttft_ms,
                error.type = error_type,
                "language call finished"
            );
        }};
    }

    match outcome.error_kind {
        None | Some(ErrorKind::Cancelled) => emit!(Level::INFO),
        Some(_) => emit!(Level::WARN),
    }
}

fn finish_reason(termination: &LanguageTermination) -> &'static str {
    match termination {
        LanguageTermination::Completed(LanguageCompletionReason::Stop) => "stop",
        LanguageTermination::Completed(LanguageCompletionReason::ToolCalls) => "tool_calls",
        LanguageTermination::Completed(LanguageCompletionReason::Refusal) => "refusal",
        LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens) => "length",
        LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter) => {
            "content_filter"
        }
        LanguageTermination::Completed(LanguageCompletionReason::Other(_))
        | LanguageTermination::Incomplete(LanguageIncompleteReason::Other(_)) => "other",
    }
}

struct CallOutcome<'a> {
    elapsed: Duration,
    time_to_first_token: Option<Duration>,
    reported_usage: Option<&'a Usage>,
    reconciled_usage: Option<&'a Usage>,
    termination: Option<&'a LanguageTermination>,
    response_model: Option<&'a ModelId>,
    error_kind: Option<ErrorKind>,
}

impl CallOutcome<'_> {
    fn tokens(&self, read: impl Fn(&Usage) -> Option<u64>) -> Option<u64> {
        self.reconciled_usage.and_then(read)
    }

    fn usage(&self) -> Option<Usage> {
        let mut usage = self.reconciled_usage?.clone();
        if let Some(reported) = self.reported_usage {
            usage.provider.clone_from(&reported.provider);
        }
        Some(usage)
    }
}

struct CallObserver<F: FnOnce(CallOutcome<'_>)> {
    report: Option<F>,
    started: Instant,
    time_to_first_token: Option<Duration>,
    model: Option<ModelId>,
    usage: Option<Usage>,
}

impl<F: FnOnce(CallOutcome<'_>)> CallObserver<F> {
    fn new(report: F) -> Self {
        Self {
            report: Some(report),
            started: Instant::now(),
            time_to_first_token: None,
            model: None,
            usage: None,
        }
    }

    fn observe_generate(&mut self, result: &Result<LanguageResponse, Error>) {
        self.finish(
            result
                .as_ref()
                .map_err(|error| (error.kind(), error.partial())),
        );
    }

    fn observe_stream(
        mut self,
        result: Result<LanguageStream, Error>,
    ) -> Result<LanguageStream, Error>
    where
        F: Send + 'static,
    {
        match result {
            Ok(stream) => Ok(stream.map_events(move |event| {
                self.observe_event(&event);
                event
            })),
            Err(error) => {
                self.finish(Err((error.kind(), error.partial())));
                Err(error)
            }
        }
    }

    fn observe_event(&mut self, event: &LanguageStreamEvent) {
        match event {
            LanguageStreamEvent::Started {
                model: Some(model), ..
            } => self.model = Some(model.clone()),
            LanguageStreamEvent::TextDelta { delta, .. }
            | LanguageStreamEvent::ReasoningDelta { delta, .. }
            | LanguageStreamEvent::ToolInputDelta { delta, .. }
                if !delta.is_empty() =>
            {
                self.time_to_first_token
                    .get_or_insert_with(|| self.started.elapsed());
            }
            LanguageStreamEvent::Usage(update) => {
                update.merge_token_counts(self.usage.get_or_insert_with(Usage::default))
            }
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                self.finish(Ok(response));
            }
            LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }) => {
                if let Some(error_partial) = error.partial() {
                    self.reconcile_usage(error_partial.usage());
                }
                self.finish(Err((error.kind(), partial.as_ref())));
            }
            LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { partial, .. }) => {
                self.finish(Err((ErrorKind::Cancelled, partial.as_ref())));
            }
            _ => {}
        }
    }

    fn reconcile_usage(&mut self, usage: &Usage) {
        self.usage
            .get_or_insert_with(Usage::default)
            .reconcile_token_snapshot(usage);
    }

    fn finish(
        &mut self,
        result: Result<&LanguageResponse, (ErrorKind, Option<&PartialLanguageOutput>)>,
    ) {
        let Some(report) = self.report.take() else {
            return;
        };
        let (reported_usage, termination, response_model, error_kind) = match result {
            Ok(response) => (
                Some(response.usage()),
                Some(response.termination()),
                response.model(),
                None,
            ),
            Err((kind, partial)) => (
                partial.map(PartialLanguageOutput::usage),
                None,
                None,
                Some(kind),
            ),
        };
        if let Some(usage) = reported_usage {
            self.reconcile_usage(usage);
        }
        report(CallOutcome {
            elapsed: self.started.elapsed(),
            time_to_first_token: self.time_to_first_token,
            reported_usage,
            reconciled_usage: self.usage.as_ref(),
            termination,
            response_model: response_model.or(self.model.as_ref()),
            error_kind,
        });
    }
}

impl<F: FnOnce(CallOutcome<'_>)> Drop for CallObserver<F> {
    fn drop(&mut self) {
        // A callback panicking during an existing unwind would abort the process.
        if !std::thread::panicking() {
            self.finish(Err((ErrorKind::Cancelled, None)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UsageUpdate;

    #[test]
    fn failed_stream_observer_merges_usage_from_both_partials_and_events() {
        let mut result = None;
        {
            let mut observer = CallObserver::new(|outcome: CallOutcome<'_>| {
                result = outcome.usage();
            });
            observer.observe_event(&LanguageStreamEvent::Usage(UsageUpdate::delta(
                Usage::default().with_input_tokens(0),
            )));
            observer.observe_event(&LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error: Error::new(ErrorKind::Provider, "failed").with_partial(
                    PartialLanguageOutput::new(
                        Vec::new(),
                        Usage::default().with_cache_write_tokens(2),
                    )
                    .unwrap(),
                ),
                partial: Some(
                    PartialLanguageOutput::new(Vec::new(), Usage::default().with_output_tokens(3))
                        .unwrap(),
                ),
            }));
        }
        let usage = result.unwrap();
        assert_eq!(usage.input_tokens_opt(), Some(0));
        assert_eq!(usage.output_tokens_opt(), Some(3));
        assert_eq!(usage.cache_write_tokens_opt(), Some(2));
        assert_eq!(usage.total_tokens_opt(), None);
    }
}
