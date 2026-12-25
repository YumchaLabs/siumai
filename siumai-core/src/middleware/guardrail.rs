use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;

use crate::stream::bounded_partial;
use crate::{
    CallOptions, ContentPart, Error, ErrorKind, LanguageIncompleteReason, LanguageRequest,
    LanguageResponse, LanguageStream, LanguageStreamEvent, ModelDescriptor, PartialLanguageOutput,
    PartialLanguageOutputPart, StreamTerminal, Usage,
};

use super::{LanguageModelMiddleware, NextGenerate, NextStream};

const MAX_STREAM_TEXT_BYTES: usize = 64 * 1024;

/// A host guardrail's verdict. Rejection reasons are private to the host
/// policy. Model calls return a fixed diagnostic identifying the policy stage.
#[derive(Clone, PartialEq, Eq)]
pub enum GuardrailDecision {
    /// Permit the request or output to proceed.
    Allow,
    /// Block the request or output with an internal host-side reason.
    Reject {
        /// Host-private explanation (never leaked into default diagnostics).
        reason: String,
    },
}

impl fmt::Debug for GuardrailDecision {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Allow => formatter.write_str("Allow"),
            Self::Reject { .. } => formatter.debug_struct("Reject").finish_non_exhaustive(),
        }
    }
}

type RequestHook = dyn Fn(&LanguageRequest, &ModelDescriptor) -> GuardrailDecision + Send + Sync;
type ResponseHook = dyn Fn(&LanguageResponse, &ModelDescriptor) -> GuardrailDecision + Send + Sync;
type StreamTextHook = dyn Fn(&str, &ModelDescriptor) -> GuardrailDecision + Send + Sync;

/// Apply host policy before a request and before returning a response.
///
/// Streaming deltas are forwarded as they arrive. Response and text hooks
/// gate the terminal response. Failed and cancelled calls retain partial text
/// only when it can be checked by an applicable output hook. Otherwise the
/// partial retains only portable token counts.
#[derive(Clone, Default)]
pub struct GuardrailMiddleware {
    before_request: Option<Arc<RequestHook>>,
    after_response: Option<Arc<ResponseHook>>,
    after_stream_text: Option<Arc<StreamTextHook>>,
}

impl GuardrailMiddleware {
    /// Start building a [`GuardrailMiddleware`] with request and/or output hooks.
    pub fn builder() -> GuardrailMiddlewareBuilder {
        GuardrailMiddlewareBuilder::default()
    }

    fn has_output_policy(&self) -> bool {
        self.after_response.is_some() || self.after_stream_text.is_some()
    }

    fn output_policy<'a>(
        &'a self,
        descriptor: &'a ModelDescriptor,
        is_stream: bool,
    ) -> OutputPolicy<'a> {
        OutputPolicy {
            descriptor,
            response: self.after_response.as_deref(),
            stream_text: self.after_stream_text.as_deref().filter(|_| is_stream),
        }
    }
}

impl fmt::Debug for GuardrailMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GuardrailMiddleware")
            .field("before_request", &self.before_request.is_some())
            .field("after_response", &self.after_response.is_some())
            .field("after_stream_text", &self.after_stream_text.is_some())
            .finish()
    }
}

/// Configure the optional guardrail hooks.
#[derive(Debug, Default)]
pub struct GuardrailMiddlewareBuilder(GuardrailMiddleware);

impl GuardrailMiddlewareBuilder {
    /// Inspect each outgoing [`LanguageRequest`] before calling the model.
    pub fn before_request(
        mut self,
        hook: impl Fn(&LanguageRequest, &ModelDescriptor) -> GuardrailDecision + Send + Sync + 'static,
    ) -> Self {
        self.0.before_request = Some(Arc::new(hook));
        self
    }

    /// Inspect the final response from either generation mode. Bounded partial
    /// text on a failed call is presented as an incomplete response.
    pub fn after_response(
        mut self,
        hook: impl Fn(&LanguageResponse, &ModelDescriptor) -> GuardrailDecision + Send + Sync + 'static,
    ) -> Self {
        self.0.after_response = Some(Arc::new(hook));
        self
    }

    /// Inspect streamed text at termination, including simulated streams.
    /// When terminal text differs from the observed deltas, check both.
    /// Completed streams exceeding 64 KiB of text end with a `ResponseLimit` failure.
    pub fn after_stream_text(
        mut self,
        hook: impl Fn(&str, &ModelDescriptor) -> GuardrailDecision + Send + Sync + 'static,
    ) -> Self {
        self.0.after_stream_text = Some(Arc::new(hook));
        self
    }

    /// Finalize the configured [`GuardrailMiddleware`].
    pub fn build(self) -> GuardrailMiddleware {
        self.0
    }
}

#[async_trait]
impl LanguageModelMiddleware for GuardrailMiddleware {
    fn requires_uncached_response(&self) -> bool {
        self.before_request.is_some() || self.has_output_policy()
    }

    fn transform_request(
        &self,
        request: LanguageRequest,
        options: CallOptions,
        model: &ModelDescriptor,
    ) -> Result<(LanguageRequest, CallOptions), Error> {
        if let Some(hook) = &self.before_request {
            allow(
                hook(&request, model),
                "guardrail rejected the language request",
            )?;
        }
        Ok((request, options))
    }

    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, Error> {
        let output = self.output_policy(next.model.descriptor(), next.is_simulated_stream());
        let response = match next.run(request, options).await {
            Ok(response) => response,
            Err(mut error) if self.has_output_policy() && error.partial().is_some() => {
                let partial = output.filter_partial(error.take_partial(), Some(""), None);
                if let Some(partial) = partial {
                    error = error.with_partial(partial);
                }
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        output
            .check_response(&response, Some(""))
            .map_err(|error| {
                if let Some(partial) = usage_only(reconciled_usage(None, response.usage())) {
                    error.with_partial(partial)
                } else {
                    error
                }
            })?;
        Ok(response)
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        if !self.has_output_policy() {
            return next.run(request, options).await;
        }
        let descriptor = next.descriptor().clone();
        let upstream = next.run(request, options).await.map_err(|error| {
            self.output_policy(&descriptor, true)
                .filter_error_partial(error, Some(""), None)
        })?;

        let guardrail = self.clone();
        let mut accumulated = Some(String::new());
        let mut observed_usage = None;
        let guarded = upstream.map_events(move |event| match event {
            LanguageStreamEvent::TextDelta { ref delta, .. } => {
                if let Some(text) = &mut accumulated
                    && !append_text(text, delta)
                {
                    accumulated = None;
                }
                event
            }
            LanguageStreamEvent::Usage(ref update) => {
                update.merge_token_counts(observed_usage.get_or_insert_with(Usage::default));
                event
            }
            LanguageStreamEvent::Terminal(terminal) => {
                let output = guardrail.output_policy(&descriptor, true);
                let text = accumulated.as_deref();
                let usage = observed_usage.as_ref();
                let terminal = match terminal {
                    StreamTerminal::Completed { response } => {
                        match output.check_response(&response, text) {
                            Ok(()) => StreamTerminal::Completed { response },
                            Err(error) => StreamTerminal::Failed {
                                error,
                                partial: usage_only(reconciled_usage(usage, response.usage())),
                            },
                        }
                    }
                    StreamTerminal::Failed { error, partial } => {
                        let mut counts = observed_usage.clone();
                        for partial in error.partial().into_iter().chain(partial.as_ref()) {
                            counts
                                .get_or_insert_with(Usage::default)
                                .reconcile_token_snapshot(partial.usage());
                        }
                        let partial = output.filter_partial(partial, text, counts.as_ref());
                        let error = output.filter_error_partial(error, text, counts.as_ref());
                        StreamTerminal::Failed { error, partial }
                    }
                    StreamTerminal::Cancelled { reason, partial } => StreamTerminal::Cancelled {
                        reason,
                        partial: output.filter_partial(partial, text, usage),
                    },
                };
                LanguageStreamEvent::Terminal(terminal)
            }
            _ => event,
        });
        Ok(guarded.restrict_partial_text())
    }
}

struct OutputPolicy<'a> {
    descriptor: &'a ModelDescriptor,
    response: Option<&'a ResponseHook>,
    stream_text: Option<&'a StreamTextHook>,
}

impl OutputPolicy<'_> {
    fn check_response(
        &self,
        response: &LanguageResponse,
        accumulated: Option<&str>,
    ) -> Result<(), Error> {
        if let Some(hook) = self.response {
            self.check_response_hook(hook, response)?;
        }
        if let Some(hook) = self.stream_text {
            let accumulated = accumulated.ok_or_else(stream_text_limit)?;
            let terminal_text = bounded_text(response.text_parts())?;
            self.check_stream_text(hook, accumulated, terminal_text.as_deref())?;
        }
        Ok(())
    }

    fn check_response_hook(
        &self,
        hook: &ResponseHook,
        response: &LanguageResponse,
    ) -> Result<(), Error> {
        allow(
            hook(response, self.descriptor),
            "guardrail rejected the language response",
        )
    }

    fn check_stream_text(
        &self,
        hook: &StreamTextHook,
        accumulated: &str,
        terminal: Option<&str>,
    ) -> Result<(), Error> {
        let check = |text| {
            allow(
                hook(text, self.descriptor),
                "guardrail rejected the streamed text",
            )
        };
        if let Some(terminal) = terminal
            && !accumulated.is_empty()
            && accumulated != terminal
        {
            check(accumulated)?;
        }
        check(terminal.unwrap_or(accumulated))
    }

    fn permits_partial(&self, partial: &PartialLanguageOutput, accumulated: Option<&str>) -> bool {
        let Some(accumulated) = accumulated else {
            return false;
        };
        if self.response.is_none() && self.stream_text.is_none() {
            return false;
        }
        // Only the canonical text of an interrupted response can be checked here.
        if partial
            .content()
            .iter()
            .any(|part| !matches!(part, PartialLanguageOutputPart::Text { .. }))
        {
            return false;
        }
        let Ok(Some(text)) = bounded_text(partial.text_parts()) else {
            return false;
        };
        if let Some(hook) = self.response {
            let Ok(response) = LanguageResponse::incomplete(
                partial.text_parts().map(ContentPart::text).collect(),
                LanguageIncompleteReason::Other("interrupted".to_owned()),
                partial.usage().clone(),
            ) else {
                return false;
            };
            if self.check_response_hook(hook, &response).is_err() {
                return false;
            }
        }
        match self.stream_text {
            Some(hook) => self
                .check_stream_text(hook, accumulated, Some(&text))
                .is_ok(),
            None => true,
        }
    }

    fn filter_partial(
        &self,
        partial: Option<PartialLanguageOutput>,
        text: Option<&str>,
        usage: Option<&Usage>,
    ) -> Option<PartialLanguageOutput> {
        match partial {
            Some(partial) if self.permits_partial(&partial, text) => {
                let counts = reconciled_usage(usage, partial.usage());
                if &counts == partial.usage() {
                    Some(partial)
                } else {
                    bounded_partial(partial.into_parts().0, counts, true)
                }
            }
            Some(partial) => usage_only(reconciled_usage(usage, partial.usage())),
            None => usage
                .cloned()
                .or_else(|| text.is_none().then(Usage::default))
                .and_then(usage_only),
        }
    }

    fn filter_error_partial(
        &self,
        mut error: Error,
        text: Option<&str>,
        usage: Option<&Usage>,
    ) -> Error {
        if let Some(partial) = error.take_partial()
            && let Some(partial) = self.filter_partial(Some(partial), text, usage)
        {
            return error.with_partial(partial);
        }
        error
    }
}

fn allow(decision: GuardrailDecision, message: &'static str) -> Result<(), Error> {
    match decision {
        GuardrailDecision::Allow => Ok(()),
        GuardrailDecision::Reject { .. } => Err(Error::invalid_input(message)),
    }
}

fn bounded_text<'a>(parts: impl Iterator<Item = &'a str>) -> Result<Option<String>, Error> {
    let mut text = None;
    for part in parts {
        if !append_text(text.get_or_insert_with(String::new), part) {
            return Err(stream_text_limit());
        }
    }
    Ok(text)
}

fn append_text(text: &mut String, part: &str) -> bool {
    if part.len() > MAX_STREAM_TEXT_BYTES - text.len() {
        return false;
    }
    text.push_str(part);
    true
}

fn stream_text_limit() -> Error {
    Error::new(
        ErrorKind::ResponseLimit,
        "guardrail stream text exceeded its byte limit",
    )
}

fn usage_only(usage: Usage) -> Option<PartialLanguageOutput> {
    PartialLanguageOutput::new(Vec::new(), usage).ok()
}

fn reconciled_usage(observed: Option<&Usage>, terminal: &Usage) -> Usage {
    let mut counts = observed.cloned().unwrap_or_default();
    counts.reconcile_token_snapshot(terminal);
    counts
}
