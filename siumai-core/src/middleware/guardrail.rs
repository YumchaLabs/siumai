use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;

use crate::stream::fill_unknown_token_counts;
use crate::{
    CallOptions, Error, ErrorKind, LanguageCallError, LanguageRequest, LanguageResponse,
    LanguageStream, LanguageStreamEvent, ModelDescriptor, PartialLanguageOutput, StreamTerminal,
    Usage,
};

use super::{LanguageModelMiddleware, NextGenerate, NextStream};

const MAX_STREAM_TEXT_BYTES: usize = 64 * 1024;

/// A host guardrail's verdict. Rejection reasons are private to the host
/// policy. Model calls return a fixed diagnostic identifying the policy stage.
#[derive(Clone, PartialEq, Eq)]
pub enum GuardrailDecision {
    Allow,
    Reject { reason: String },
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
/// gate the terminal response. Rejection preserves token counts as partial
/// usage while withholding the rejected response and partial text.
#[derive(Clone, Default)]
pub struct GuardrailMiddleware {
    before_request: Option<Arc<RequestHook>>,
    after_response: Option<Arc<ResponseHook>>,
    after_stream_text: Option<Arc<StreamTextHook>>,
}

impl GuardrailMiddleware {
    pub fn builder() -> GuardrailMiddlewareBuilder {
        GuardrailMiddlewareBuilder::default()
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
    pub fn before_request(
        mut self,
        hook: impl Fn(&LanguageRequest, &ModelDescriptor) -> GuardrailDecision + Send + Sync + 'static,
    ) -> Self {
        self.0.before_request = Some(Arc::new(hook));
        self
    }

    /// Inspect the final response from either generation mode.
    pub fn after_response(
        mut self,
        hook: impl Fn(&LanguageResponse, &ModelDescriptor) -> GuardrailDecision + Send + Sync + 'static,
    ) -> Self {
        self.0.after_response = Some(Arc::new(hook));
        self
    }

    /// Inspect streamed text at completion. If the final response has text
    /// that differs from the observed deltas, the hook also checks that text.
    /// Text exceeding 64 KiB ends with a `ResponseLimit` failure.
    pub fn after_stream_text(
        mut self,
        hook: impl Fn(&str, &ModelDescriptor) -> GuardrailDecision + Send + Sync + 'static,
    ) -> Self {
        self.0.after_stream_text = Some(Arc::new(hook));
        self
    }

    pub fn build(self) -> GuardrailMiddleware {
        self.0
    }
}

#[async_trait]
impl LanguageModelMiddleware for GuardrailMiddleware {
    fn requires_uncached_response(&self) -> bool {
        self.before_request.is_some()
            || self.after_response.is_some()
            || self.after_stream_text.is_some()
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
    ) -> Result<LanguageResponse, LanguageCallError> {
        let model = next.model;
        let response = next.run(request, options).await?;
        check_response(
            self.after_response.as_deref(),
            &response,
            model.descriptor(),
        )
        .map_err(|error| LanguageCallError::new(error, usage_only(response.usage())))?;
        Ok(response)
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let descriptor = next.descriptor().clone();
        let upstream = next.run(request, options).await?;
        let after_response = self.after_response.clone();
        let after_stream_text = self.after_stream_text.clone();
        if after_response.is_none() && after_stream_text.is_none() {
            return Ok(upstream);
        }

        let mut accumulated = Some(String::new());
        Ok(upstream.map_events(move |event| {
            if after_stream_text.is_some()
                && let LanguageStreamEvent::TextDelta { delta, .. } = &event
                && let Some(text) = &mut accumulated
                && !append_text(text, delta)
            {
                accumulated = None;
            }

            let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = &event
            else {
                return event;
            };
            let check =
                check_response(after_response.as_deref(), response, &descriptor).and_then(|()| {
                    after_stream_text.as_ref().map_or(Ok(()), |hook| {
                        check_stream_text(
                            hook.as_ref(),
                            accumulated.as_deref(),
                            response,
                            &descriptor,
                        )
                    })
                });
            match check {
                Ok(()) => event,
                Err(error) => LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                    error,
                    partial: usage_only(response.usage()),
                }),
            }
        }))
    }
}

fn allow(decision: GuardrailDecision, message: &'static str) -> Result<(), Error> {
    match decision {
        GuardrailDecision::Allow => Ok(()),
        GuardrailDecision::Reject { .. } => Err(Error::invalid_input(message)),
    }
}

fn check_response(
    hook: Option<&ResponseHook>,
    response: &LanguageResponse,
    descriptor: &ModelDescriptor,
) -> Result<(), Error> {
    hook.map_or(Ok(()), |hook| {
        allow(
            hook(response, descriptor),
            "guardrail rejected the language response",
        )
    })
}

fn check_stream_text(
    hook: &StreamTextHook,
    accumulated: Option<&str>,
    response: &LanguageResponse,
    descriptor: &ModelDescriptor,
) -> Result<(), Error> {
    let accumulated = accumulated.ok_or_else(stream_text_limit)?;
    let check = |text| {
        allow(
            hook(text, descriptor),
            "guardrail rejected the streamed text",
        )
    };
    let mut parts = response.text_parts().peekable();
    if parts.peek().is_none() {
        return check(accumulated);
    }

    let mut terminal_text = String::new();
    for part in parts {
        if !append_text(&mut terminal_text, part) {
            return Err(stream_text_limit());
        }
    }
    if !accumulated.is_empty() && accumulated != terminal_text {
        check(accumulated)?;
    }
    check(&terminal_text)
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

fn usage_only(usage: &Usage) -> Option<PartialLanguageOutput> {
    let mut counts = Usage::default();
    fill_unknown_token_counts(&mut counts, usage);
    PartialLanguageOutput::new(Vec::new(), counts).ok()
}
